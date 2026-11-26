//! Indirect mesh dispatches of pipelines drawn without mesh shaders (issue
//! #3). Each record's group count is on the GPU, so a pass of ours turns
//! the (clamped) records into two command lists for `ExecuteIndirect`:
//!
//! * for the mesh program run as compute: per record, the addresses of its
//!   `u0`-`u2` (root UAVs) in one buffer, then its dispatch;
//! * for the draw: per record, the address of its vertex records (`t0`),
//!   then an indexed draw of its triangles (or, for programs with
//!   per-primitive outputs, an unindexed draw of three vertices per
//!   primitive).
//!
//! Records follow each other in the buffer, so `t1` (indices) and `t2`
//! (per-primitive records) stay bound at the start of their regions: a
//! record's draw starts at its first index (`StartIndexLocation`) or its
//! first primitive's first vertex (`StartVertexLocation`, which
//! `SV_VertexID` includes).
//!
//! The pass is HLSL compiled by the system's compiler, like the argument
//! clamp ([`crate::indirect`]).
//!
//! shortcut: the buffer holds [`BYTES`] of output; records past it run
//! empty. The pass runs in one thread, so very long record lists cost.

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

/// The output one indirect mesh dispatch may write (vertex, index and
/// per-primitive records of all its records' groups, with their regions'
/// alignment): a power of two, so the list's buffer is no bigger.
pub(crate) const BYTES: u64 = 32 << 20;

/// (rx580) The output an indirect mesh dispatch may write:
/// `VICTORY_MESH_INDIRECT_MB` (1 to 32, default 32 = [`BYTES`]). Every
/// indirect fallback draw reserves this much in its list's scratch, and every
/// list keeps its scratch, so on an 8 GB card a smaller cap trades the
/// records past it (they run empty) for memory.
pub(crate) fn bytes() -> u64 {
    static B: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *B.get_or_init(|| {
        let default_mb = BYTES >> 20;
        let mb = std::env::var("VICTORY_MESH_INDIRECT_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(default_mb, |m| m.clamp(1, default_mb));
        tracing::info!(mb, "indirect mesh output cap");
        mb << 20
    })
}
/// Bytes per compute command: three root UAV addresses, a dispatch, and
/// padding to keep addresses 8-byte aligned.
pub(crate) const COMPUTE_STRIDE: u32 = 40;
/// Bytes per draw command: a root SRV address and an indexed draw (padded)
/// or an unindexed one.
pub(crate) const fn draw_stride(expanded: bool) -> u32 {
    if expanded { 24 } else { 32 }
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=16, b0), UAV(u0), UAV(u1), UAV(u2), UAV(u3)"
cbuffer Plan : register(b0) {
    uint records; uint stride; uint counted; uint capacity;
    uint vertex_bytes; uint primitives; uint prim_bytes; uint expanded;
    uint2 vertices; uint2 indices; uint2 prims; uint draws; uint flags;
};
// The title's records (clamped, or raw when flags & 2 != 0) and their count.
RWByteAddressBuffer args : register(u0);
RWByteAddressBuffer count : register(u1);
RWByteAddressBuffer commands : register(u2);
RWByteAddressBuffer budget : register(u3);
static const uint BUDGET = 1u << 27;
uint2 at(uint2 base, uint offset) {
    uint lo = base.x + offset;
    return uint2(lo, base.y + (lo < base.x ? 1u : 0u));
}
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint n = counted != 0 ? min(count.Load(0), records) : records;
    uint has_budget = flags & 1u;
    uint do_clamp = flags & 2u;
    // Groups of the records so far: where the next record's output starts.
    uint used = 0;
    uint cap_refused = 0;
    uint budget_refused = 0;
    uint biggest = 0;
    for (uint i = 0; i < records; i++) {
        uint g = i < n ? args.Load(i * stride) : 0u;
        if (do_clamp != 0 && i < n) {
            uint gy = stride >= 8u ? args.Load(i * stride + 4u) : 1u;
            uint gz = stride >= 12u ? args.Load(i * stride + 8u) : 1u;
            if (g > 65535u || gy == 0u || gz == 0u) {
                g = 0u;
            } else if (has_budget != 0 && g > 0u) {
                uint cost = g * 128u;
                biggest = max(biggest, cost);
                uint prev = 0u;
                budget.InterlockedAdd(0, cost, prev);
                if (prev >= BUDGET || cost > BUDGET - prev) {
                    budget_refused += 1u;
                    g = 0u;
                }
            }
        }
        if (g > capacity - used) {
            if (g > 0) {
                cap_refused += 1;
            }
            g = 0;
        }
        uint c = i * 40;
        commands.Store2(c, at(vertices, used * vertex_bytes));
        commands.Store2(c + 8, at(indices, used * primitives * 12));
        commands.Store2(c + 16, at(prims, used * prim_bytes));
        commands.Store3(c + 24, uint3(g, 1, 1));
        uint first = used * primitives * 3;
        uint d = draws + i * (expanded != 0 ? 24 : 32);
        commands.Store2(d, at(vertices, used * vertex_bytes));
        // Count, one instance, first index or vertex, then a base vertex
        // and first instance of 0 (indexed) or a first instance of 0.
        commands.Store4(d + 8, uint4(primitives * 3 * g, 1, first, 0));
        if (expanded == 0) {
            commands.Store(d + 24, 0);
        }
        used += g;
    }
    if (has_budget != 0) {
        uint told;
        if (cap_refused > 0) {
            budget.InterlockedAdd(20, cap_refused, told);
        }
        if (budget_refused > 0) {
            budget.InterlockedAdd(12, budget_refused, told);
        }
        if (biggest >= (1u << 22)) {
            budget.InterlockedMax(16, biggest, told);
        }
    }
}
"#;

pub(crate) struct Convert {
    pub(crate) root: ID3D12RootSignature,
    pub(crate) pso: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Convert {}
// SAFETY: as above.
unsafe impl Sync for Convert {}

/// The conversion pass on the host device, made once.
pub(crate) fn convert() -> Option<&'static Convert> {
    static CONVERT: std::sync::OnceLock<Option<Convert>> = std::sync::OnceLock::new();
    CONVERT
        .get_or_init(|| {
            let device = &crate::host::host()?.device;
            match make(device) {
                Ok(c) => Some(c),
                Err(e) => {
                    tracing::warn!(error = %e, "no mesh fallback argument pass: indirect mesh dispatches dropped");
                    None
                }
            }
        })
        .as_ref()
}

fn make(device: &ID3D12Device) -> windows::core::Result<Convert> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            SOURCE.as_ptr().cast(),
            SOURCE.len(),
            s!("mesh_indirect"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!(
                "mesh fallback argument pass: {}",
                String::from_utf8_lossy(text)
            );
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes; the root signature is inside the shader.
    unsafe {
        let bytes =
            std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })?;
        Ok(Convert { root, pso })
    }
}

/// The command signatures a fallback pipeline's indirect mesh dispatches
/// execute, under its root signature `root` (`outputs`: the root
/// parameters of `u0`-`u2`; `vertices`: of `t0`).
pub(crate) struct Signatures {
    pub(crate) compute: ID3D12CommandSignature,
    pub(crate) draw: ID3D12CommandSignature,
}

pub(crate) fn signatures(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    outputs: [u32; 3],
    vertices: u32,
    expanded: bool,
) -> windows::core::Result<Signatures> {
    let uav = |index| D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW,
        Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
            UnorderedAccessView: D3D12_INDIRECT_ARGUMENT_DESC_0_4 {
                RootParameterIndex: index,
            },
        },
    };
    let plain = |kind| D3D12_INDIRECT_ARGUMENT_DESC {
        Type: kind,
        ..Default::default()
    };
    let compute = [
        uav(outputs[0]),
        uav(outputs[1]),
        uav(outputs[2]),
        plain(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH),
    ];
    let draw = [
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                ShaderResourceView: D3D12_INDIRECT_ARGUMENT_DESC_0_3 {
                    RootParameterIndex: vertices,
                },
            },
        },
        plain(if expanded {
            D3D12_INDIRECT_ARGUMENT_TYPE_DRAW
        } else {
            D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED
        }),
    ];
    let make = |args: &[D3D12_INDIRECT_ARGUMENT_DESC], stride| {
        let desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: stride,
            NumArgumentDescs: args.len() as u32,
            pArgumentDescs: args.as_ptr(),
            NodeMask: 0,
        };
        let mut signature: Option<ID3D12CommandSignature> = None;
        // SAFETY: the description points at live arguments.
        unsafe { device.CreateCommandSignature(&desc, root, &mut signature)? };
        signature.ok_or_else(windows::core::Error::empty)
    };
    Ok(Signatures {
        compute: make(&compute, COMPUTE_STRIDE)?,
        draw: make(&draw, draw_stride(expanded))?,
    })
}

/// Where an indirect mesh dispatch's output goes in its buffer, and how
/// many groups fit: vertex records at 0, indices at `indices`, per-primitive
/// records at `prims`; `bytes` in all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Regions {
    pub(crate) capacity: u32,
    pub(crate) indices: u64,
    pub(crate) prims: u64,
    pub(crate) index_bytes: u64,
    pub(crate) bytes: u64,
}

pub(crate) fn regions(layout: &victory_shader::emit::MeshLayout) -> Regions {
    regions_capped(layout, bytes())
}

/// As [`regions`], capped to `max_bytes` (for batched indirect mesh calls
/// sharing one scratch pool chunk without wrapping).
pub(crate) fn regions_capped(layout: &victory_shader::emit::MeshLayout, max_bytes: u64) -> Regions {
    let per_group: u64 = layout.bytes(1).iter().sum();
    // Alignment adds at most 2 * 255 bytes, the end 16.
    let room = max_bytes.min(bytes()).saturating_sub(1024).max(per_group.max(1));
    let capacity = (room / per_group.max(1)).clamp(1, u64::from(u32::MAX)) as u32;
    let [v, i, p] = layout.bytes(capacity);
    let aligned = |n: u64| n.next_multiple_of(256);
    Regions {
        capacity,
        indices: aligned(v),
        prims: aligned(v) + aligned(i),
        index_bytes: i,
        // At least a little past `u2`'s start (see `draw`).
        bytes: aligned(v) + aligned(i) + p.max(16),
    }
}

/// The pass's root constants (see `SOURCE`'s `Plan`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan(
    (records, stride, counted): (u32, u32, bool),
    layout: &victory_shader::emit::MeshLayout,
    regions: &Regions,
    expanded: bool,
    data: u64,
    draws: u32,
) -> [u32; 16] {
    let split = |a: u64| [a as u32, (a >> 32) as u32];
    let [v, _, p] = layout.bytes(1);
    let [vl, vh] = split(data);
    let [il, ih] = split(data + regions.indices);
    let [pl, ph] = split(data + regions.prims);
    [
        records,
        stride,
        u32::from(counted),
        regions.capacity,
        v as u32,
        layout.max_primitives,
        p as u32,
        u32::from(expanded),
        vl,
        vh,
        il,
        ih,
        pl,
        ph,
        draws,
        0,
    ]
}

/// Records the pass: `records` title records `stride` bytes apart at
/// `args` (and their count at `count`, if the title gives one), both in
/// UNORDERED_ACCESS; the commands go to `commands`, in UNORDERED_ACCESS
/// too. Replaces the list's compute root signature and pipeline.
pub(crate) fn record(
    list: &ID3D12GraphicsCommandList,
    c: &Convert,
    plan: &[u32; 16],
    args: u64,
    count: Option<u64>,
    commands: u64,
    budget: Option<u64>,
) {
    record_with(list, c, plan, args, count, commands, budget, true, false);
}

/// Records the conversion pass, optionally skipping PSO/root rebind (for
/// consecutive calls in a batch) and optionally clamping raw mesh args +
/// atomically charging `budget` inline (`do_clamp`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_with(
    list: &ID3D12GraphicsCommandList,
    c: &Convert,
    plan: &[u32; 16],
    args: u64,
    count: Option<u64>,
    commands: u64,
    budget: Option<u64>,
    bind_pso: bool,
    do_clamp: bool,
) {
    let mut constants = *plan;
    constants[15] = u32::from(budget.is_some()) | (u32::from(do_clamp) << 1);
    // SAFETY: an open list; our root signature and pipeline, and buffers
    // the caller's list keeps alive.
    unsafe {
        if bind_pso {
            list.SetComputeRootSignature(&c.root);
            list.SetPipelineState(&c.pso);
        }
        list.SetComputeRoot32BitConstants(0, 16, constants.as_ptr().cast(), 0);
        list.SetComputeRootUnorderedAccessView(1, args);
        list.SetComputeRootUnorderedAccessView(2, count.unwrap_or(args));
        list.SetComputeRootUnorderedAccessView(3, commands);
        list.SetComputeRootUnorderedAccessView(4, budget.unwrap_or(commands));
        list.Dispatch(1, 1, 1);
    }
}

#[cfg(test)]
mod tests;
