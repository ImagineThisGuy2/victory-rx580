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
/// Bytes per merged indexed draw command (`D3D12_DRAW_INDEXED_ARGUMENTS` only;
/// `t0` stays bound at the run's base and `BaseVertexLocation` shifts indices).
pub(crate) const DRAW_INDEXED_STRIDE: u32 = 20;
/// Max indirect/direct mesh records merged into one `ConvertMerge` + `ExecuteIndirect` run.
pub(crate) const MAX_MERGE_RECORDS: usize = 64;
/// Max distinct `ID3D12Resource` buffers (`args`/`count`) bound in one `ConvertMerge` run.
pub(crate) const MAX_MERGE_BUFS: usize = 6;
/// Byte offset of the 1-record `D3D12_DISPATCH_ARGUMENTS` written by `ConvertFlat`.
pub(crate) const FLAT_DISPATCH_OFF: u32 = 0;
/// Byte offset of the 1-record `D3D12_DRAW_INDEXED_ARGUMENTS` written by `ConvertFlat`.
pub(crate) const FLAT_DRAW_OFF: u32 = 16;
/// Byte offset of the per-run flat table (`t3` in `MESH_OUT_SPACE`) inside `commands`.
pub(crate) const FLAT_TABLE_OFF: u32 = 256;

/// Bytes required in `ScratchPool::Commands` for a flattened run (`ei_flat=1`).
pub(crate) fn flat_commands_len(total_records: u32, cs_ud_dwords: u32, gfx_ud_dwords: u32) -> u64 {
    let n = u64::from(total_records.min(MAX_MERGE_RECORDS as u32));
    let table = if gfx_ud_dwords > 0 {
        u64::from(victory_shader::emit::MESH_FLAT_GFX_UD_OFF)
            + n * u64::from(victory_shader::emit::MESH_FLAT_UD_STRIDE)
    } else if cs_ud_dwords > 0 {
        u64::from(victory_shader::emit::MESH_FLAT_CS_UD_OFF)
            + n * u64::from(victory_shader::emit::MESH_FLAT_UD_STRIDE)
    } else {
        u64::from(victory_shader::emit::MESH_FLAT_CS_UD_OFF)
    };
    u64::from(FLAT_TABLE_OFF) + table
}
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

const SOURCE_MERGE: &str = r#"
#define RS_MERGE "RootConstants(num32BitConstants=16, b0), SRV(t0), UAV(u0), UAV(u1), UAV(u2), UAV(u3), UAV(u4), UAV(u5), UAV(u6), UAV(u7)"
cbuffer MergePlan : register(b0) {
    uint total_records; uint capacity; uint vertex_bytes; uint max_vertices;
    uint primitives; uint prim_bytes; uint vertices_lo; uint vertices_hi;
    uint indices_lo; uint indices_hi; uint prims_lo; uint prims_hi;
    uint draws_offset; uint flags; uint cs_ud_dwords; uint gfx_ud_dwords;
};
ByteAddressBuffer meta : register(t0);
RWByteAddressBuffer commands : register(u0);
RWByteAddressBuffer budget : register(u1);
RWByteAddressBuffer buf0 : register(u2);
RWByteAddressBuffer buf1 : register(u3);
RWByteAddressBuffer buf2 : register(u4);
RWByteAddressBuffer buf3 : register(u5);
RWByteAddressBuffer buf4 : register(u6);
RWByteAddressBuffer buf5 : register(u7);
static const uint BUDGET = 1u << 27;

uint load_buf(uint slot, uint off) {
    [branch] switch (slot) {
        case 0u: return buf0.Load(off);
        case 1u: return buf1.Load(off);
        case 2u: return buf2.Load(off);
        case 3u: return buf3.Load(off);
        case 4u: return buf4.Load(off);
        default: return buf5.Load(off);
    }
}

uint2 at(uint2 base, uint offset) {
    uint lo = base.x + offset;
    return uint2(lo, base.y + (lo < base.x ? 1u : 0u));
}

groupshared uint gs_g[64];
groupshared uint gs_charge[64];
groupshared uint gs_used[64];

[RootSignature(RS_MERGE)]
[numthreads(64, 1, 1)]
void main(uint tid : SV_GroupIndex) {
    uint g = 0u;
    uint charge = 0u;
    if (tid < total_records) {
        uint4 m = meta.Load4(tid * 16u);
        uint rec_flags = m.x;
        if ((rec_flags & 32u) == 0u) {
            if ((rec_flags & 1u) != 0u) {
                g = m.y;
            } else {
                uint args_slot = (rec_flags >> 8u) & 0xffu;
                uint count_slot = (rec_flags >> 16u) & 0xffu;
                uint rec_idx = rec_flags >> 24u;
                bool active = true;
                if ((rec_flags & 2u) != 0u) {
                    uint n = min(load_buf(count_slot, m.z), m.w);
                    active = rec_idx < n;
                }
                if (active) {
                    g = load_buf(args_slot, m.y);
                    if ((rec_flags & 4u) != 0u) {
                        uint gy = (rec_flags & 8u) != 0u ? load_buf(args_slot, m.y + 4u) : 1u;
                        uint gz = (rec_flags & 16u) != 0u ? load_buf(args_slot, m.y + 8u) : 1u;
                        if (g > 65535u || gy == 0u || gz == 0u) {
                            g = 0u;
                        } else {
                            charge = 1u;
                        }
                    }
                }
            }
        }
    }
    if ((flags & 2u) != 0u && g > 1u) {
        g = 1u;
    }
    gs_g[tid] = g;
    gs_charge[tid] = charge;
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0u) {
        uint has_budget = flags & 1u;
        uint used = 0u;
        uint cap_refused = 0u;
        uint budget_refused = 0u;
        uint biggest = 0u;
        uint groups = 0u;
        for (uint i = 0u; i < total_records; i++) {
            uint gi = gs_g[i];
            groups += gi;
            if (has_budget != 0u && gs_charge[i] != 0u && gi > 0u) {
                uint cost = gi * 128u;
                biggest = max(biggest, cost);
                uint prev = 0u;
                budget.InterlockedAdd(0, cost, prev);
                if (prev >= BUDGET || cost > BUDGET - prev) {
                    budget_refused += 1u;
                    gi = 0u;
                }
            }
            if (gi > capacity - used) {
                if (gi > 0u) {
                    cap_refused += 1u;
                }
                gi = 0u;
            }
            gs_used[i] = used;
            gs_g[i] = gi;
            used += gi;
        }
        if (has_budget != 0u) {
            uint told;
            if (cap_refused > 0u) {
                budget.InterlockedAdd(20, cap_refused, told);
            }
            if (budget_refused > 0u) {
                budget.InterlockedAdd(12, budget_refused, told);
            }
            if (biggest >= (1u << 22)) {
                budget.InterlockedMax(16, biggest, told);
            }
            // (rx580-main-fps) mesh groups and records per list, for the log.
            budget.InterlockedAdd(24, groups, told);
            budget.InterlockedAdd(28, total_records, told);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid < total_records) {
        uint used = gs_used[tid];
        uint gi = gs_g[tid];
        uint2 vbase = uint2(vertices_lo, vertices_hi);
        uint2 ibase = uint2(indices_lo, indices_hi);
        uint2 pbase = uint2(prims_lo, prims_hi);

        uint cs_stride = cs_ud_dwords * 4u + 40u;
        uint c = tid * cs_stride;
        uint cs_meta_base = (total_records * 4u + tid * cs_ud_dwords) * 4u;
        for (uint k = 0u; k < cs_ud_dwords; k += 4u) {
            commands.Store4(c + k * 4u, meta.Load4(cs_meta_base + k * 4u));
        }
        uint cu = c + cs_ud_dwords * 4u;
        commands.Store2(cu, at(vbase, used * vertex_bytes));
        commands.Store2(cu + 8u, at(ibase, used * primitives * 12u));
        commands.Store2(cu + 16u, at(pbase, used * prim_bytes));
        commands.Store3(cu + 24u, uint3(gi, 1u, 1u));

        uint gfx_stride = gfx_ud_dwords * 4u + 20u;
        uint d = draws_offset + tid * gfx_stride;
        uint gfx_meta_base = (total_records * (4u + cs_ud_dwords) + tid * gfx_ud_dwords) * 4u;
        for (uint j = 0u; j < gfx_ud_dwords; j += 4u) {
            commands.Store4(d + j * 4u, meta.Load4(gfx_meta_base + j * 4u));
        }
        uint dd = d + gfx_ud_dwords * 4u;
        uint first_idx = used * primitives * 3u;
        uint base_vtx = used * max_vertices;
        commands.Store4(dd, uint4(primitives * 3u * gi, 1u, first_idx, base_vtx));
        commands.Store(dd + 16u, 0u);
    }
}
"#;

/// Flattened per-run conversion pass (`ei_flat=1`): packs up to 64 records
/// into ONE `Dispatch(total_groups, 1, 1)` at offset 0, ONE
/// `DrawIndexed(primitives*3*total_groups, 1, 0, 0, 0)` at offset 16, and the
/// flat table at offset 256 (`end[64]`, `start[64]`, `cs_ud[R][32]`, `gfx_ud[R][32]`).
const SOURCE_FLAT: &str = r#"
#define RS_FLAT "RootConstants(num32BitConstants=16, b0), SRV(t0), UAV(u0), UAV(u1), UAV(u2), UAV(u3), UAV(u4), UAV(u5), UAV(u6), UAV(u7)"
cbuffer FlatPlan : register(b0) {
    uint total_records; uint capacity; uint primitives; uint flags;
    uint cs_ud_dwords; uint gfx_ud_dwords; uint _r6; uint _r7;
    uint _r8; uint _r9; uint _r10; uint _r11;
    uint _r12; uint _r13; uint _r14; uint _r15;
};
ByteAddressBuffer meta : register(t0);
RWByteAddressBuffer commands : register(u0);
RWByteAddressBuffer budget : register(u1);
RWByteAddressBuffer buf0 : register(u2);
RWByteAddressBuffer buf1 : register(u3);
RWByteAddressBuffer buf2 : register(u4);
RWByteAddressBuffer buf3 : register(u5);
RWByteAddressBuffer buf4 : register(u6);
RWByteAddressBuffer buf5 : register(u7);
static const uint BUDGET = 1u << 27;

uint load_buf(uint slot, uint off) {
    [branch] switch (slot) {
        case 0u: return buf0.Load(off);
        case 1u: return buf1.Load(off);
        case 2u: return buf2.Load(off);
        case 3u: return buf3.Load(off);
        case 4u: return buf4.Load(off);
        default: return buf5.Load(off);
    }
}

groupshared uint gs_g[64];
groupshared uint gs_charge[64];
groupshared uint gs_used[64];

[RootSignature(RS_FLAT)]
[numthreads(64, 1, 1)]
void main(uint tid : SV_GroupIndex) {
    uint g = 0u;
    uint charge = 0u;
    if (tid < total_records) {
        uint4 m = meta.Load4(tid * 16u);
        uint rec_flags = m.x;
        if ((rec_flags & 32u) == 0u) {
            if ((rec_flags & 1u) != 0u) {
                g = m.y;
            } else {
                uint args_slot = (rec_flags >> 8u) & 0xffu;
                uint count_slot = (rec_flags >> 16u) & 0xffu;
                uint rec_idx = rec_flags >> 24u;
                bool active = true;
                if ((rec_flags & 2u) != 0u) {
                    uint n = min(load_buf(count_slot, m.z), m.w);
                    active = rec_idx < n;
                }
                if (active) {
                    g = load_buf(args_slot, m.y);
                    if ((rec_flags & 4u) != 0u) {
                        uint gy = (rec_flags & 8u) != 0u ? load_buf(args_slot, m.y + 4u) : 1u;
                        uint gz = (rec_flags & 16u) != 0u ? load_buf(args_slot, m.y + 8u) : 1u;
                        if (g > 65535u || gy == 0u || gz == 0u) {
                            g = 0u;
                        } else {
                            charge = 1u;
                        }
                    }
                }
            }
        }
    }
    if ((flags & 2u) != 0u && g > 1u) {
        g = 1u;
    }
    gs_g[tid] = g;
    gs_charge[tid] = charge;
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0u) {
        uint has_budget = flags & 1u;
        uint used = 0u;
        uint cap_refused = 0u;
        uint budget_refused = 0u;
        uint biggest = 0u;
        uint groups = 0u;
        for (uint i = 0u; i < total_records; i++) {
            uint gi = gs_g[i];
            groups += gi;
            if (has_budget != 0u && gs_charge[i] != 0u && gi > 0u) {
                uint cost = gi * 128u;
                biggest = max(biggest, cost);
                uint prev = 0u;
                budget.InterlockedAdd(0, cost, prev);
                if (prev >= BUDGET || cost > BUDGET - prev) {
                    budget_refused += 1u;
                    gi = 0u;
                }
            }
            if (gi > capacity - used) {
                if (gi > 0u) {
                    cap_refused += 1u;
                }
                gi = 0u;
            }
            gs_used[i] = used;
            gs_g[i] = gi;
            used += gi;
        }
        // Single Dispatch(total_groups, 1, 1) at offset 0.
        commands.Store3(0u, uint3(used, 1u, 1u));
        // Single DrawIndexed(primitives * 3 * total_groups, 1, 0, 0, 0) at offset 16.
        commands.Store4(16u, uint4(primitives * 3u * used, 1u, 0u, 0u));
        commands.Store(32u, 0u);
        if (has_budget != 0u) {
            uint told;
            if (cap_refused > 0u) {
                budget.InterlockedAdd(20, cap_refused, told);
            }
            if (budget_refused > 0u) {
                budget.InterlockedAdd(12, budget_refused, told);
            }
            if (biggest >= (1u << 22)) {
                budget.InterlockedMax(16, biggest, told);
            }
            budget.InterlockedAdd(24, groups, told);
            budget.InterlockedAdd(28, total_records, told);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Flat table starts at byte offset 256 (`FLAT_TABLE_OFF`):
    //   +0..+256:    end[0..64]   (padded with 0xFFFFFFFF for tid >= total_records)
    //   +256..+512:  start[0..64]
    //   +512..+8704: cs_ud[tid][0..cs_ud_dwords]   (stride 128 bytes)
    //   +8704..:     gfx_ud[tid][0..gfx_ud_dwords] (stride 128 bytes)
    uint end_val = tid < total_records ? (gs_used[tid] + gs_g[tid]) : 0xffffffffu;
    uint start_val = tid < total_records ? gs_used[tid] : 0u;
    commands.Store(256u + tid * 4u, end_val);
    commands.Store(512u + tid * 4u, start_val);

    if (tid < total_records) {
        if (cs_ud_dwords > 0u) {
            uint cs_meta_base = (total_records * 4u + tid * cs_ud_dwords) * 4u;
            uint cs_dst_base = 256u + 512u + tid * 128u;
            uint k = 0u;
            for (; k + 4u <= cs_ud_dwords; k += 4u) {
                commands.Store4(cs_dst_base + k * 4u, meta.Load4(cs_meta_base + k * 4u));
            }
            for (; k < cs_ud_dwords; k += 1u) {
                commands.Store(cs_dst_base + k * 4u, meta.Load(cs_meta_base + k * 4u));
            }
        }
        if (gfx_ud_dwords > 0u) {
            uint gfx_meta_base = (total_records * (4u + cs_ud_dwords) + tid * gfx_ud_dwords) * 4u;
            uint gfx_dst_base = 256u + 8704u + tid * 128u;
            uint j = 0u;
            for (; j + 4u <= gfx_ud_dwords; j += 4u) {
                commands.Store4(gfx_dst_base + j * 4u, meta.Load4(gfx_meta_base + j * 4u));
            }
            for (; j < gfx_ud_dwords; j += 1u) {
                commands.Store(gfx_dst_base + j * 4u, meta.Load(gfx_meta_base + j * 4u));
            }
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

/// The merged-run conversion pass (`ei_merge`) on the host device, made once.
pub(crate) fn convert_merge() -> Option<&'static Convert> {
    static CONVERT_MERGE: std::sync::OnceLock<Option<Convert>> = std::sync::OnceLock::new();
    CONVERT_MERGE
        .get_or_init(|| {
            let device = &crate::host::host()?.device;
            match make_source(device, SOURCE_MERGE, s!("mesh_indirect_merge")) {
                Ok(c) => Some(c),
                Err(e) => {
                    tracing::warn!(error = %e, "no merged mesh fallback argument pass: ei_merge falls back");
                    None
                }
            }
        })
        .as_ref()
}

/// The flattened-run conversion pass (`ei_flat=1`) on the host device, made once.
pub(crate) fn convert_flat() -> Option<&'static Convert> {
    static CONVERT_FLAT: std::sync::OnceLock<Option<Convert>> = std::sync::OnceLock::new();
    CONVERT_FLAT
        .get_or_init(|| {
            let device = &crate::host::host()?.device;
            match make_source(device, SOURCE_FLAT, s!("mesh_indirect_flat")) {
                Ok(c) => Some(c),
                Err(e) => {
                    tracing::warn!(error = %e, "no flat mesh fallback argument pass: ei_flat falls back");
                    None
                }
            }
        })
        .as_ref()
}

/// Global rootless command signatures for `ei_flat=1`: one 12-byte `Dispatch`
/// and one 20-byte `DrawIndexed` with zero per-record root descriptor changes.
pub(crate) struct FlatSignatures {
    pub(crate) dispatch: ID3D12CommandSignature,
    pub(crate) draw_indexed: ID3D12CommandSignature,
}
// SAFETY: D3D12 command signatures are free-threaded.
unsafe impl Send for FlatSignatures {}
// SAFETY: as above.
unsafe impl Sync for FlatSignatures {}

pub(crate) fn flat_signatures() -> Option<&'static FlatSignatures> {
    static FLAT_SIGS: std::sync::OnceLock<Option<FlatSignatures>> = std::sync::OnceLock::new();
    FLAT_SIGS
        .get_or_init(|| {
            let device = &crate::host::host()?.device;
            let make_one = |kind: D3D12_INDIRECT_ARGUMENT_TYPE, stride: u32| {
                let arg = D3D12_INDIRECT_ARGUMENT_DESC {
                    Type: kind,
                    ..Default::default()
                };
                let desc = D3D12_COMMAND_SIGNATURE_DESC {
                    ByteStride: stride,
                    NumArgumentDescs: 1,
                    pArgumentDescs: &arg,
                    NodeMask: 0,
                };
                let mut sig: Option<ID3D12CommandSignature> = None;
                // SAFETY: rootless signature with live desc.
                unsafe { device.CreateCommandSignature(&desc, None, &mut sig).ok()? };
                sig
            };
            Some(FlatSignatures {
                dispatch: make_one(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, 12)?,
                draw_indexed: make_one(
                    D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED,
                    DRAW_INDEXED_STRIDE,
                )?,
            })
        })
        .as_ref()
}

fn make(device: &ID3D12Device) -> windows::core::Result<Convert> {
    make_source(device, SOURCE, s!("mesh_indirect"))
}

fn make_source(
    device: &ID3D12Device,
    src: &str,
    source_name: windows::core::PCSTR,
) -> windows::core::Result<Convert> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            src.as_ptr().cast(),
            src.len(),
            source_name,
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
    /// Indexed draw without root changes (`BaseVertexLocation` shifts `t0`), stride 20.
    pub(crate) draw_merged: Option<ID3D12CommandSignature>,
    /// Compute command signature with per-command Stage-0 `user_data` constants + `u0..u2` + `Dispatch`.
    pub(crate) compute_ud: Option<(ID3D12CommandSignature, u32)>,
    /// Indexed draw command signature with per-command Stage-1 `user_data` constants + `DrawIndexed`.
    pub(crate) draw_ud: Option<(ID3D12CommandSignature, u32)>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn signatures(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    outputs: [u32; 3],
    vertices: u32,
    expanded: bool,
    ms_user_data: Option<(u32, u32)>,
    ps_user_data: Option<(u32, u32)>,
) -> windows::core::Result<Signatures> {
    let uav = |index| D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW,
        Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
            UnorderedAccessView: D3D12_INDIRECT_ARGUMENT_DESC_0_4 {
                RootParameterIndex: index,
            },
        },
    };
    let constant = |param: u32, dwords: u32| {
        let mut c = D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
            ..Default::default()
        };
        c.Anonymous.Constant.RootParameterIndex = param;
        c.Anonymous.Constant.DestOffsetIn32BitValues = 0;
        c.Anonymous.Constant.Num32BitValuesToSet = dwords;
        c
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
    let make = |args: &[D3D12_INDIRECT_ARGUMENT_DESC], stride, with_root: bool| {
        let desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: stride,
            NumArgumentDescs: args.len() as u32,
            pArgumentDescs: args.as_ptr(),
            NodeMask: 0,
        };
        let mut signature: Option<ID3D12CommandSignature> = None;
        // SAFETY: the description points at live arguments; rootless signatures
        // (DRAW_INDEXED alone) pass None as D3D12 requires.
        unsafe {
            if with_root {
                device.CreateCommandSignature(&desc, root, &mut signature)?;
            } else {
                device.CreateCommandSignature(&desc, None, &mut signature)?;
            }
        }
        signature.ok_or_else(windows::core::Error::empty)
    };
    let draw_merged = (!expanded)
        .then(|| {
            make(
                &[plain(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED)],
                DRAW_INDEXED_STRIDE,
                false,
            )
            .ok()
        })
        .flatten();
    let compute_ud = (!expanded)
        .then(|| {
            let (param, dwords) = ms_user_data.filter(|&(_, d)| d > 0)?;
            let args = [
                constant(param, dwords),
                uav(outputs[0]),
                uav(outputs[1]),
                uav(outputs[2]),
                plain(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH),
            ];
            make(&args, dwords * 4 + COMPUTE_STRIDE, true)
                .ok()
                .map(|s| (s, dwords))
        })
        .flatten();
    let draw_ud = (!expanded)
        .then(|| {
            let (param, dwords) = ps_user_data.filter(|&(_, d)| d > 0)?;
            let args = [
                constant(param, dwords),
                plain(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED),
            ];
            make(&args, dwords * 4 + DRAW_INDEXED_STRIDE, true)
                .ok()
                .map(|s| (s, dwords))
        })
        .flatten();
    Ok(Signatures {
        compute: make(&compute, COMPUTE_STRIDE, true)?,
        draw: make(&draw, draw_stride(expanded), true)?,
        draw_merged,
        compute_ud,
        draw_ud,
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

/// Index-only scratch region for `ms_vs=1` (`u1` indices at offset 0; zero
/// vertex `u0` or per-primitive `u2` scratch memory).
pub(crate) fn regions_indices_only(
    layout: &victory_shader::emit::MeshLayout,
    max_bytes: u64,
) -> Regions {
    let per_group = u64::from(layout.max_primitives) * 12;
    let room = max_bytes.min(bytes()).saturating_sub(256).max(per_group.max(1));
    let capacity = (room / per_group.max(1)).clamp(1, u64::from(u32::MAX)) as u32;
    let i = u64::from(capacity) * per_group;
    Regions {
        capacity,
        indices: 0,
        prims: 0,
        index_bytes: i,
        bytes: i.max(16),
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

/// Root constants for [`record_merge`] (`MergePlan` in `SOURCE_MERGE`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_merge(
    total_records: u32,
    layout: &victory_shader::emit::MeshLayout,
    regions: &Regions,
    data: u64,
    draws_offset: u32,
    cs_ud_dwords: u32,
    gfx_ud_dwords: u32,
) -> [u32; 16] {
    let split = |a: u64| [a as u32, (a >> 32) as u32];
    let [v, _, p] = layout.bytes(1);
    let [vl, vh] = split(data);
    let [il, ih] = split(data + regions.indices);
    let [pl, ph] = split(data + regions.prims);
    [
        total_records,
        regions.capacity,
        v as u32,
        layout.max_vertices,
        layout.max_primitives,
        p as u32,
        vl,
        vh,
        il,
        ih,
        pl,
        ph,
        draws_offset,
        0,
        cs_ud_dwords,
        gfx_ud_dwords,
    ]
}

/// Root constants for [`record_merge`] under `ms_vs=1` (`index_compute` +
/// `direct_vs`): `u1` starts at `data`, `u0`/`u2` point to `data` with 0 step,
/// and `max_vertices = 0` so `BaseVertexLocation = 0` for every record.
pub(crate) fn plan_merge_ms_vs(
    total_records: u32,
    layout: &victory_shader::emit::MeshLayout,
    regions: &Regions,
    data: u64,
    draws_offset: u32,
) -> [u32; 16] {
    let [dl, dh] = [data as u32, (data >> 32) as u32];
    [
        total_records,
        regions.capacity,
        0,
        0,
        layout.max_primitives,
        0,
        dl,
        dh,
        dl,
        dh,
        dl,
        dh,
        draws_offset,
        0,
        0,
        0,
    ]
}

/// Records one merged-run conversion dispatch (`[numthreads(64, 1, 1)]`)
/// packing up to 64 indirect/direct records into `commands` with region-global
/// `StartIndexLocation` and `BaseVertexLocation`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_merge(
    list: &ID3D12GraphicsCommandList,
    c: &Convert,
    plan: &[u32; 16],
    meta_gpu: u64,
    commands_gpu: u64,
    budget_gpu: Option<u64>,
    buf_gpus: &[u64],
    bind_pso: bool,
) {
    let mut constants = *plan;
    // (rx580-main-fps) flags & 2: live `mesh_g1` test, every record runs one
    // group (picture breaks; tells per-EI fixed cost from per-group work).
    #[cfg(feature = "diagnostics")]
    let g1 = crate::live::mesh_g1();
    #[cfg(not(feature = "diagnostics"))]
    let g1 = false;
    constants[13] = u32::from(budget_gpu.is_some()) | (u32::from(g1) << 1);
    // SAFETY: an open list; our root signature and pipeline, and buffers kept alive on `list`.
    unsafe {
        if bind_pso {
            list.SetComputeRootSignature(&c.root);
            list.SetPipelineState(&c.pso);
        }
        list.SetComputeRoot32BitConstants(0, 16, constants.as_ptr().cast(), 0);
        list.SetComputeRootShaderResourceView(1, meta_gpu);
        list.SetComputeRootUnorderedAccessView(2, commands_gpu);
        list.SetComputeRootUnorderedAccessView(3, budget_gpu.unwrap_or(commands_gpu));
        for s in 0..MAX_MERGE_BUFS {
            let addr = buf_gpus.get(s).copied().unwrap_or(commands_gpu);
            list.SetComputeRootUnorderedAccessView(4 + s as u32, addr);
        }
        list.Dispatch(1, 1, 1);
    }
}

/// Root constants for [`record_flat`] (`FlatPlan` in `SOURCE_FLAT`).
pub(crate) fn plan_flat(
    total_records: u32,
    layout: &victory_shader::emit::MeshLayout,
    regions: &Regions,
    cs_ud_dwords: u32,
    gfx_ud_dwords: u32,
) -> [u32; 16] {
    [
        total_records,
        regions.capacity,
        layout.max_primitives,
        0,
        cs_ud_dwords,
        gfx_ud_dwords,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ]
}

/// Records one flattened-run conversion dispatch (`[numthreads(64, 1, 1)]`)
/// writing 1 `Dispatch`, 1 `DrawIndexed`, and the per-run flat table (`t3`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_flat(
    list: &ID3D12GraphicsCommandList,
    c: &Convert,
    plan: &[u32; 16],
    meta_gpu: u64,
    commands_gpu: u64,
    budget_gpu: Option<u64>,
    buf_gpus: &[u64],
    bind_pso: bool,
) {
    let mut constants = *plan;
    #[cfg(feature = "diagnostics")]
    let g1 = crate::live::mesh_g1();
    #[cfg(not(feature = "diagnostics"))]
    let g1 = false;
    constants[3] = u32::from(budget_gpu.is_some()) | (u32::from(g1) << 1);
    // SAFETY: an open list; our root signature and pipeline, and buffers kept alive on `list`.
    unsafe {
        if bind_pso {
            list.SetComputeRootSignature(&c.root);
            list.SetPipelineState(&c.pso);
        }
        list.SetComputeRoot32BitConstants(0, 16, constants.as_ptr().cast(), 0);
        list.SetComputeRootShaderResourceView(1, meta_gpu);
        list.SetComputeRootUnorderedAccessView(2, commands_gpu);
        list.SetComputeRootUnorderedAccessView(3, budget_gpu.unwrap_or(commands_gpu));
        for s in 0..MAX_MERGE_BUFS {
            let addr = buf_gpus.get(s).copied().unwrap_or(commands_gpu);
            list.SetComputeRootUnorderedAccessView(4 + s as u32, addr);
        }
        list.Dispatch(1, 1, 1);
    }
}

#[cfg(test)]
mod tests;
