//! A mesh program run as compute ([`super::translate_mesh_as_compute`]):
//! a synthetic GFX10 mesh program lowered both ways; the compute form
//! dispatched to read back what it wrote, and drawn with the fallback
//! vertex shader to compare with the mesh shader's own image.

use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use super::bitcode::{Attr, Term};
use super::container::SigElement;
use super::host::Host;
use super::shader::Shader;
use super::{HostShader, MESH_OUT_SPACE, MeshLayout, lower, mesh_vs, validator};
use crate::native::{HwStage, MeshIo, NativeProgram, StageIo, Usage, VsOutput};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
/// Inline constants as operands.
const ZERO: u16 = 0x80;
const ONE: u16 = 0x81;
const MINUS_ONE: u16 = 0xC1;
const ONE_F: u16 = 0xF2;
const TWO_F: u16 = 0xF4;
/// A literal dword follows the instruction.
const LITERAL: u16 = 0xFF;

/// SOP1 `s_mov_b32 sdst, src0`.
const fn s_mov_b32(sdst: u8, src0: u16) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | (src0 as u32 & 0xFF)
}

/// VOP1 `op vdst, src0` (`src0`: below 256 SGPRs and constants, 256 on VGPRs).
const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// VOP2 `op vdst, src0, vsrc1`.
const fn vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (op as u32) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// VOP3 `op vdst, src0, src1, src2` (no modifiers).
const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    [
        0x35 << 26 | (op as u32 & 0x3FF) << 16 | vdst as u32,
        (src0 as u32 & 0x1FF) | (src1 as u32 & 0x1FF) << 9 | (src2 as u32 & 0x1FF) << 18,
    ]
}

/// `exp target, v[srcs]` with the channels `srcs` names enabled.
fn exp(target: u8, srcs: [Option<u8>; 4], done: bool) -> [u32; 2] {
    let mut en = 0;
    let mut w1 = 0;
    for (k, s) in srcs.iter().enumerate() {
        if let Some(v) = s {
            en |= 1 << k;
            w1 |= u32::from(*v) << (8 * k);
        }
    }
    [
        0xF800_0000 | u32::from(done) << 11 | u32::from(target) << 4 | en,
        w1,
    ]
}

const fn vgpr(n: u8) -> u16 {
    256 + n as u16
}

/// One triangle per group from three lanes. Lane n exports vertex n at
/// (n - 1, 2 (n & 1) - 1, 0, 1) with `TEXCOORD0` (n, 1, 2, 0), and
/// primitive n: lane 0 the triangle (0, 1, 2), lanes 1 and 2 culled ones;
/// with `prims`, primitive n also has the per-primitive `COLOR0`
/// (1, 2, n, 0).
fn program(prims: bool) -> NativeProgram {
    let mut w = Vec::new();
    w.extend(vop3(0x365, 0, MINUS_ONE, ZERO, 0)); // v_mbcnt_lo_u32_b32 v0, -1, 0: the lane
    w.push(vop1(0x006, 1, vgpr(0))); // v_cvt_f32_u32 v1, v0
    w.push(vop1(0x001, 2, TWO_F)); // v_mov_b32 v2, 2.0
    w.push(vop1(0x001, 3, ZERO)); // v_mov_b32 v3, 0
    w.push(vop1(0x001, 4, ONE_F)); // v_mov_b32 v4, 1.0
    w.push(vop2(0x05, 7, ONE_F, 1)); // v_subrev_f32 v7, 1.0, v1: x
    w.push(vop2(0x1b, 8, ONE, 0)); // v_and_b32 v8, 1, v0
    w.push(vop1(0x006, 8, vgpr(8))); // v_cvt_f32_u32 v8, v8
    w.push(vop2(0x08, 8, TWO_F, 8)); // v_mul_f32 v8, 2.0, v8
    w.push(vop2(0x05, 8, ONE_F, 8)); // v_subrev_f32 v8, 1.0, v8: y
    // v6 = 0x00200400 + lane * 0x7FDFFC00: lane 0 the indices 0, 1, 2;
    // lanes 1 and 2 have bit 31 set (culled).
    w.extend([s_mov_b32(10, LITERAL), 0x7FDF_FC00]);
    w.extend([s_mov_b32(11, LITERAL), 0x0020_0400]);
    w.extend(vop3(0x169, 6, vgpr(0), 10, 0)); // v_mul_lo_u32 v6, v0, s10
    w.push(vop2(0x25, 6, 11, 6)); // v_add_nc_u32 v6, s11, v6
    w.extend(exp(20, [Some(6), None, None, None], true)); // exp prim
    w.extend(exp(32, [Some(1), Some(4), Some(2), Some(3)], false)); // exp param0
    if prims {
        w.extend(exp(33, [Some(4), Some(2), Some(1), Some(3)], false)); // exp param1
    }
    w.extend(exp(12, [Some(7), Some(8), Some(3), Some(4)], true)); // exp pos0
    w.push(S_ENDPGM);
    let output = |row, param| VsOutput {
        usage: Usage::Generic,
        row,
        param,
        fp16: false,
        pack2: false,
    };
    let mut outputs = vec![output(1, 0)];
    if prims {
        // Bit 7: per-primitive, row 0 of the primitive signature.
        outputs.push(output(0, 0x81));
    }
    NativeProgram {
        stage: HwStage::Ms,
        wave64: false,
        vgprs: 12,
        layout: vec![],
        used: vec![],
        io: StageIo::Ms(MeshIo {
            outputs,
            clip_cntl: 0,
            threads: 3,
            max_vertices: 3,
            max_primitives: 3,
            topology: 2,
            lds_bytes: 0,
        }),
        code: w.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn element(name: &str, kind: u8, interp: u8, row: u32) -> SigElement {
    SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp: 9,
        interp,
        row: Some(row),
        col: 0,
        cols: 4,
        usage: 0,
        half: false,
    }
}

fn outputs() -> Vec<SigElement> {
    vec![
        element("SV_Position", 3, 4, 0),
        element("TEXCOORD", 0, 2, 1),
    ]
}

/// The primitive signature (constant, as `emit` declares it).
fn prim_outputs(prims: bool) -> Vec<SigElement> {
    if prims {
        vec![element("COLOR", 0, 1, 0)]
    } else {
        Vec::new()
    }
}

fn validate(shader: &HostShader) {
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
}

fn shader(stage: HwStage, dxil: Vec<u8>) -> HostShader {
    HostShader {
        stage,
        dxil,
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        memory: false,
        memory_writes: false,
        view_addresses: false,
        heap: false,
        heap_writes: false,
        view_marks: false,
    }
}

/// The program lowered as a mesh shader or, with `as_compute`, a compute
/// shader with its layout; validated when `dxil.dll` is there.
fn lowered(as_compute: bool) -> (HostShader, MeshLayout) {
    lowered_with(as_compute, false)
}

fn lowered_with(as_compute: bool, prims: bool) -> (HostShader, MeshLayout) {
    lowered_with_max_primitives(as_compute, prims, 3)
}

fn lowered_with_max_primitives(
    as_compute: bool,
    prims: bool,
    max_primitives: u32,
) -> (HostShader, MeshLayout) {
    let mut native = program(prims);
    let StageIo::Ms(mesh) = &mut native.io else {
        unreachable!()
    };
    mesh.max_primitives = max_primitives;
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let outputs = outputs();
    let l = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: outputs.clone(),
        prims: prim_outputs(prims),
        mesh_stride: max_primitives,
        view_marks: false,
        mesh_as_compute: as_compute,
    })
    .expect("lower");
    let s = shader(HwStage::Ms, l.dxil);
    validate(&s);
    let layout = MeshLayout {
        threads: 3,
        max_vertices: 3,
        max_primitives,
        vertex_dwords: 4 * outputs.len() as u32,
        primitive_dwords: 4 * prim_outputs(prims).len() as u32,
    };
    (s, layout)
}

/// The fallback's vertex shader for the program.
fn fallback_vs(layout: &MeshLayout) -> HostShader {
    fallback_vs_with(layout, false)
}

fn fallback_vs_with(layout: &MeshLayout, prims: bool) -> HostShader {
    let vs = shader(
        HwStage::Vs,
        mesh_vs::vertex_shader(
            &outputs(),
            &prim_outputs(prims),
            layout.vertex_dwords,
            layout.primitive_dwords,
        ),
    );
    validate(&vs);
    vs
}

/// A pixel shader writing `TEXCOORD0` to target 0 or, with `prims`,
/// (`TEXCOORD0.xy`, `COLOR0.xy`): `COLOR0` a constant input after the
/// vertex outputs, linked to the per-primitive output by its semantic.
fn pixel_shader(prims: bool) -> HostShader {
    let mut s = Shader::new(true);
    let mut inputs = outputs();
    inputs[1].usage = if prims { 0x3 } else { 0xF };
    if prims {
        let mut color = element("COLOR", 0, 1, 2);
        color.usage = 0x3;
        inputs.push(color);
    }
    s.inputs = inputs;
    let e = s.entry;
    for col in 0..4u8 {
        // (input element, its channel) for target channel `col`.
        let (id, ch) = match (prims, col) {
            (true, 2 | 3) => (2, col - 2),
            _ => (1, col),
        };
        let args = [s.m.i32(id), s.m.i32(0), s.m.i8(ch), s.m.undef(s.t.i32)];
        let x = s.op(e, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &args);
        let args = [s.m.i32(0), s.m.i32(0), s.m.i8(col), x];
        s.op(e, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
    }
    s.outputs = vec![SigElement {
        name: "SV_Target".into(),
        index: 0,
        kind: 16,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 0xF,
        half: false,
    }];
    s.m.terminate(e, Term::Ret);
    let ps = shader(HwStage::Ps, s.finish());
    validate(&ps);
    ps
}

/// The program kind in the DXIL part's version word (1 vertex, 5 compute,
/// 13 mesh).
fn program_kind(container: &[u8]) -> u32 {
    let c = crate::dxbc::Container::parse(container).expect("container");
    let dxil = c.part(crate::dxbc::FourCC::DXIL).expect("DXIL part");
    u32::from_le_bytes(dxil.data[0..4].try_into().unwrap()) >> 16
}

#[test]
fn a_mesh_program_lowers_as_compute_too() {
    let (mesh, _) = lowered(false);
    let (cs, layout) = lowered(true);
    assert_eq!(program_kind(&mesh.dxil), 13);
    assert_eq!(program_kind(&cs.dxil), 5);
    assert_eq!(program_kind(&fallback_vs(&layout).dxil), 1);
    assert_eq!(layout.bytes(2), [2 * 3 * 8 * 4, 2 * 3 * 12, 0]);
}

/// D3D12 plumbing for the tests: one device, its queue, and helpers.
struct Gpu<'a> {
    dev: &'a ID3D12Device,
    queue: ID3D12CommandQueue,
    root: ID3D12RootSignature,
}

fn err(e: windows::core::Error) -> String {
    e.message().to_string()
}

fn transition(
    r: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

const SIZE: u32 = 32;
/// Root parameters: `u0`-`u2` (0-2) and `t0`-`t2` (3-5) in
/// [`MESH_OUT_SPACE`].
const VERTICES_SRV: u32 = 3;

impl<'a> Gpu<'a> {
    fn new(host: &'a Host) -> Result<Self, String> {
        let dev = &host.device;
        let mut params: Vec<D3D12_ROOT_PARAMETER1> = (0..3)
            .map(|r| D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        ShaderRegister: r,
                        RegisterSpace: MESH_OUT_SPACE,
                        Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            })
            .collect();
        params.extend((0..3).map(|r| D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: r,
                    RegisterSpace: MESH_OUT_SPACE,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        }));
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: params.len() as u32,
                    pParameters: params.as_ptr(),
                    Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
                        | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                        | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
                    ..Default::default()
                },
            },
        };
        // SAFETY: plain D3D12 calls with descriptions that outlive them.
        unsafe {
            let mut blob = None;
            D3D12SerializeVersionedRootSignature(&desc, &mut blob, None).map_err(err)?;
            let blob: ID3DBlob = blob.ok_or("no root signature blob")?;
            let bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            );
            Ok(Gpu {
                dev,
                queue: dev
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                    .map_err(err)?,
                root: dev.CreateRootSignature(0, bytes).map_err(err)?,
            })
        }
    }

    fn resource(
        &self,
        heap: D3D12_HEAP_TYPE,
        desc: &D3D12_RESOURCE_DESC,
        state: D3D12_RESOURCE_STATES,
        clear: Option<&D3D12_CLEAR_VALUE>,
    ) -> Result<ID3D12Resource, String> {
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: a plain D3D12 call with a live description.
        unsafe {
            self.dev
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: heap,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    desc,
                    state,
                    clear.map(std::ptr::from_ref),
                    &mut r,
                )
                .map_err(err)?;
        }
        r.ok_or_else(|| "no resource".to_string())
    }

    fn buffer(
        &self,
        heap: D3D12_HEAP_TYPE,
        size: u64,
        flags: D3D12_RESOURCE_FLAGS,
        state: D3D12_RESOURCE_STATES,
    ) -> Result<ID3D12Resource, String> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(4),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        self.resource(heap, &desc, state, None)
    }

    /// A fresh command list (with no pipeline set).
    fn list(&self) -> Result<(ID3D12CommandAllocator, ID3D12GraphicsCommandList6), String> {
        // SAFETY: plain D3D12 calls.
        unsafe {
            let alloc: ID3D12CommandAllocator = self
                .dev
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .map_err(err)?;
            let list: ID3D12GraphicsCommandList = self
                .dev
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .map_err(err)?;
            Ok((alloc, list.cast().map_err(err)?))
        }
    }

    /// Closes `list`, runs it and waits for the GPU.
    fn run(&self, list: &ID3D12GraphicsCommandList6) -> Result<(), String> {
        // SAFETY: plain D3D12 calls; the caller keeps the resources alive.
        unsafe {
            list.Close().map_err(err)?;
            self.queue
                .ExecuteCommandLists(&[Some(list.cast().map_err(err)?)]);
            let fence: ID3D12Fence = self
                .dev
                .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .map_err(err)?;
            self.queue.Signal(&fence, 1).map_err(err)?;
            while fence.GetCompletedValue() < 1 {
                if let Err(e) = self.dev.GetDeviceRemovedReason() {
                    return Err(format!("device removed: {}", err(e)));
                }
                std::thread::yield_now();
            }
        }
        Ok(())
    }

    fn read(r: &ID3D12Resource, dwords: usize) -> Result<Vec<u32>, String> {
        // SAFETY: a mapped readback buffer of at least `dwords` dwords.
        unsafe {
            let mut p = std::ptr::null_mut();
            r.Map(0, None, Some(&mut p)).map_err(err)?;
            let v = std::slice::from_raw_parts(p.cast::<u32>(), dwords).to_vec();
            r.Unmap(0, None);
            Ok(v)
        }
    }

    /// The three mesh output buffers, in UNORDERED_ACCESS.
    fn mesh_buffers(
        &self,
        layout: &MeshLayout,
        groups: u32,
    ) -> Result<Vec<ID3D12Resource>, String> {
        layout
            .bytes(groups)
            .into_iter()
            .map(|size| {
                self.buffer(
                    D3D12_HEAP_TYPE_DEFAULT,
                    size,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )
            })
            .collect()
    }

    /// Records the compute pass writing `outs`.
    fn record_compute(
        &self,
        list: &ID3D12GraphicsCommandList6,
        pso: &ID3D12PipelineState,
        outs: &[ID3D12Resource],
        groups: u32,
    ) {
        // SAFETY: plain D3D12 recording; the caller keeps the objects alive.
        unsafe {
            list.SetPipelineState(pso);
            list.SetComputeRootSignature(&self.root);
            for (k, out) in outs.iter().enumerate() {
                list.SetComputeRootUnorderedAccessView(k as u32, out.GetGPUVirtualAddress());
            }
            list.Dispatch(groups, 1, 1);
        }
    }
}

/// Runs the compute form for `groups` groups and returns `u0` and `u1`.
fn run_compute(
    host: &Host,
    cs: &HostShader,
    layout: &MeshLayout,
    groups: u32,
) -> Result<[Vec<u32>; 2], String> {
    let gpu = Gpu::new(host)?;
    let pso = host.compute_pipeline_with(&gpu.root, &cs.dxil)?;
    let outs = gpu.mesh_buffers(layout, groups)?;
    let sizes = layout.bytes(groups);
    let readbacks: Vec<ID3D12Resource> = sizes
        .iter()
        .map(|&s| {
            gpu.buffer(
                D3D12_HEAP_TYPE_READBACK,
                s,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )
        })
        .collect::<Result<_, _>>()?;
    let (_alloc, list) = gpu.list()?;
    let index_seed = gpu.buffer(
        D3D12_HEAP_TYPE_UPLOAD,
        sizes[1],
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    )?;
    // SAFETY: the upload and index buffers have the same size and are live through submission.
    unsafe {
        let mut p = std::ptr::null_mut();
        index_seed.Map(0, None, Some(&mut p)).map_err(err)?;
        std::slice::from_raw_parts_mut(p.cast::<u32>(), sizes[1] as usize / 4).fill(1);
        index_seed.Unmap(0, None);
        list.ResourceBarrier(&[transition(
            &outs[1],
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )]);
        list.CopyResource(&outs[1], &index_seed);
        list.ResourceBarrier(&[transition(
            &outs[1],
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
    }
    gpu.record_compute(&list, &pso, &outs, groups);
    // SAFETY: plain D3D12 recording of live resources.
    unsafe {
        for (out, readback) in outs.iter().zip(&readbacks) {
            list.ResourceBarrier(&[transition(
                out,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.CopyResource(readback, out);
        }
    }
    gpu.run(&list)?;
    Ok([
        Gpu::read(&readbacks[0], sizes[0] as usize / 4)?,
        Gpu::read(&readbacks[1], sizes[1] as usize / 4)?,
    ])
}

#[test]
fn a_mesh_program_run_as_compute_writes_its_vertices_and_triangles() {
    let (cs, layout) = lowered(true);
    let groups = 2;
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let [vertices, indices] =
            run_compute(&host, &cs, &layout, groups).unwrap_or_else(|e| panic!("{label}: {e}"));
        let f = f32::to_bits;
        let mut want_vertices = Vec::new();
        let mut want_indices = Vec::new();
        for g in 0..groups {
            for lane in 0..3u32 {
                let n = lane as f32;
                let y = 2.0 * (lane & 1) as f32 - 1.0;
                // SV_Position, then TEXCOORD0.
                want_vertices.extend([f(n - 1.0), f(y), f(0.0), f(1.0)]);
                want_vertices.extend([f(n), f(1.0), f(2.0), f(0.0)]);
                want_indices.extend(match lane {
                    0 => [3 * g, 3 * g + 1, 3 * g + 2],
                    _ => [0, 0, 0],
                });
            }
        }
        assert_eq!(vertices, want_vertices, "{label}: vertices");
        assert_eq!(indices, want_indices, "{label}: indices");
        ran += 1;
    }
    assert!(ran > 0, "neither hardware nor WARP SM 6.6 device available");
}

#[test]
fn mesh_compute_initializes_more_primitive_slots_than_lanes() {
    let (cs, layout) = lowered_with_max_primitives(true, false, 4);
    let Ok(host) = Host::new(false).or_else(|_| Host::new(true)) else {
        eprintln!("skipping SM 6.6 D3D12 pipeline run without Agility SDK");
        return;
    };
    let [_, indices] = run_compute(&host, &cs, &layout, 2).unwrap();
    assert_eq!(indices.len(), 24);
    for (group, records) in indices.as_chunks::<12>().0.iter().enumerate() {
        let base = 3 * group as u32;
        assert_eq!(&records[..3], &[base, base + 1, base + 2]);
        assert_eq!(&records[3..], &[0; 9], "unused indices, group {group}");
    }
}

/// How [`render`] draws the program.
enum Draw<'a> {
    /// As a mesh shader.
    Mesh(&'a HostShader),
    /// Run as compute, then drawn by the fallback vertex shader (unindexed
    /// when `expanded`).
    Fallback {
        cs: &'a HostShader,
        vs: &'a HostShader,
        layout: &'a MeshLayout,
        expanded: bool,
    },
}

fn has_mesh_shaders(host: &Host) -> bool {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
    // SAFETY: a feature query with a matching out structure.
    let ok = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS7,
            (&raw mut options).cast(),
            size_of_val(&options) as u32,
        )
    };
    ok.is_ok() && options.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
}

/// Draws `groups` groups of the program with `ps` into a [`SIZE`]² RGBA32F
/// target cleared to -1, and returns its texels row by row.
fn render(host: &Host, draw: &Draw, ps: &HostShader, groups: u32) -> Result<Vec<[f32; 4]>, String> {
    let gpu = Gpu::new(host)?;
    let dev = gpu.dev;
    let format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    let clear = D3D12_CLEAR_VALUE {
        Format: format,
        Anonymous: D3D12_CLEAR_VALUE_0 { Color: [-1.0; 4] },
    };
    let target = gpu.resource(
        D3D12_HEAP_TYPE_DEFAULT,
        &D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(SIZE),
            Height: SIZE,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        },
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        Some(&clear),
    )?;
    let pitch = SIZE * 16;
    let readback = gpu.buffer(
        D3D12_HEAP_TYPE_READBACK,
        u64::from(pitch * SIZE),
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )?;
    let (_alloc, list) = gpu.list()?;
    let mut keep: Vec<ID3D12PipelineState> = Vec::new();
    let mut keep_buffers: Vec<ID3D12Resource> = Vec::new();
    // SAFETY: D3D12 calls with descriptions that outlive them; every object
    // stays alive (`keep`, `keep_buffers`) until `run` has waited for the GPU.
    unsafe {
        let rtvs: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 1,
                ..Default::default()
            })
            .map_err(err)?;
        let rtv = rtvs.GetCPUDescriptorHandleForHeapStart();
        dev.CreateRenderTargetView(&target, None, rtv);
        let draw_pso = match *draw {
            Draw::Mesh(ms) => host.mesh_pipeline_with(&gpu.root, &ms.dxil, &ps.dxil)?,
            Draw::Fallback { cs, vs, layout, .. } => {
                let cs_pso = host.compute_pipeline_with(&gpu.root, &cs.dxil)?;
                let outs = gpu.mesh_buffers(layout, groups)?;
                gpu.record_compute(&list, &cs_pso, &outs, groups);
                let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                    | D3D12_RESOURCE_STATE_INDEX_BUFFER;
                let barriers: Vec<_> = outs
                    .iter()
                    .map(|o| transition(o, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, read))
                    .collect();
                list.ResourceBarrier(&barriers);
                list.SetGraphicsRootSignature(&gpu.root);
                for (k, o) in outs.iter().enumerate() {
                    list.SetGraphicsRootShaderResourceView(
                        VERTICES_SRV + k as u32,
                        o.GetGPUVirtualAddress(),
                    );
                }
                list.IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW {
                    BufferLocation: outs[1].GetGPUVirtualAddress(),
                    SizeInBytes: layout.bytes(groups)[1] as u32,
                    Format: DXGI_FORMAT_R32_UINT,
                }));
                list.IASetPrimitiveTopology(
                    windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
                );
                keep.push(cs_pso);
                keep_buffers.extend(outs);
                host.pipeline_with(&gpu.root, &vs.dxil, &ps.dxil)?
            }
        };
        list.SetPipelineState(&draw_pso);
        list.SetGraphicsRootSignature(&gpu.root);
        list.ClearRenderTargetView(rtv, &[-1.0; 4], None);
        list.OMSetRenderTargets(1, Some(&rtv), false, None);
        list.RSSetViewports(&[D3D12_VIEWPORT {
            Width: SIZE as f32,
            Height: SIZE as f32,
            MaxDepth: 1.0,
            ..Default::default()
        }]);
        list.RSSetScissorRects(&[windows::Win32::Foundation::RECT {
            right: SIZE as i32,
            bottom: SIZE as i32,
            ..Default::default()
        }]);
        match *draw {
            Draw::Mesh(_) => list.DispatchMesh(groups, 1, 1),
            Draw::Fallback {
                layout, expanded, ..
            } => {
                let n = 3 * layout.max_primitives * groups;
                if expanded {
                    list.DrawInstanced(n, 1, 0, 0);
                } else {
                    list.DrawIndexedInstanced(n, 1, 0, 0, 0);
                }
            }
        }
        list.ResourceBarrier(&[transition(
            &target,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&readback),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: format,
                        Width: SIZE,
                        Height: SIZE,
                        Depth: 1,
                        RowPitch: pitch,
                    },
                },
            },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&target),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        gpu.run(&list)?;
        drop(draw_pso);
    }
    drop((keep, keep_buffers));
    let words = Gpu::read(&readback, (pitch * SIZE / 4) as usize)?;
    Ok(words
        .as_chunks::<4>()
        .0
        .iter()
        .map(|t| t.map(f32::from_bits))
        .collect())
}

/// Whether two images cover the same texels and agree within `tolerance`.
fn same_image(a: &[[f32; 4]], b: &[[f32; 4]], tolerance: f32) -> Result<(), String> {
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        let (covered_a, covered_b) = (x[1] != -1.0, y[1] != -1.0);
        if covered_a != covered_b || x.iter().zip(y).any(|(p, q)| (p - q).abs() > tolerance) {
            return Err(format!(
                "texel ({}, {}): {x:?} and {y:?}",
                i as u32 % SIZE,
                i as u32 / SIZE
            ));
        }
    }
    Ok(())
}

#[test]
fn a_mesh_program_run_as_compute_draws_what_the_mesh_shader_draws() {
    compare_with_the_mesh_shader(false);
}

#[test]
fn per_primitive_outputs_run_as_compute_draw_what_the_mesh_shader_draws() {
    compare_with_the_mesh_shader(true);
}

/// Draws the program (with `prims`, its per-primitive variant) with the
/// fallback on every device and compares with the first mesh-capable
/// device's mesh shader.
fn compare_with_the_mesh_shader(prims: bool) {
    let (ms, _) = lowered_with(false, prims);
    let (cs, layout) = lowered_with(true, prims);
    let vs = fallback_vs_with(&layout, prims);
    let ps = pixel_shader(prims);
    let fallback = Draw::Fallback {
        cs: &cs,
        vs: &vs,
        layout: &layout,
        expanded: prims,
    };
    let groups = 2;
    let mut reference = None;
    let mut images = Vec::new();
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        if has_mesh_shaders(&host) && reference.is_none() {
            let native = render(&host, &Draw::Mesh(&ms), &ps, groups)
                .unwrap_or_else(|e| panic!("{label} mesh: {e}"));
            reference = Some((label, native));
        } else {
            eprintln!("{label}: no mesh shaders; the fallback only");
        }
        let image = render(&host, &fallback, &ps, groups)
            .unwrap_or_else(|e| panic!("{label} fallback: {e}"));
        // The triangle covers about a quarter of the target, with
        // TEXCOORD0.y = 1 wherever it is drawn.
        let covered: Vec<_> = image.iter().filter(|t| t[1] != -1.0).collect();
        assert!(
            covered.len() > (SIZE * SIZE / 5) as usize,
            "{label}: {} texels",
            covered.len()
        );
        // TEXCOORD0.z = 2, or the primitive's COLOR0.xy = (1, 2).
        assert!(
            covered.iter().all(|t| if prims {
                t[2] == 1.0 && t[3] == 2.0
            } else {
                t[2] == 2.0
            }),
            "{label}: {:?}",
            covered[0]
        );
        images.push((label, image));
    }
    assert!(
        !images.is_empty(),
        "neither hardware nor WARP SM 6.6 device available"
    );
    // The fallback's images passed their own checks above; the comparison
    // needs a mesh shader to draw the reference, which not every host (or
    // its WARP) has.
    let Some((ref_label, native)) = reference else {
        eprintln!("no device with mesh shaders: the comparison skipped");
        return;
    };
    for (label, image) in &images {
        // The same device rasterizes both the same way; another device may
        // interpolate a little differently.
        let tolerance = if *label == ref_label { 1e-6 } else { 1e-3 };
        same_image(&native, image, tolerance)
            .unwrap_or_else(|e| panic!("{ref_label} mesh vs {label} fallback: {e}"));
    }
}

/// A full wave32 group for the benchmark: lane n exports vertex n near the
/// origin (triangles of under a pixel, so the raster costs little) with
/// `TEXCOORD0` as in [`program`], and the triangle (n, n + 1, n + 2), all
/// modulo 32.
fn bench_program() -> NativeProgram {
    const TINY: u32 = 0x3A00_0000; // 1/2048
    let mut w = Vec::new();
    w.extend(vop3(0x365, 0, MINUS_ONE, ZERO, 0)); // v_mbcnt_lo_u32_b32 v0, -1, 0: the lane
    w.push(vop1(0x006, 1, vgpr(0))); // v_cvt_f32_u32 v1, v0
    w.push(vop1(0x001, 2, TWO_F)); // v_mov_b32 v2, 2.0
    w.push(vop1(0x001, 3, ZERO)); // v_mov_b32 v3, 0
    w.push(vop1(0x001, 4, ONE_F)); // v_mov_b32 v4, 1.0
    w.extend([vop2(0x08, 7, LITERAL, 1), TINY]); // v_mul_f32 v7, tiny, v1: x
    w.push(vop2(0x1b, 8, ONE, 0)); // v_and_b32 v8, 1, v0
    w.push(vop1(0x006, 8, vgpr(8))); // v_cvt_f32_u32 v8, v8
    w.extend([vop2(0x08, 8, LITERAL, 8), TINY]); // v_mul_f32 v8, tiny, v8: y
    w.push(vop2(0x25, 9, ONE, 0)); // v_add_nc_u32 v9, 1, v0
    w.push(vop2(0x1b, 9, 0x9F, 9)); // v_and_b32 v9, 31, v9
    w.push(vop2(0x25, 10, 0x82, 0)); // v_add_nc_u32 v10, 2, v0
    w.push(vop2(0x1b, 10, 0x9F, 10)); // v_and_b32 v10, 31, v10
    w.push(vop2(0x1a, 9, 0x8A, 9)); // v_lshlrev_b32 v9, 10, v9
    w.push(vop2(0x1a, 10, 0x94, 10)); // v_lshlrev_b32 v10, 20, v10
    w.push(vop2(0x1c, 6, vgpr(9), 0)); // v_or_b32 v6, v9, v0
    w.push(vop2(0x1c, 6, vgpr(10), 6)); // v_or_b32 v6, v10, v6
    w.extend(exp(20, [Some(6), None, None, None], true)); // exp prim
    w.extend(exp(32, [Some(1), Some(4), Some(2), Some(3)], false)); // exp param0
    w.extend(exp(12, [Some(7), Some(8), Some(3), Some(4)], true)); // exp pos0
    w.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Ms,
        wave64: false,
        vgprs: 12,
        layout: vec![],
        used: vec![],
        io: StageIo::Ms(MeshIo {
            outputs: vec![VsOutput {
                usage: Usage::Generic,
                row: 1,
                param: 0,
                fp16: false,
                pack2: false,
            }],
            clip_cntl: 0,
            threads: 32,
            max_vertices: 32,
            max_primitives: 32,
            topology: 2,
            lds_bytes: 0,
        }),
        code: w.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// [`bench_program`] lowered as compute, with its layout.
fn bench_lowered() -> (HostShader, MeshLayout) {
    let native = bench_program();
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let l = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: outputs(),
        prims: Vec::new(),
        mesh_stride: 32,
        view_marks: false,
        mesh_as_compute: true,
    })
    .expect("lower");
    let s = shader(HwStage::Ms, l.dxil);
    validate(&s);
    let layout = MeshLayout {
        threads: 32,
        max_vertices: 32,
        max_primitives: 32,
        vertex_dwords: 4 * outputs().len() as u32,
        primitive_dwords: 0,
    };
    (s, layout)
}

/// How a benchmark frame records its mesh draws.
#[derive(Clone, Copy, Debug)]
enum Frame {
    /// As `victory-gpu` does today: per draw, the compute pass, a
    /// transition to read, the draw, and a transition back.
    PerDraw,
    /// Every draw's compute pass first, one transition, then every draw.
    Batched,
    /// The draws alone, from what an earlier frame wrote: what drawing the
    /// same triangles with a vertex shader costs.
    DrawsOnly,
}

/// GPU time of one frame of `draws` mesh draws of `groups` groups each,
/// recorded as `frame`, in milliseconds (the median of a few runs).
fn bench_frame(
    host: &Host,
    (cs, vs, ps): (&HostShader, &HostShader, &HostShader),
    layout: &MeshLayout,
    (draws, groups): (u32, u32),
    frame: Frame,
) -> Result<f64, String> {
    let gpu = Gpu::new(host)?;
    let dev = gpu.dev;
    let cs_pso = host.compute_pipeline_with(&gpu.root, &cs.dxil)?;
    let gfx_pso = host.pipeline_with(&gpu.root, &vs.dxil, &ps.dxil)?;
    let [vertex_bytes, index_bytes, _] = layout.bytes(groups);
    let aligned = |n: u64| n.next_multiple_of(256);
    let at_indices = aligned(vertex_bytes);
    let region = at_indices + aligned(index_bytes) + 256;
    let scratch = gpu.buffer(
        D3D12_HEAP_TYPE_DEFAULT,
        region * u64::from(draws),
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    )?;
    let target = gpu.resource(
        D3D12_HEAP_TYPE_DEFAULT,
        &D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(SIZE),
            Height: SIZE,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        },
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        None,
    )?;
    let stamps = gpu.buffer(
        D3D12_HEAP_TYPE_READBACK,
        16,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )?;
    let indices = gpu.buffer(
        D3D12_HEAP_TYPE_READBACK,
        index_bytes,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )?;
    let (uav, read) = (
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_INDEX_BUFFER,
    );
    let mut times = Vec::new();
    // SAFETY: D3D12 calls with descriptions that outlive them; every object
    // lives until `run` has waited for the GPU.
    unsafe {
        let mut queries: Option<ID3D12QueryHeap> = None;
        dev.CreateQueryHeap(
            &D3D12_QUERY_HEAP_DESC {
                Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                Count: 2,
                NodeMask: 0,
            },
            &mut queries,
        )
        .map_err(err)?;
        let queries = queries.ok_or("no query heap")?;
        let rtvs: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 1,
                ..Default::default()
            })
            .map_err(err)?;
        let rtv = rtvs.GetCPUDescriptorHandleForHeapStart();
        dev.CreateRenderTargetView(&target, None, rtv);
        let frequency = gpu.queue.GetTimestampFrequency().map_err(err)? as f64;
        let base = scratch.GetGPUVirtualAddress();
        let at = |d: u32| base + u64::from(d) * region;
        let compute = |list: &ID3D12GraphicsCommandList6, d: u32| {
            list.SetComputeRootUnorderedAccessView(0, at(d));
            list.SetComputeRootUnorderedAccessView(1, at(d) + at_indices);
            list.SetComputeRootUnorderedAccessView(2, at(d) + region - 256);
            list.Dispatch(groups, 1, 1);
        };
        let draw = |list: &ID3D12GraphicsCommandList6, d: u32| {
            list.SetGraphicsRootShaderResourceView(VERTICES_SRV, at(d));
            list.IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: at(d) + at_indices,
                SizeInBytes: index_bytes as u32,
                Format: DXGI_FORMAT_R32_UINT,
            }));
            list.DrawIndexedInstanced(3 * layout.max_primitives * groups, 1, 0, 0, 0);
        };
        let graphics = |list: &ID3D12GraphicsCommandList6| {
            list.SetPipelineState(&gfx_pso);
            list.SetGraphicsRootSignature(&gpu.root);
            list.OMSetRenderTargets(1, Some(&rtv), false, None);
            list.RSSetViewports(&[D3D12_VIEWPORT {
                Width: SIZE as f32,
                Height: SIZE as f32,
                MaxDepth: 1.0,
                ..Default::default()
            }]);
            list.RSSetScissorRects(&[windows::Win32::Foundation::RECT {
                right: SIZE as i32,
                bottom: SIZE as i32,
                ..Default::default()
            }]);
            list.IASetPrimitiveTopology(
                windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
            );
        };
        let to = |b, a| [transition(&scratch, b, a)];
        // A first, untimed frame writes every region (the draws-only frames
        // read them) and checks the last draw's indices.
        for run in 0..=7 {
            let (_alloc, list) = gpu.list()?;
            let first = run == 0;
            list.ClearRenderTargetView(rtv, &[0.0; 4], None);
            list.EndQuery(&queries, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            match frame {
                _ if first => {
                    list.SetPipelineState(&cs_pso);
                    list.SetComputeRootSignature(&gpu.root);
                    for d in 0..draws {
                        compute(&list, d);
                    }
                }
                Frame::PerDraw => {
                    for d in 0..draws {
                        list.SetPipelineState(&cs_pso);
                        list.SetComputeRootSignature(&gpu.root);
                        compute(&list, d);
                        list.ResourceBarrier(&to(uav, read));
                        graphics(&list);
                        draw(&list, d);
                        list.ResourceBarrier(&to(read, uav));
                    }
                }
                Frame::Batched => {
                    list.SetPipelineState(&cs_pso);
                    list.SetComputeRootSignature(&gpu.root);
                    for d in 0..draws {
                        compute(&list, d);
                    }
                    list.ResourceBarrier(&to(uav, read));
                    graphics(&list);
                    for d in 0..draws {
                        draw(&list, d);
                    }
                    list.ResourceBarrier(&to(read, uav));
                }
                Frame::DrawsOnly => {
                    list.ResourceBarrier(&to(uav, read));
                    graphics(&list);
                    for d in 0..draws {
                        draw(&list, d);
                    }
                    list.ResourceBarrier(&to(read, uav));
                }
            }
            list.EndQuery(&queries, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            list.ResolveQueryData(&queries, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &stamps, 0);
            let copy = D3D12_RESOURCE_STATE_COPY_SOURCE;
            if first {
                list.ResourceBarrier(&to(uav, copy));
                let last = u64::from(draws - 1) * region + at_indices;
                list.CopyBufferRegion(&indices, 0, &scratch, last, index_bytes);
                list.ResourceBarrier(&to(copy, uav));
            }
            gpu.run(&list)?;
            if first {
                let got = Gpu::read(&indices, index_bytes as usize / 4)?;
                let tail = &got[got.len() - 3 * 32..];
                let group = 32 * (groups - 1);
                for lane in [0, 1, 31u32] {
                    let k = 3 * lane as usize;
                    let want = [lane, (lane + 1) % 32, (lane + 2) % 32].map(|v| group + v);
                    assert_eq!(tail[k..k + 3], want, "lane {lane}'s triangle");
                }
                continue;
            }
            let t = Gpu::read(&stamps, 4)?;
            let stamp = |k: usize| u64::from(t[2 * k]) | u64::from(t[2 * k + 1]) << 32;
            times.push((stamp(1) - stamp(0)) as f64 / frequency * 1e3);
        }
    }
    times.sort_by(f64::total_cmp);
    Ok(times[times.len() / 2])
}

/// What drawing mesh programs through the compute fallback costs on the
/// GPU, against drawing the same triangles with a vertex shader alone. Run
/// by hand on a GPU worth measuring:
/// `cargo test -p victory-shader --lib fallback_frame_cost -- --ignored --nocapture`
#[test]
#[ignore = "a benchmark; prints GPU times"]
fn fallback_frame_cost() {
    let (cs, layout) = bench_lowered();
    let vs = fallback_vs(&layout);
    let ps = pixel_shader(false);
    let host = Host::new(false).expect("no SM 6.6 hardware device");
    // (draws, wave32 groups per draw): a group of the title's is 128
    // threads, four of these.
    for shape in [(1000, 32), (2000, 16), (7000, 4), (7000, 16)] {
        let triangles = u64::from(shape.0 * shape.1 * 32);
        let mut line = format!(
            "{:>5} draws x {:>2} groups ({triangles:>8} triangles):",
            shape.0, shape.1
        );
        for frame in [Frame::PerDraw, Frame::Batched, Frame::DrawsOnly] {
            let ms = bench_frame(&host, (&cs, &vs, &ps), &layout, shape, frame)
                .unwrap_or_else(|e| panic!("{frame:?}: {e}"));
            line += &format!("  {frame:?} {ms:7.2} ms");
        }
        println!("{line}");
    }
}

/// [`program`] reading user-data dword 0 (`s8` in a mesh program) into its
/// vertices' z and `TEXCOORD0.w`, with that dword a root constant.
fn program_with_user_data() -> NativeProgram {
    let mut native = program(false);
    let (zero, user) = (vop1(0x001, 3, ZERO), vop1(0x001, 3, 8)); // v_mov_b32 v3, 0 / s8
    let words: Vec<u32> = native
        .code
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .map(|w| if w == zero { user } else { w })
        .collect();
    assert!(words.contains(&user), "the program sets v3 to 0");
    native.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    native.layout = vec![crate::native::RootParam {
        root: crate::native::RootType::Constants,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data: 0,
        slot: 0,
    }];
    native
}

/// `native` lowered as a mesh shader or, with `as_compute`, as compute, with
/// the user data it reads.
fn lowered_native(native: &NativeProgram, as_compute: bool) -> HostShader {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    let l = lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: outputs(),
        prims: Vec::new(),
        mesh_stride: 3,
        view_marks: false,
        mesh_as_compute: as_compute,
    })
    .expect("lower");
    let s = HostShader {
        user_data: l.user_data,
        ..shader(HwStage::Ms, l.dxil)
    };
    validate(&s);
    s
}

/// A root signature laid out as `victory-gpu` lays out a fallback's: the
/// mesh stage's user data (`b0` in `mesh_space`) visible to all, the pixel
/// shader's own `b0` (space 0) to the pixel stage, and the compute form's
/// outputs `u0`-`u2` in [`MESH_OUT_SPACE`].
fn fallback_root(host: &Host, mesh_space: u32) -> Result<ID3D12RootSignature, String> {
    let constants = |space, visibility| D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: 0,
                RegisterSpace: space,
                Num32BitValues: 4,
            },
        },
        ShaderVisibility: visibility,
    };
    let mut params = vec![
        constants(mesh_space, D3D12_SHADER_VISIBILITY_ALL),
        constants(super::USER_DATA_SPACE, D3D12_SHADER_VISIBILITY_PIXEL),
    ];
    params.extend((0..3).map(|r| D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: r,
                RegisterSpace: MESH_OUT_SPACE,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }));
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
                ..Default::default()
            },
        },
    };
    // SAFETY: plain D3D12 calls with descriptions that outlive them.
    unsafe {
        let mut blob = None;
        let mut errors = None;
        if D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut errors)).is_err() {
            return Err("serialization refused".into());
        }
        let blob: ID3DBlob = blob.ok_or("no root signature blob")?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        host.device.CreateRootSignature(0, bytes).map_err(err)
    }
}

/// The fallback's root signature gives the mesh stage to every stage
/// (compute sees only ALL), so in the usual spaces its `b0` would overlap
/// the pixel shader's, which D3D12 refuses (seen on an RX 470 with the
/// title, #961). Run as compute, the mesh program binds in spaces of its
/// own instead, and its pipeline matches them.
#[test]
fn the_compute_form_binds_clear_of_the_pixel_shader() {
    let native = program_with_user_data();
    let cs = lowered_native(&native, true);
    assert_eq!(cs.user_data_dwords(), 4, "the compute form reads user data");
    assert_eq!(cs.space_shift(), super::MESH_COMPUTE_SPACES);
    assert_eq!(lowered_native(&native, false).space_shift(), 0);
    assert_eq!(pixel_shader(false).space_shift(), 0);
    let Ok(host) = Host::new(false).or_else(|_| Host::new(true)) else {
        eprintln!("skipping SM 6.6 D3D12 pipeline run without Agility SDK");
        return;
    };
    // In the usual spaces: refused.
    assert!(
        fallback_root(&host, super::USER_DATA_SPACE).is_err(),
        "D3D12 accepted overlapping b0 ranges"
    );
    // In the compute form's: accepted, and its pipeline builds against it.
    let shift = super::USER_DATA_SPACE + cs.space_shift();
    let root = fallback_root(&host, shift).expect("root signature");
    host.compute_pipeline_with(&root, &cs.dxil)
        .expect("compute pipeline against the moved spaces");
}

/// Lowers `native` in `DirectVs` and `IndexCompute` modes (`ms_vs`), validates
/// both DXIL containers with `dxil.dll`, builds both PSOs against the shared
/// fallback root signature, and verifies 2-group multi-triangle GPU output on
/// the host D3D12 device matches the `mesh_as_compute` + `fallback_vs` path.
#[test]
fn direct_vs_and_index_compute_validate_and_match_fallback_render() {
    let native = program_with_user_data();
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let parts = lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: outputs(),
        prims: Vec::new(),
        mesh_stride: 3,
        view_marks: false,
        mesh_as_compute: false,
    };
    let l_vs = lower::lower_mesh_mode(&parts, lower::MeshMode::DirectVs).expect("lower DirectVs");
    let l_ic =
        lower::lower_mesh_mode(&parts, lower::MeshMode::IndexCompute).expect("lower IndexCompute");
    let direct_vs = HostShader {
        user_data: l_vs.user_data,
        ..shader(HwStage::Vs, l_vs.dxil)
    };
    let index_cs = HostShader {
        user_data: l_ic.user_data,
        ..shader(HwStage::Ms, l_ic.dxil)
    };
    assert_eq!(program_kind(&direct_vs.dxil), 1, "direct_vs must be vs_6_6");
    assert_eq!(program_kind(&index_cs.dxil), 5, "index_cs must be cs_6_6");
    validate(&direct_vs);
    validate(&index_cs);

    let cs_full = lowered_native(&native, true);
    assert_eq!(direct_vs.user_data, cs_full.user_data);
    assert_eq!(index_cs.user_data, cs_full.user_data);

    let Ok(host) = Host::new(false).or_else(|_| Host::new(true)) else {
        eprintln!("skipping SM 6.6 D3D12 pipeline run without Agility SDK");
        return;
    };
    let root = fallback_root(&host, super::USER_DATA_SPACE + super::MESH_COMPUTE_SPACES)
        .expect("fallback root signature");
    let idx_cs_pso = host
        .compute_pipeline_with(&root, &index_cs.dxil)
        .expect("index_compute PSO");
    let ps = pixel_shader(false);
    let rt_format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    let mut rt_formats = [DXGI_FORMAT_UNKNOWN; 8];
    rt_formats[0] = rt_format;
    let target_blend = D3D12_RENDER_TARGET_BLEND_DESC {
        SrcBlend: D3D12_BLEND_ONE,
        DestBlend: D3D12_BLEND_ZERO,
        BlendOp: D3D12_BLEND_OP_ADD,
        SrcBlendAlpha: D3D12_BLEND_ONE,
        DestBlendAlpha: D3D12_BLEND_ZERO,
        BlendOpAlpha: D3D12_BLEND_OP_ADD,
        RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
        ..Default::default()
    };
    let gfx_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: unsafe { std::mem::transmute_copy(&root) },
        VS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: direct_vs.dxil.as_ptr().cast(),
            BytecodeLength: direct_vs.dxil.len(),
        },
        PS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: ps.dxil.as_ptr().cast(),
            BytecodeLength: ps.dxil.len(),
        },
        BlendState: D3D12_BLEND_DESC {
            RenderTarget: [target_blend; 8],
            ..Default::default()
        },
        SampleMask: u32::MAX,
        RasterizerState: D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_NONE,
            DepthClipEnable: true.into(),
            ..Default::default()
        },
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 1,
        RTVFormats: rt_formats,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    };
    let direct_vs_pso: ID3D12PipelineState = unsafe {
        host.device
            .CreateGraphicsPipelineState(&gfx_desc)
            .expect("direct_vs + PS graphics PSO against shared fallback root")
    };

    // Execute `index_cs` for 2 groups (`g = 2`, 3 primitives/group -> 18 indices),
    // then draw `direct_vs_pso` into a 32x32 RGBA32F target and verify rendered pixels.
    let gpu = Gpu::new(&host).expect("Gpu");
    let ib_bytes = 2 * 3 * 12u64;
    let ib = gpu
        .buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            256,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )
        .expect("ib");
    let rt_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: SIZE as u64,
        Height: SIZE,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: rt_format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let rt = gpu
        .resource(
            D3D12_HEAP_TYPE_DEFAULT,
            &rt_desc,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            None,
        )
        .expect("rt");
    let readback = gpu
        .buffer(
            D3D12_HEAP_TYPE_READBACK,
            (SIZE * SIZE * 16) as u64,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
        .expect("readback");
    unsafe {
        let rtv_heap: ID3D12DescriptorHeap = host
            .device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 1,
                ..Default::default()
            })
            .unwrap();
        let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
        host.device.CreateRenderTargetView(&rt, None, rtv);
        let (_alloc, list) = gpu.list().unwrap();
        list.ClearRenderTargetView(rtv, &[0.0, 0.0, 0.0, 0.0], None);

        let ud_ms: [u32; 4] = [7.0f32.to_bits(), 0, 0, 0];
        let ud_ps: [u32; 4] = [0; 4];
        let ib_va = ib.GetGPUVirtualAddress();
        list.SetComputeRootSignature(&root);
        list.SetPipelineState(&idx_cs_pso);
        list.SetComputeRoot32BitConstants(0, 4, ud_ms.as_ptr().cast(), 0);
        list.SetComputeRootUnorderedAccessView(2, ib_va);
        list.SetComputeRootUnorderedAccessView(3, ib_va);
        list.SetComputeRootUnorderedAccessView(4, ib_va);
        list.Dispatch(2, 1, 1);

        list.ResourceBarrier(&[transition(
            &ib,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDEX_BUFFER,
        )]);
        list.SetGraphicsRootSignature(&root);
        list.SetPipelineState(&direct_vs_pso);
        list.SetGraphicsRoot32BitConstants(0, 4, ud_ms.as_ptr().cast(), 0);
        list.SetGraphicsRoot32BitConstants(1, 4, ud_ps.as_ptr().cast(), 0);
        list.OMSetRenderTargets(1, Some(&rtv), false, None);
        list.RSSetViewports(&[D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: SIZE as f32,
            Height: SIZE as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }]);
        list.RSSetScissorRects(&[windows::Win32::Foundation::RECT {
            left: 0,
            top: 0,
            right: SIZE as i32,
            bottom: SIZE as i32,
        }]);
        list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list.IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW {
            BufferLocation: ib_va,
            SizeInBytes: ib_bytes as u32,
            Format: DXGI_FORMAT_R32_UINT,
        }));
        list.DrawIndexedInstanced(2 * 3 * 3, 1, 0, 0, 0);

        list.ResourceBarrier(&[transition(
            &rt,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&readback),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: rt_format,
                        Width: SIZE,
                        Height: SIZE,
                        Depth: 1,
                        RowPitch: SIZE * 16,
                    },
                },
            },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&rt),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        gpu.run(&list).expect("run direct_vs render");
    }
    let px = Gpu::read(&readback, (SIZE * SIZE * 4) as usize).expect("readback");
    // `program_with_user_data` writes `TEXCOORD0.y = user_data[0] = 7.0` on covered triangle pixels.
    let shaded = px
        .chunks_exact(4)
        .filter(|c| (f32::from_bits(c[1]) - 7.0).abs() < 1e-4)
        .count();
    assert!(
        shaded >= 64,
        "expected shaded triangle pixels with TEXCOORD0.y == 7.0 from user_data, got {shaded}"
    );
}

/// Reference CPU mirror of `Shader::flat_record_of_group`'s unrolled 6-step
/// binary search over `end[0..64]`, padded with `u32::MAX` for `r >= R`.
fn flat_lookup_ref(end: &[u32; 64], g: u32) -> u32 {
    let mut idx = 0u32;
    for step in [32u32, 16, 8, 4, 2, 1] {
        let probe = (idx + step - 1) as usize;
        if end[probe] <= g {
            idx += step;
        }
    }
    idx.min(63)
}

#[test]
fn flat_prefix_lookup_and_table_layout() {
    assert_eq!(super::MESH_FLAT_TABLE, 3);
    assert_eq!(super::MESH_FLAT_MAX_RECORDS, 64);
    assert_eq!(super::MESH_FLAT_MAX_UD_DWORDS, 32);
    assert_eq!(super::MESH_FLAT_END_OFF, 0);
    assert_eq!(super::MESH_FLAT_START_OFF, 256);
    assert_eq!(super::MESH_FLAT_CS_UD_OFF, 512);
    assert_eq!(super::MESH_FLAT_UD_STRIDE, 128);
    assert_eq!(super::MESH_FLAT_GFX_UD_OFF, 8704);

    let cases: &[&[u32]] = &[
        &[1],
        &[5],
        &[0, 3],
        &[2, 0, 0, 4, 0, 1],
        &[0, 0, 0, 1, 0],
        &[1; 64],
        &[
            0, 2, 0, 1, 3, 0, 0, 2, 1, 0, 4, 0, 1, 1, 0, 2, 0, 3, 1, 0, 2, 0, 1, 5, 0, 1, 2, 0, 1,
            0, 3, 1, 0, 2, 1, 0, 1, 0, 2, 3, 0, 1, 0, 2, 1, 0, 3, 0, 1, 2, 0, 1, 4, 0, 2, 1, 0, 1,
            0, 2, 1, 0, 3, 2,
        ],
    ];
    for groups in cases {
        let mut end = [u32::MAX; 64];
        let mut start = [0u32; 64];
        let mut used = 0u32;
        for (r, &g) in groups.iter().enumerate() {
            start[r] = used;
            used += g;
            end[r] = used;
        }
        let mut expected_g = 0u32;
        for (r, &count) in groups.iter().enumerate() {
            for local in 0..count {
                let got_r = flat_lookup_ref(&end, expected_g);
                assert_eq!(
                    got_r, r as u32,
                    "groups={groups:?} global_g={expected_g} expected r={r} got {got_r}"
                );
                assert_eq!(expected_g - start[got_r as usize], local);
                expected_g += 1;
            }
        }
    }
}

/// Lowers `FlatCompute` + `flat_vertex_shader` + a synthetic flattened pixel
/// shader (reading `user_data` via `VICTORY_REC` + `t3`), and validates all
/// three DXIL containers with official `dxil.dll`.
#[test]
fn flat_compute_vertex_and_pixel_validate_with_dxil() {
    let native_ms = program_with_user_data();
    let p = ir::build(&native_ms.code, native_ms.wave64, native_ms.vgprs).expect("ir::build ms");
    let st = structure::structure(&p).expect("structure ms");
    let res =
        resource::track(&p, &native_ms.layout, native_ms.stage, Some(&st)).expect("resource ms");
    let io = io::raise(&p, &native_ms).expect("io ms");
    let parts = lower::Parts {
        native: &native_ms,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: outputs(),
        prims: Vec::new(),
        mesh_stride: 3,
        view_marks: false,
        mesh_as_compute: true,
    };
    let l_norm = lower::lower_with_mode(&parts, lower::MeshMode::Compute, false).expect("normal");
    let mut l_flat =
        lower::lower_with_mode(&parts, lower::MeshMode::FlatCompute, true).expect("flat compute");
    assert_eq!(l_flat.user_data, l_norm.user_data, "user_data metadata preserved");
    assert_eq!(program_kind(&l_flat.dxil), 5, "flat_compute must be cs_6_6");

    let mut flat_vs = mesh_vs::flat_vertex_shader(&outputs(), 8, 3).expect("flat_vertex_shader");
    assert_eq!(program_kind(&flat_vs), 1, "flat_vertex must be vs_6_6");

    // Synthetic PS reading root constant s0 (user_data[0] in PS) and exporting SV_Target0 = (s0, 1, 0, 1).
    let mut ps_w = Vec::new();
    ps_w.push(vop1(0x001, 0, 0)); // v_mov_b32 v0, s0 (root constant dword 0)
    ps_w.push(vop1(0x001, 1, ONE_F));
    ps_w.push(vop1(0x001, 2, ZERO));
    ps_w.push(vop1(0x001, 3, ONE_F));
    ps_w.extend(exp(0, [Some(0), Some(1), Some(2), Some(3)], true)); // exp mrt0
    ps_w.push(S_ENDPGM);
    let native_ps = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 4,
        layout: vec![crate::native::RootParam {
            slot: 0,
            user_data: 0,
            sgprs: 1,
            base_register: 0,
            table_offset_dwords: 0,
            root: crate::native::RootType::Constants,
        }],
        used: Vec::new(),
        io: StageIo::Ps {
            inputs: Vec::new(),
            input_addr: 0,
            db_shader_control: 0,
            patches: Vec::new(),
        },
        code: ps_w.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let ps_p = ir::build(&native_ps.code, native_ps.wave64, native_ps.vgprs).expect("ir::build ps");
    let ps_st = structure::structure(&ps_p).expect("structure ps");
    let ps_res = resource::track(&ps_p, &native_ps.layout, native_ps.stage, Some(&ps_st))
        .expect("resource ps");
    let ps_io = io::raise(&ps_p, &native_ps).expect("io ps");
    let ps_parts = lower::Parts {
        native: &native_ps,
        p: &ps_p,
        st: &ps_st,
        io: &ps_io,
        res: &ps_res,
        inputs: vec![element("SV_Position", 3, 4, 0)],
        outputs: vec![element("SV_Target", 16, 0, 0)],
        prims: Vec::new(),
        mesh_stride: 0,
        view_marks: false,
        mesh_as_compute: false,
    };
    let l_ps_norm = lower::lower_with_mode(&ps_parts, lower::MeshMode::Native, false)
        .expect("normal ps");
    let mut l_ps_flat = lower::lower_with_mode(&ps_parts, lower::MeshMode::Native, true)
        .expect("flat ps");
    assert!(!l_ps_flat.user_data.is_empty(), "flat PS actually reads user_data");
    assert_eq!(l_ps_flat.user_data, l_ps_norm.user_data, "flat PS keeps user_data list");
    assert_eq!(program_kind(&l_ps_flat.dxil), 0, "flat_ps must be ps_6_6");

    if let Some(dll) = validator::Validator::default_path()
        && let Ok(mut v) = validator::Validator::load(Some(&dll))
    {
        v.validate(&mut l_flat.dxil).expect("flat_compute DXIL valid");
        v.validate(&mut flat_vs).expect("flat_vertex DXIL valid");
        v.validate(&mut l_ps_flat.dxil).expect("flat_pixel DXIL valid");
    }

    // End-to-end GPU verification on the host D3D12 device:
    // 3 records (g=1 cs_ud=3.0 gfx_ud=10.0; g=0 skipped; g=1 cs_ud=7.0 gfx_ud=20.0)
    // executed in ONE Dispatch(2,1,1) + ONE DrawIndexed(18,1,0,0,0) under a
    // rootless-UD flat root signature (u0..u2 + t0..t3 in MESH_OUT_SPACE).
    let Ok(host) = Host::new(false).or_else(|_| Host::new(true)) else {
        eprintln!("skipping flat GPU render check without Agility SDK");
        return;
    };
    let (uav, srv) = (D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_ROOT_PARAMETER_TYPE_SRV);
    let (all, vtx) = (D3D12_SHADER_VISIBILITY_ALL, D3D12_SHADER_VISIBILITY_VERTEX);
    let params: Vec<D3D12_ROOT_PARAMETER1> = [
        (0u32, uav, all),
        (1, uav, all),
        (2, uav, all),
        (0, srv, vtx),
        (1, srv, vtx),
        (2, srv, vtx),
        (super::MESH_FLAT_TABLE, srv, all),
    ]
    .into_iter()
    .map(|(reg, kind, vis)| D3D12_ROOT_PARAMETER1 {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: reg,
                RegisterSpace: MESH_OUT_SPACE,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
            },
        },
        ShaderVisibility: vis,
    })
    .collect();
    let rs_desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
                ..Default::default()
            },
        },
    };
    let root: ID3D12RootSignature = unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut errs: Option<ID3DBlob> = None;
        D3D12SerializeVersionedRootSignature(&rs_desc, &mut blob, Some(&mut errs))
            .expect("serialize flat root");
        let blob = blob.unwrap();
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        host.device.CreateRootSignature(0, bytes).expect("flat root")
    };
    let flat_cs_pso = host
        .compute_pipeline_with(&root, &l_flat.dxil)
        .expect("flat_compute PSO");

    const SIZE: u32 = 32;
    let rt_format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    let mut rt_formats = [DXGI_FORMAT_UNKNOWN; 8];
    rt_formats[0] = rt_format;
    let target_blend = D3D12_RENDER_TARGET_BLEND_DESC {
        RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
        ..Default::default()
    };
    let gfx_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: unsafe { std::mem::transmute_copy(&root) },
        VS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: flat_vs.as_ptr().cast(),
            BytecodeLength: flat_vs.len(),
        },
        PS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: l_ps_flat.dxil.as_ptr().cast(),
            BytecodeLength: l_ps_flat.dxil.len(),
        },
        BlendState: D3D12_BLEND_DESC {
            RenderTarget: [target_blend; 8],
            ..Default::default()
        },
        SampleMask: u32::MAX,
        RasterizerState: D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_NONE,
            DepthClipEnable: true.into(),
            ..Default::default()
        },
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 1,
        RTVFormats: rt_formats,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let flat_gfx_pso: ID3D12PipelineState = unsafe {
        host.device
            .CreateGraphicsPipelineState(&gfx_desc)
            .expect("flat_vertex + flat_pixel PSO")
    };

    // Build per-run flat table (`t3`):
    // rec 0: g=1 (end=1, start=0, cs_ud[0]=3.0, gfx_ud[0]=10.0)
    // rec 1: g=0 (end=1, start=1, cs_ud[0]=99.0, gfx_ud[0]=99.0) — skipped!
    // rec 2: g=1 (end=2, start=1, cs_ud[0]=7.0, gfx_ud[0]=20.0)
    let table_dwords = ((super::MESH_FLAT_GFX_UD_OFF + 3 * super::MESH_FLAT_UD_STRIDE) / 4) as usize;
    let mut table = vec![0u32; table_dwords];
    for r in 0..64 {
        table[r] = u32::MAX;
    }
    table[0] = 1;
    table[1] = 1;
    table[2] = 2;
    table[64] = 0;
    table[65] = 1;
    table[66] = 1;
    let cs_base = (super::MESH_FLAT_CS_UD_OFF / 4) as usize;
    let gfx_base = (super::MESH_FLAT_GFX_UD_OFF / 4) as usize;
    table[cs_base] = 3.0f32.to_bits();
    table[cs_base + 32] = 99.0f32.to_bits();
    table[cs_base + 64] = 7.0f32.to_bits();
    table[gfx_base] = 10.0f32.to_bits();
    table[gfx_base + 32] = 99.0f32.to_bits();
    table[gfx_base + 64] = 20.0f32.to_bits();

    let gpu = Gpu::new(&host).expect("Gpu");
    let tbl_buf = gpu
        .buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            (table_dwords * 4) as u64,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )
        .expect("tbl");
    let vb = gpu
        .buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            256,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )
        .expect("vb");
    let ib = gpu
        .buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            256,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )
        .expect("ib");
    let vb_rb = gpu
        .buffer(
            D3D12_HEAP_TYPE_READBACK,
            256,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
        .expect("vb_rb");
    let ib_rb = gpu
        .buffer(
            D3D12_HEAP_TYPE_READBACK,
            256,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
        .expect("ib_rb");
    let rt_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: SIZE as u64,
        Height: SIZE,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: rt_format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let rt = gpu
        .resource(D3D12_HEAP_TYPE_DEFAULT, &rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)
        .expect("rt");
    let rt_rb = gpu
        .buffer(
            D3D12_HEAP_TYPE_READBACK,
            (SIZE * SIZE * 16) as u64,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
        .expect("rt_rb");

    unsafe {
        let mut p = std::ptr::null_mut();
        tbl_buf.Map(0, None, Some(&mut p)).unwrap();
        std::ptr::copy_nonoverlapping(table.as_ptr(), p.cast::<u32>(), table.len());
        tbl_buf.Unmap(0, None);

        let rtv_heap: ID3D12DescriptorHeap = host
            .device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 1,
                ..Default::default()
            })
            .unwrap();
        let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
        host.device.CreateRenderTargetView(&rt, None, rtv);

        let (_alloc, list) = gpu.list().unwrap();
        list.ClearRenderTargetView(rtv, &[0.0, 0.0, 0.0, 0.0], None);

        let vb_va = vb.GetGPUVirtualAddress();
        let ib_va = ib.GetGPUVirtualAddress();
        let tbl_va = tbl_buf.GetGPUVirtualAddress();
        list.SetComputeRootSignature(&root);
        list.SetPipelineState(&flat_cs_pso);
        list.SetComputeRootUnorderedAccessView(0, vb_va);
        list.SetComputeRootUnorderedAccessView(1, ib_va);
        list.SetComputeRootUnorderedAccessView(2, ib_va);
        list.SetComputeRootShaderResourceView(6, tbl_va);
        list.Dispatch(2, 1, 1);

        let read_s =
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_INDEX_BUFFER;
        list.ResourceBarrier(&[
            transition(&vb, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, read_s),
            transition(&ib, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, read_s),
        ]);

        list.SetGraphicsRootSignature(&root);
        list.SetPipelineState(&flat_gfx_pso);
        list.SetGraphicsRootShaderResourceView(3, vb_va);
        list.SetGraphicsRootShaderResourceView(4, ib_va);
        list.SetGraphicsRootShaderResourceView(5, ib_va);
        list.SetGraphicsRootShaderResourceView(6, tbl_va);
        list.OMSetRenderTargets(1, Some(&rtv), false, None);
        list.RSSetViewports(&[D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: SIZE as f32,
            Height: SIZE as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }]);
        list.RSSetScissorRects(&[windows::Win32::Foundation::RECT {
            left: 0,
            top: 0,
            right: SIZE as i32,
            bottom: SIZE as i32,
        }]);
        list.IASetPrimitiveTopology(
            windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
        );
        list.IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW {
            BufferLocation: ib_va,
            SizeInBytes: 2 * 3 * 12,
            Format: DXGI_FORMAT_R32_UINT,
        }));
        list.DrawIndexedInstanced(2 * 3 * 3, 1, 0, 0, 0);

        list.ResourceBarrier(&[
            transition(&vb, read_s, D3D12_RESOURCE_STATE_COPY_SOURCE),
            transition(&ib, read_s, D3D12_RESOURCE_STATE_COPY_SOURCE),
            transition(&rt, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE),
        ]);
        list.CopyBufferRegion(&vb_rb, 0, &vb, 0, 256);
        list.CopyBufferRegion(&ib_rb, 0, &ib, 0, 256);
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&rt_rb),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: rt_format,
                        Width: SIZE,
                        Height: SIZE,
                        Depth: 1,
                        RowPitch: SIZE * 16,
                    },
                },
            },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&rt),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        gpu.run(&list).expect("run flat compute+draw");
    }

    // Check `u0` vertices: 8 dwords/vertex (`pos0` [0..4], `texcoord0` [4..8]).
    // Group 0 (record 0) writes `cs_ud[0] = 3.0` to `pos0.z` (dword 2).
    // Group 1 (record 2, skipping zero-group record 1) writes `cs_ud[2] = 7.0` to `pos0.z` (vertex 3 -> dword 24+2=26).
    let vtx_words = Gpu::read(&vb_rb, 64).expect("vb readback");
    assert_eq!(f32::from_bits(vtx_words[2]), 3.0, "rec0 cs_ud from t3");
    assert_eq!(f32::from_bits(vtx_words[26]), 7.0, "rec2 cs_ud from t3 (skipping rec1)");
    // Check `u1` indices: global vertex indices [0,1,2] for group 0, [3,4,5] for group 1.
    let idx_words = Gpu::read(&ib_rb, 18).expect("ib readback");
    assert_eq!(&idx_words[0..3], &[0, 1, 2], "group 0 global indices");
    assert_eq!(&idx_words[9..12], &[3, 4, 5], "group 1 global indices");
    // Check rendered pixels: group 1 (rec 2) draws after group 0, so covered pixels get
    // `flat_pixel` reading `gfx_ud[2][0] = 20.0` via `VICTORY_REC = 2`!
    let px = Gpu::read(&rt_rb, (SIZE * SIZE * 4) as usize).expect("rt readback");
    let rec2_px = px
        .chunks_exact(4)
        .filter(|c| (f32::from_bits(c[0]) - 20.0).abs() < 1e-4)
        .count();
    assert!(
        rec2_px >= 64,
        "expected >= 64 pixels shaded with gfx_ud[2]=20.0 via VICTORY_REC=2, got {rec2_px}"
    );
}
