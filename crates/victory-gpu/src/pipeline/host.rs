//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`victory_shader::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use std::ffi::{CStr, CString};
use std::sync::Arc;

use victory_shader::emit::{
    MEMORY_SPACE, MESH_COMPUTE_SPACES, MESH_FLAT_TABLE, MESH_OUT_SPACE, ROOT_CBV_SPACE,
    SAMPLER_SPACE, USER_DATA_SPACE,
};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;

use super::{Shader, Translated};
use crate::host::host;

/// A stream's graphics state, owned (the title's stream lives only for the
/// creation call). Subobjects the stream leaves out keep D3D12's defaults.
pub(crate) struct GraphicsState {
    blend: D3D12_BLEND_DESC,
    sample_mask: u32,
    rasterizer: D3D12_RASTERIZER_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC,
    /// Input elements, their names pointing into `names`.
    inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    names: Vec<CString>,
    strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    depth_format: DXGI_FORMAT,
    samples: DXGI_SAMPLE_DESC,
}

impl Default for GraphicsState {
    fn default() -> Self {
        let target = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        GraphicsState {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                StencilReadMask: 0xff,
                StencilWriteMask: 0xff,
                FrontFace: keep,
                BackFace: keep,
                ..Default::default()
            },
            inputs: Vec::new(),
            names: Vec::new(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
        }
    }
}

/// Whether the host device has conservative rasterization (tier 1 or more).
/// rx580: GCN has none, and a pipeline asking for it is refused with
/// E_INVALIDARG (hair, some decals); without a host device the title's
/// setting is kept.
fn conservative_raster() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Not cached before the host device is there.
    let Some(h) = host() else { return true };
    *ON.get_or_init(|| {
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: a plain query that fills our structure.
        let ok = unsafe {
            h.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        }
        .is_ok();
        let on = !ok || options.ConservativeRasterizationTier != D3D12_CONSERVATIVE_RASTERIZATION_TIER_NOT_SUPPORTED;
        if !on {
            tracing::info!("the host has no conservative rasterization: pipelines asking for it are made without");
        }
        on
    })
}

impl GraphicsState {
    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers).
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) {
        // SAFETY: the caller passes a whole subobject.
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => {
                    self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned();
                    // A host without conservative rasterization (GCN: RX 580)
                    // refuses the whole pipeline; drawn without it instead.
                    if self.rasterizer.ConservativeRaster != D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF
                        && !conservative_raster()
                    {
                        self.rasterizer.ConservativeRaster = D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF;
                    }
                }
                11 => self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned(),
                21 => {
                    // shortcut: the depth bounds test is dropped (the host
                    // pipeline uses the plain description); bring it back
                    // with a stream if a title enables it.
                    let d = data.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: d.DepthEnable,
                        DepthWriteMask: d.DepthWriteMask,
                        DepthFunc: d.DepthFunc,
                        StencilEnable: d.StencilEnable,
                        StencilReadMask: d.StencilReadMask,
                        StencilWriteMask: d.StencilWriteMask,
                        FrontFace: d.FrontFace,
                        BackFace: d.BackFace,
                    };
                }
                12 => {
                    let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                    if layout.pInputElementDescs.is_null() {
                        return;
                    }
                    let elements = std::slice::from_raw_parts(
                        layout.pInputElementDescs,
                        layout.NumElements as usize,
                    );
                    self.names = elements
                        .iter()
                        .map(|e| CStr::from_ptr(e.SemanticName.0.cast()).to_owned())
                        .collect();
                    self.inputs = elements
                        .iter()
                        .zip(&self.names)
                        .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                            SemanticName: PCSTR(name.as_ptr().cast()),
                            Format: DXGI_FORMAT(
                                crate::resource::pc_format(e.Format.0 as u32) as i32
                            ),
                            ..*e
                        })
                        .collect();
                }
                13 => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                14 => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                15 => {
                    self.targets = data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    for f in &mut self.targets.RTFormats {
                        f.0 = crate::resource::target_format(crate::resource::pc_format(f.0 as u32)) as i32;
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.depth_format = DXGI_FORMAT(crate::resource::pc_format(f) as i32);
                }
                17 => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => {}
            }
        }
    }

    /// Everything the state holds, as text: part of a pipeline's name in
    /// the library and of the key a title pipeline is started early by.
    pub(crate) fn describe(&self) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .zip(&self.names)
            .map(|(e, name)| {
                format!(
                    "{name:?} {} {} {} {} {} {}",
                    e.SemanticIndex, e.Format.0, e.InputSlot, e.AlignedByteOffset, e.InputSlotClass.0, e.InstanceDataStepRate
                )
            })
            .collect();
        format!(
            "{:?} {} {:?} {:?} {inputs:?} {} {} {:?} {} {:?}",
            self.blend,
            self.sample_mask,
            self.rasterizer,
            self.depth,
            self.strip_cut.0,
            self.topology.0,
            self.targets,
            self.depth_format.0,
            self.samples
        )
    }

    /// The vertex buffer slots the input layout reads.
    fn slots(&self) -> u32 {
        self.inputs
            .iter()
            .fold(0, |m, e| m | 1 << e.InputSlot.min(31))
    }

    /// The input elements with their byte offsets worked out.
    fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.InputSlot.min(31) as usize;
                let format = e.Format.0 as u32;
                let bytes = crate::resource::element(format).map_or(0, |(b, _)| b as u32);
                // An appended element starts at the next multiple of
                // min(4, its size) after the previous one, where D3D12 (and
                // vkd3d) place it; the host pipeline gets the title's
                // descriptions, so the offsets read here must match.
                let offset = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                    next[slot]
                        .checked_next_multiple_of(bytes.clamp(1, 4))
                        .unwrap_or(u32::MAX)
                } else {
                    e.AlignedByteOffset
                };
                next[slot] = offset.saturating_add(bytes);
                Input {
                    slot: slot as u32,
                    offset,
                    format,
                    per_instance: e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                }
            })
            .collect()
    }
}

/// One input element: vertex buffer slot, byte offset, format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// The console's own primitive topology types.
const RECTANGLES: i32 = 19;
const QUADS: i32 = 32;

/// One stage of a host pipeline and where its bindings go.
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
    /// The root parameter of its user data, and its size in dwords.
    pub(crate) user_data: Option<(u32, u32)>,
    /// Root parameters of its root views: (title root parameter, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    pub(crate) root_uavs: Vec<(u8, u32)>,
    /// Our root parameters of the title-memory page table and of the
    /// written-pages bitmap (`crate::memory`), if it reads or writes there.
    pub(crate) memory: Option<u32>,
    pub(crate) memory_dirty: Option<u32>,
    /// Our root parameter of the heap's view addresses (`crate::memory`).
    pub(crate) view_addresses: Option<u32>,
}

impl Stage {
    pub(crate) fn translated(&self) -> &Translated {
        self.shader
            .translated()
            .expect("host pipelines are made from translated shaders")
    }
}

/// Background-compiled `(index_compute_pso, direct_vs_pso)` pair for `ms_vs=1`.
struct MsVsJob {
    root: ID3D12RootSignature,
    root_blob: Vec<u8>,
    idx_cs_dxil: Vec<u8>,
    direct_vs_dxil: Vec<u8>,
    ps_dxil: Vec<u8>,
    state_desc: String,
    blend: D3D12_BLEND_DESC,
    sample_mask: u32,
    rasterizer: D3D12_RASTERIZER_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC,
    num_rts: u32,
    rt_formats: [DXGI_FORMAT; 8],
    depth_format: DXGI_FORMAT,
    samples: DXGI_SAMPLE_DESC,
    label: String,
}
// SAFETY: D3D12 root signatures and owned POD graphics state descriptions are Send.
unsafe impl Send for MsVsJob {}

struct MsVsPair(ID3D12PipelineState, ID3D12PipelineState);
// SAFETY: D3D12 pipeline state objects are free-threaded.
unsafe impl Send for MsVsPair {}
// SAFETY: as above.
unsafe impl Sync for MsVsPair {}

pub(crate) struct MsVsSlot {
    /// `0` = not started, `1` = queued/compiling, `2` = ready, `3` = refused.
    state: std::sync::atomic::AtomicU8,
    ready: std::sync::OnceLock<MsVsPair>,
    job: std::sync::Mutex<Option<MsVsJob>>,
}

static MS_VS_MAKING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MS_VS_QUEUE: std::sync::Mutex<std::collections::VecDeque<Arc<MsVsSlot>>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
static MS_VS_WAKE: std::sync::Condvar = std::sync::Condvar::new();

pub(crate) fn ms_vs_making() -> u64 {
    MS_VS_MAKING.load(std::sync::atomic::Ordering::Relaxed)
}

/// Thread ids of the live `ms_vs` compile workers.
static MS_VS_WORKERS: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());

fn spawn_ms_vs_worker() {
    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let _ = std::thread::Builder::new()
        .name(format!("victory-ms-vs-{n}"))
        .spawn(|| {
            // SAFETY: a plain call.
            let id = unsafe { windows::Win32::System::Threading::GetCurrentThreadId() };
            MS_VS_WORKERS.lock().unwrap_or_else(|e| e.into_inner()).push(id);
            ms_vs_worker_loop(id);
        });
}

/// Worker thread `id` was lost to a driver compile that crashed or never
/// ends (library.rs parks or abandons it): if it was an `ms_vs` worker, its
/// slot stays on the compute fallback and a new worker takes its place, so
/// the rest of the queue still gets made. Returns whether it was one.
pub(super) fn ms_vs_worker_lost(id: u32) -> bool {
    {
        let mut w = MS_VS_WORKERS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(i) = w.iter().position(|&t| t == id) else { return false };
        w.swap_remove(i);
    }
    MS_VS_MAKING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    tracing::warn!(thread = id, "ms_vs: compile worker lost to the driver, starting another");
    spawn_ms_vs_worker();
    true
}

fn enqueue_ms_vs_slot(slot: Arc<MsVsSlot>) {
    static WORKERS: std::sync::Once = std::sync::Once::new();
    WORKERS.call_once(|| {
        for _ in 0..2 {
            spawn_ms_vs_worker();
        }
    });
    MS_VS_MAKING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    MS_VS_QUEUE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back(slot);
    MS_VS_WAKE.notify_one();
}

fn ms_vs_worker_loop(id: u32) {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    loop {
        // Abandoned while the driver held it (a replacement already runs and
        // its slot was given up): leave quietly.
        if !MS_VS_WORKERS.lock().unwrap_or_else(|e| e.into_inner()).contains(&id) {
            return;
        }
        let slot = {
            let mut q = MS_VS_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(s) = q.pop_front() {
                    break s;
                }
                q = MS_VS_WAKE.wait(q).unwrap_or_else(|e| e.into_inner());
            }
        };
        let built = (|| -> Option<MsVsPair> {
            let host = host()?;
            let job = slot.job.lock().unwrap_or_else(|e| e.into_inner()).take()?;
            let bytes = |dxil: &[u8]| D3D12_SHADER_BYTECODE {
                pShaderBytecode: dxil.as_ptr().cast(),
                BytecodeLength: dxil.len(),
            };
            let cs = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: borrowed pointer outliving the call.
                pRootSignature: unsafe { std::mem::transmute_copy(&job.root) },
                CS: bytes(&job.idx_cs_dxil),
                ..Default::default()
            };
            let cs_name = super::library::name(
                "mesh-ms-vs-cs",
                &job.root_blob,
                &[&job.idx_cs_dxil],
                "",
            );
            let idx_cs_pso = super::library::pipeline(
                &cs_name,
                |library, name| unsafe { library.LoadComputePipeline(name, &cs) },
                || unsafe { host.device.CreateComputePipelineState(&cs) },
            )
            .ok()?;

            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                // SAFETY: borrowed pointer outliving the call.
                pRootSignature: unsafe { std::mem::transmute_copy(&job.root) },
                VS: bytes(&job.direct_vs_dxil),
                PS: bytes(&job.ps_dxil),
                BlendState: job.blend,
                SampleMask: job.sample_mask,
                RasterizerState: job.rasterizer,
                DepthStencilState: job.depth,
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: job.num_rts,
                RTVFormats: job.rt_formats,
                DSVFormat: job.depth_format,
                SampleDesc: job.samples,
                ..Default::default()
            };
            let vs_name = super::library::name(
                "mesh-ms-vs",
                &job.root_blob,
                &[&job.direct_vs_dxil, &job.ps_dxil],
                &job.state_desc,
            );
            let direct_vs_pso = super::library::pipeline(
                &vs_name,
                |library, name| unsafe { library.LoadGraphicsPipeline(name, &desc) },
                || unsafe { host.device.CreateGraphicsPipelineState(&desc) },
            )
            .ok()?;
            crate::host::name(&idx_cs_pso, || format!("{} ms_vs idx_cs", job.label));
            crate::host::name(&direct_vs_pso, || format!("{} ms_vs vs", job.label));
            Some(MsVsPair(idx_cs_pso, direct_vs_pso))
        })();
        match built {
            Some(pair) => {
                let _ = slot.ready.set(pair);
                slot.state.store(2, Release);
            }
            None => {
                slot.state.store(3, Release);
            }
        }
        if !MS_VS_WORKERS.lock().unwrap_or_else(|e| e.into_inner()).contains(&id) {
            return; // abandoned: ms_vs_worker_lost already counted it
        }
        MS_VS_MAKING.fetch_sub(1, Relaxed);
    }
}

/// Ready flattened compute + graphics pipeline pair (`ei_flat=1`) under its own
/// compact root signature (no `b0` user-data root constants; adds `t3` in
/// `MESH_OUT_SPACE` with `VISIBILITY_ALL`).
pub(crate) struct FlatPipeline {
    pub(crate) root: ID3D12RootSignature,
    pub(crate) compute: ID3D12PipelineState,
    pub(crate) graphics: ID3D12PipelineState,
    /// Non-user-data bindings matching `self.root` (`user_data` is `None`).
    pub(crate) stages: Vec<Stage>,
    pub(crate) marks: Option<(u32, u32)>,
    pub(crate) mesh_marks: Option<(u32, u32)>,
    /// Root parameters of `u0..u2` in `MESH_OUT_SPACE`.
    pub(crate) outputs: [u32; 3],
    /// Root parameters of `t0..t2` in `MESH_OUT_SPACE`.
    pub(crate) inputs: [u32; 3],
    /// Root parameter of `t3` (`MESH_FLAT_TABLE`) in `MESH_OUT_SPACE` (`VISIBILITY_ALL`).
    pub(crate) table: u32,
}
// SAFETY: D3D12 objects and Arc<Shader> are Send + Sync.
unsafe impl Send for FlatPipeline {}
// SAFETY: as above.
unsafe impl Sync for FlatPipeline {}

struct FlatJob {
    mesh_shader: Arc<Shader>,
    ps_shader: Option<Arc<Shader>>,
    state_desc: String,
    blend: D3D12_BLEND_DESC,
    sample_mask: u32,
    rasterizer: D3D12_RASTERIZER_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC,
    num_rts: u32,
    rt_formats: [DXGI_FORMAT; 8],
    depth_format: DXGI_FORMAT,
    samples: DXGI_SAMPLE_DESC,
    aniso_point_mip_supported: bool,
    label: String,
}
// SAFETY: owned POD D3D12 state descriptions + Arc<Shader>.
unsafe impl Send for FlatJob {}

pub(crate) struct FlatSlot {
    /// `0` = not started, `1` = queued/compiling, `2` = ready, `3` = refused.
    state: std::sync::atomic::AtomicU8,
    ready: std::sync::OnceLock<FlatPipeline>,
    job: std::sync::Mutex<Option<FlatJob>>,
}

static FLAT_MAKING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FLAT_QUEUE: std::sync::Mutex<std::collections::VecDeque<Arc<FlatSlot>>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
static FLAT_WAKE: std::sync::Condvar = std::sync::Condvar::new();
static FLAT_WORKERS: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());

pub(crate) fn flat_making() -> u64 {
    FLAT_MAKING.load(std::sync::atomic::Ordering::Relaxed)
}

fn spawn_flat_worker() {
    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let _ = std::thread::Builder::new()
        .name(format!("victory-flat-{n}"))
        .spawn(|| {
            // SAFETY: plain Win32 query.
            let id = unsafe { windows::Win32::System::Threading::GetCurrentThreadId() };
            FLAT_WORKERS.lock().unwrap_or_else(|e| e.into_inner()).push(id);
            flat_worker_loop(id);
        });
}

/// Respawns a `victory-flat` compile worker if `library.rs` parked/abandoned it
/// after an AMD driver compiler crash or hang.
pub(super) fn flat_worker_lost(id: u32) -> bool {
    {
        let mut w = FLAT_WORKERS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(i) = w.iter().position(|&t| t == id) else { return false };
        w.swap_remove(i);
    }
    FLAT_MAKING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    tracing::warn!(thread = id, "ei_flat: compile worker lost to the driver, starting another");
    spawn_flat_worker();
    true
}

fn enqueue_flat_slot(slot: Arc<FlatSlot>) {
    static WORKERS: std::sync::Once = std::sync::Once::new();
    WORKERS.call_once(|| {
        for _ in 0..2 {
            spawn_flat_worker();
        }
    });
    FLAT_MAKING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    FLAT_QUEUE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back(slot);
    FLAT_WAKE.notify_one();
}

fn flat_worker_loop(id: u32) {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    loop {
        if !FLAT_WORKERS.lock().unwrap_or_else(|e| e.into_inner()).contains(&id) {
            return;
        }
        let slot = {
            let mut q = FLAT_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(s) = q.pop_front() {
                    break s;
                }
                q = FLAT_WAKE.wait(q).unwrap_or_else(|e| e.into_inner());
            }
        };
        let built = (|| -> Option<FlatPipeline> {
            let host = host()?;
            let job = slot.job.lock().unwrap_or_else(|e| e.into_inner()).take()?;
            let fb = job.mesh_shader.mesh_fallback()?;
            let flat_cs = fb.flat_compute.as_ref()?;
            let flat_vs = fb.flat_vertex.as_ref()?;
            let norm_cs = &job.mesh_shader.translated()?.host;
            if flat_cs.user_data != norm_cs.user_data {
                return None;
            }

            let ps_stage_info: Option<(&victory_shader::emit::HostShader, &[u8])> =
                match &job.ps_shader {
                    None => None,
                    Some(ps) => {
                        let norm = &ps.translated()?.host;
                        if norm.user_data.is_empty() {
                            Some((norm, norm.dxil.as_slice()))
                        } else {
                            let flat = &ps.flat_pixel()?.host;
                            if flat.user_data != norm.user_data
                                || flat.root_cbvs != norm.root_cbvs
                                || flat.root_srvs != norm.root_srvs
                                || flat.root_uavs != norm.root_uavs
                                || flat.static_samplers != norm.static_samplers
                                || flat.memory != norm.memory
                                || flat.memory_writes != norm.memory_writes
                                || flat.view_addresses != norm.view_addresses
                                || flat.view_marks != norm.view_marks
                            {
                                return None;
                            }
                            Some((flat, flat.dxil.as_slice()))
                        }
                    }
                };

            let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
            let mut samplers = Vec::new();
            let mut bound = Vec::new();

            let mut stage_entries: Vec<(&Arc<Shader>, &victory_shader::emit::HostShader, D3D12_SHADER_VISIBILITY, u32)> =
                vec![(&job.mesh_shader, flat_cs, D3D12_SHADER_VISIBILITY_ALL, MESH_COMPUTE_SPACES)];
            if let (Some(ps_s), Some((ps_h, _))) = (&job.ps_shader, ps_stage_info) {
                stage_entries.push((ps_s, ps_h, D3D12_SHADER_VISIBILITY_PIXEL, 0));
            }

            for &(shader, t, visibility, shift) in &stage_entries {
                let mut stage = Stage {
                    shader: shader.clone(),
                    user_data: None,
                    root_cbvs: Vec::new(),
                    root_srvs: Vec::new(),
                    root_uavs: Vec::new(),
                    memory: None,
                    memory_dirty: None,
                    view_addresses: None,
                };
                for (slots, kind, out) in [
                    (&t.root_cbvs, D3D12_ROOT_PARAMETER_TYPE_CBV, &mut stage.root_cbvs),
                    (&t.root_srvs, D3D12_ROOT_PARAMETER_TYPE_SRV, &mut stage.root_srvs),
                    (&t.root_uavs, D3D12_ROOT_PARAMETER_TYPE_UAV, &mut stage.root_uavs),
                ] {
                    for &slot in slots {
                        out.push((slot, params.len() as u32));
                        params.push(D3D12_ROOT_PARAMETER1 {
                            ParameterType: kind,
                            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                    ShaderRegister: u32::from(slot),
                                    RegisterSpace: ROOT_CBV_SPACE + shift,
                                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                                },
                            },
                            ShaderVisibility: visibility,
                        });
                    }
                }
                for (used, kind, register, out) in [
                    (t.memory, D3D12_ROOT_PARAMETER_TYPE_SRV, 0, &mut stage.memory),
                    (t.memory_writes, D3D12_ROOT_PARAMETER_TYPE_UAV, 0, &mut stage.memory_dirty),
                    (t.view_addresses, D3D12_ROOT_PARAMETER_TYPE_SRV, 1, &mut stage.view_addresses),
                ] {
                    if used {
                        *out = Some(params.len() as u32);
                        params.push(D3D12_ROOT_PARAMETER1 {
                            ParameterType: kind,
                            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                    ShaderRegister: register,
                                    RegisterSpace: MEMORY_SPACE + shift,
                                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                                },
                            },
                            ShaderVisibility: visibility,
                        });
                    }
                }
                for (n, s) in t.static_samplers.iter().enumerate() {
                    samplers.push(D3D12_STATIC_SAMPLER_DESC {
                        Filter: D3D12_FILTER(
                            s.filter_for_host(job.aniso_point_mip_supported) as i32,
                        ),
                        AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                        AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                        AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                        MipLODBias: s.mip_lod_bias,
                        MaxAnisotropy: s.max_anisotropy,
                        ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                        BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                        MinLOD: s.min_lod,
                        MaxLOD: s.max_lod,
                        ShaderRegister: n as u32,
                        RegisterSpace: SAMPLER_SPACE + shift,
                        ShaderVisibility: visibility,
                    });
                }
                bound.push(stage);
            }

            let pair = |params: &mut Vec<D3D12_ROOT_PARAMETER1>, space: u32| {
                let first = params.len() as u32;
                for (kind, register) in [
                    (D3D12_ROOT_PARAMETER_TYPE_SRV, victory_shader::emit::VIEW_MARKS),
                    (D3D12_ROOT_PARAMETER_TYPE_UAV, victory_shader::emit::VIEW_WRITES),
                ] {
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: kind,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                ShaderRegister: register,
                                RegisterSpace: space,
                                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                            },
                        },
                        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                    });
                }
                (first, first + 1)
            };
            let mesh_marks = flat_cs
                .view_marks
                .then(|| pair(&mut params, MEMORY_SPACE + MESH_COMPUTE_SPACES));
            let marks = ps_stage_info
                .is_some_and(|(h, _)| h.view_marks)
                .then(|| pair(&mut params, MEMORY_SPACE));

            let first = params.len() as u32;
            let (uav, srv) = (D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_ROOT_PARAMETER_TYPE_SRV);
            let (all, vertex) = (D3D12_SHADER_VISIBILITY_ALL, D3D12_SHADER_VISIBILITY_VERTEX);
            for (register, kind, visibility) in [
                (0, uav, all),
                (1, uav, all),
                (2, uav, all),
                (0, srv, vertex),
                (1, srv, vertex),
                (2, srv, vertex),
                (MESH_FLAT_TABLE, srv, all),
            ] {
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: kind,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                            ShaderRegister: register,
                            RegisterSpace: MESH_OUT_SPACE,
                            Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
            let outputs = [first, first + 1, first + 2];
            let inputs = [first + 3, first + 4, first + 5];
            let table = first + 6;

            let (root, root_blob) = root_signature(&host.device, &params, &samplers, false).ok()?;
            let bytes = |dxil: &[u8]| D3D12_SHADER_BYTECODE {
                pShaderBytecode: dxil.as_ptr().cast(),
                BytecodeLength: dxil.len(),
            };
            let cs_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: borrowed pointer outliving the call.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: bytes(&flat_cs.dxil),
                ..Default::default()
            };
            let cs_name = super::library::name("mesh-flat-cs", &root_blob, &[&flat_cs.dxil], "");
            let compute = super::library::pipeline(
                &cs_name,
                |library, name| unsafe { library.LoadComputePipeline(name, &cs_desc) },
                || unsafe { host.device.CreateComputePipelineState(&cs_desc) },
            )
            .ok()?;

            let ps_dxil = ps_stage_info.map_or(&[][..], |(_, b)| b);
            let gfx_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                // SAFETY: borrowed pointer outliving the call.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                VS: bytes(&flat_vs.dxil),
                PS: if ps_dxil.is_empty() {
                    D3D12_SHADER_BYTECODE::default()
                } else {
                    bytes(ps_dxil)
                },
                BlendState: job.blend,
                SampleMask: job.sample_mask,
                RasterizerState: job.rasterizer,
                DepthStencilState: job.depth,
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: job.num_rts,
                RTVFormats: job.rt_formats,
                DSVFormat: job.depth_format,
                SampleDesc: job.samples,
                ..Default::default()
            };
            let gfx_name = super::library::name(
                "mesh-flat",
                &root_blob,
                &[&flat_vs.dxil, ps_dxil],
                &job.state_desc,
            );
            let graphics = super::library::pipeline(
                &gfx_name,
                |library, name| unsafe { library.LoadGraphicsPipeline(name, &gfx_desc) },
                || unsafe { host.device.CreateGraphicsPipelineState(&gfx_desc) },
            )
            .ok()?;
            crate::host::name(&compute, || format!("{} flat cs", job.label));
            crate::host::name(&graphics, || format!("{} flat gfx", job.label));
            Some(FlatPipeline {
                root,
                compute,
                graphics,
                stages: bound,
                marks,
                mesh_marks,
                outputs,
                inputs,
                table,
            })
        })();
        match built {
            Some(pair) => {
                let _ = slot.ready.set(pair);
                slot.state.store(2, Release);
            }
            None => {
                slot.state.store(3, Release);
            }
        }
        if !FLAT_WORKERS.lock().unwrap_or_else(|e| e.into_inner()).contains(&id) {
            return;
        }
        FLAT_MAKING.fetch_sub(1, Relaxed);
    }
}

/// A mesh pipeline drawn without mesh shaders (issue #3): its mesh program
/// runs as compute ([`victory_shader::emit::MeshFallback`]) under the
/// pipeline's root signature, then [`HostPipeline::pso`] (the fallback
/// vertex shader with the title's pixel shader and graphics state) draws
/// what it wrote.
pub(crate) struct MeshFallback {
    pub(crate) compute: ID3D12PipelineState,
    pub(crate) ms_vs: Option<Arc<MsVsSlot>>,
    pub(crate) flat: Option<Arc<FlatSlot>>,
    pub(crate) layout: victory_shader::emit::MeshLayout,
    /// Root parameters of `u0`, `u1` and `u2` in `MESH_OUT_SPACE`.
    pub(crate) outputs: [u32; 3],
    /// Root parameters of `t0`, `t1` and `t2` in `MESH_OUT_SPACE` (the same
    /// buffers, for the vertex shader).
    pub(crate) inputs: [u32; 3],
    /// Drawn unindexed, three vertices per primitive (the program has
    /// per-primitive outputs); else indexed by `u1`.
    pub(crate) expanded: bool,
    /// What its indirect mesh dispatches execute (none: they are dropped).
    pub(crate) signatures: Option<crate::mesh_indirect::Signatures>,
}

impl MeshFallback {
    /// Returns `(index_compute_pso, direct_vs_pso)` if ready; queues background
    /// PSO compilation on first query so `ms_vs=1` never stalls the render thread.
    pub(crate) fn ms_vs_psos(&self) -> Option<(&ID3D12PipelineState, &ID3D12PipelineState)> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed};
        let slot = self.ms_vs.as_ref()?;
        match slot.state.load(Acquire) {
            2 => slot.ready.get().map(|p| (&p.0, &p.1)),
            0 => {
                if slot.state.compare_exchange(0, 1, AcqRel, Relaxed).is_ok() {
                    enqueue_ms_vs_slot(slot.clone());
                }
                None
            }
            _ => None,
        }
    }

    /// Returns the flattened `(flat_root, flat_cs, flat_gfx)` pipeline if ready;
    /// queues background compilation on first query so `ei_flat=1` never stalls.
    pub(crate) fn flat_pipeline(&self) -> Option<&FlatPipeline> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed};
        let slot = self.flat.as_ref()?;
        match slot.state.load(Acquire) {
            2 => slot.ready.get(),
            0 => {
                if slot.state.compare_exchange(0, 1, AcqRel, Relaxed).is_ok() {
                    enqueue_flat_slot(slot.clone());
                }
                None
            }
            _ => None,
        }
    }

    /// Non-blocking check whether the flattened pipeline is already compiled.
    pub(crate) fn flat_ready(&self) -> bool {
        self.flat
            .as_ref()
            .is_some_and(|s| s.state.load(std::sync::atomic::Ordering::Acquire) == 2)
    }
}

/// (rx580-main-fps, `ei_flat_sort`) Bitflags describing why a graphics pipeline
/// cannot be freely reordered relative to neighboring draws inside a batch.
pub(crate) const SORT_BLOCK_BLEND: u8 = 1 << 0;
pub(crate) const SORT_BLOCK_DEPTH: u8 = 1 << 1;
pub(crate) const SORT_BLOCK_STENCIL: u8 = 1 << 2;
pub(crate) const SORT_BLOCK_UAV: u8 = 1 << 3;
/// `DepthWriteMask == ALL` with `LESS_EQUAL` or `GREATER_EQUAL`: blocked in
/// strict mode (`ei_flat_sort=1`), allowed in relaxed mode (`ei_flat_sort=2`).
pub(crate) const SORT_BLOCK_DEPTH_LE: u8 = 1 << 4;
/// `DepthWriteMask == ZERO` with `EQUAL` (Z-prepass-tested opaque pass):
/// blocked in strict mode (`ei_flat_sort=1`), allowed in relaxed mode (`ei_flat_sort=2`).
pub(crate) const SORT_BLOCK_DEPTH_EQ_RO: u8 = 1 << 5;

/// Reason bitmask for `HostPipeline::uav_reason` (`ei_flat_sort` diagnostics).
pub(crate) const UAV_REASON_ROOT: u8 = 1 << 0;
pub(crate) const UAV_REASON_HEAP: u8 = 1 << 1;
pub(crate) const UAV_REASON_MEM: u8 = 1 << 2;
pub(crate) const UAV_REASON_USED: u8 = 1 << 3;
pub(crate) const UAV_REASON_ROV: u8 = 1 << 4;
/// Pure read/write tracking instrumentation (`view_marks`, e.g. `mark_view_read`
/// atomic-OR into our internal bitmap). NOT a reordering blocker on its own.
pub(crate) const UAV_REASON_VIEW_MARKS: u8 = 1 << 5;
/// Subset of `UAV_REASON_*` representing real title UAV / ROV / memory writes.
pub(crate) const UAV_BLOCK_MASK: u8 =
    UAV_REASON_ROOT | UAV_REASON_HEAP | UAV_REASON_MEM | UAV_REASON_USED | UAV_REASON_ROV;

/// Classifies a graphics pipeline's order-independence blockers for `ei_flat_sort`.
/// Returns `0` iff the pipeline is strictly order-independent (opaque, depth-enabled
/// with strict `LESS`/`GREATER` + depth-write, safe stencil, no UAV/ROV side effects).
pub(crate) fn classify_sort_block(g: &GraphicsState, has_uav_or_rov: bool) -> u8 {
    let mut flags = 0u8;
    // 1. Blending / logic ops on any active color render target.
    if g.targets.NumRenderTargets > 0 {
        let n = if g.blend.IndependentBlendEnable.as_bool() {
            (g.targets.NumRenderTargets as usize).min(8)
        } else {
            1
        };
        if g.blend.RenderTarget[..n]
            .iter()
            .any(|rt| rt.BlendEnable.as_bool() || rt.LogicOpEnable.as_bool())
        {
            flags |= SORT_BLOCK_BLEND;
        }
    }
    // 2. Depth test & depth write mode.
    if !g.depth.DepthEnable.as_bool() {
        flags |= SORT_BLOCK_DEPTH;
    } else {
        let writes_depth = g.depth.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ALL;
        match (writes_depth, g.depth.DepthFunc) {
            (true, D3D12_COMPARISON_FUNC_LESS | D3D12_COMPARISON_FUNC_GREATER) => {}
            (true, D3D12_COMPARISON_FUNC_LESS_EQUAL | D3D12_COMPARISON_FUNC_GREATER_EQUAL) => {
                flags |= SORT_BLOCK_DEPTH_LE;
            }
            (false, D3D12_COMPARISON_FUNC_EQUAL) => {
                flags |= SORT_BLOCK_DEPTH_EQ_RO;
            }
            _ => {
                flags |= SORT_BLOCK_DEPTH;
            }
        }
    }
    // 3. Stencil test / read-modify-write stencil ops.
    if g.depth.StencilEnable.as_bool() {
        let safe_face = |op: &D3D12_DEPTH_STENCILOP_DESC| {
            op.StencilFunc == D3D12_COMPARISON_FUNC_ALWAYS
                && op.StencilFailOp == D3D12_STENCIL_OP_KEEP
                && op.StencilDepthFailOp == D3D12_STENCIL_OP_KEEP
                && matches!(
                    op.StencilPassOp,
                    D3D12_STENCIL_OP_KEEP | D3D12_STENCIL_OP_ZERO | D3D12_STENCIL_OP_REPLACE
                )
        };
        if !safe_face(&g.depth.FrontFace) || !safe_face(&g.depth.BackFace) {
            flags |= SORT_BLOCK_STENCIL;
        }
    }
    // 4. Shader UAV / ROV / title-memory writes.
    if has_uav_or_rov {
        flags |= SORT_BLOCK_UAV;
    }
    flags
}

pub(crate) struct HostPipeline {
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    /// A mesh pipeline drawn by its mesh program run as compute.
    pub(crate) fallback: Option<MeshFallback>,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) root: ID3D12RootSignature,
    /// Vertex, then pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    /// A graphics pipeline of the console's rectangle lists whose geometry
    /// shader completes each rectangle (`victory_shader::emit::rectangle_gs`):
    /// it draws them as triangles, one per rectangle.
    pub(crate) rectangles: bool,
    /// The vertex buffer slots it reads (bit per slot).
    pub(crate) slots: u32,
    pub(crate) inputs: Vec<Input>,
    /// Its shaders, for reports of slow submissions.
    pub(crate) name: String,
    /// Our root parameters of the view-mark table and the buffer views'
    /// written-pages bitmap, if a stage marks its writes through views
    /// (`victory_shader::emit`, "Write marks").
    pub(crate) marks: Option<(u32, u32)>,
    /// (rx580) The same pair in the moved spaces, for a mesh program run as
    /// compute that marks its writes (`MESH_COMPUTE_SPACES`).
    pub(crate) mesh_marks: Option<(u32, u32)>,
    /// (rx580-main-fps, `ei_flat_sort`) Order-independence blocker flags (`SORT_BLOCK_*`).
    pub(crate) sort_block: u8,
    /// (rx580-main-fps, `ei_flat_sort`) UAV/ROV/instrumentation reason mask (`UAV_REASON_*`).
    pub(crate) uav_reason: u8,
    /// (rx580-main-fps, `ei_flat_sort`) `(NumRenderTargets, DSVFormat)` signature.
    pub(crate) rt_sig: (u32, i32),
}

/// Logs a pipeline that gets no host pipeline, once per reason.
fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static SEEN: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "no host pipeline: {reason} (logged once)");
    }
    None
}

impl HostPipeline {
    /// A host pipeline for vertex and pixel shaders with the graphics
    /// state `g`, or for one compute shader.
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>) -> Option<HostPipeline> {
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none()
            && shaders
                .iter()
                .any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh"))
        {
            return refuse(
                "only vertex, mesh, pixel and compute stages are translated",
                shaders,
            );
        }
        let mesh = find("mesh");
        // Without mesh shaders (or with `VICTORY_MESH_FALLBACK=1`), or when
        // it outputs more than D3D12 allows a mesh shader, the mesh program
        // runs as compute, so its bindings are visible to all.
        let fallback = match mesh {
            Some(ms) if host()?.mesh_fallback() || ms.mesh_over_limit() => {
                let Some(f) = ms.mesh_fallback() else {
                    return refuse("the mesh shader does not translate as compute", shaders);
                };
                let vertex = &f.vertex;
                let t = &ms.translated()?.host;
                let c = &f.compute;
                if c.user_data != t.user_data
                    || c.root_cbvs != t.root_cbvs
                    || c.root_srvs != t.root_srvs
                    || c.static_samplers != t.static_samplers
                {
                    return refuse(
                        "the mesh program binds otherwise when run as compute",
                        shaders,
                    );
                }
                Some((f, vertex))
            }
            _ => None,
        };
        let stages = if let Some(cs) = compute {
            vec![(cs, D3D12_SHADER_VISIBILITY_ALL)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) if fallback.is_some() => (ms, D3D12_SHADER_VISIBILITY_ALL),
                (Some(ms), _) => (ms, D3D12_SHADER_VISIBILITY_MESH),
                (None, Some(vs)) => (vs, D3D12_SHADER_VISIBILITY_VERTEX),
                (None, None) => return refuse("no vertex or mesh shader", shaders),
            };
            let mut stages = vec![first];
            stages.extend(find("pixel").map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL)));
            stages
        };
        if mesh.is_some() && fallback.is_none() && !host()?.mesh_shaders() {
            return refuse("the host GPU has no mesh shaders (or no shader model 6.6)", shaders);
        }
        for (s, _) in &stages {
            s.translated()?;
        }
        let host = host()?;
        // `SFI0`: 64-bit atomics on typed resources and on heap resources.
        let atomics64 = stages.iter().any(|(s, _)| {
            let Some(t) = s.translated() else {
                return false;
            };
            victory_shader::Container::parse(&t.host.dxil)
                .ok()
                .and_then(|c| {
                    c.part(victory_shader::FourCC::SFI0)?
                        .data
                        .get(..4)?
                        .try_into()
                        .ok()
                })
                .is_some_and(|b: [u8; 4]| u32::from_le_bytes(b) & 0x1040_0000 != 0)
        });
        if atomics64 && !host.heap_atomics64() {
            return refuse(
                "the host GPU has no 64-bit atomics on typed heap resources",
                shaders,
            );
        }

        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
        // SAFETY: the feature query writes the structure of the given size.
        // Older runtimes may not recognize OPTIONS19; that means no support.
        let aniso_point_mip_supported = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS19,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        }
        .is_ok()
            && options.AnisoFilterWithPointMipSupported.as_bool();

        // The root signature the translated shaders' bindings define.
        let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
        let mut samplers = Vec::new();
        let mut bound = Vec::new();
        for (index, &(shader, visibility)) in stages.iter().enumerate() {
            let t = &shader.translated()?.host;
            // The mesh stage run as compute binds in its own spaces (the
            // compute form's), which keeps its ALL-visible parameters clear
            // of the pixel shader's.
            let shift = if fallback.is_some() && index == 0 {
                MESH_COMPUTE_SPACES
            } else {
                0
            };
            let mut stage = Stage {
                shader: shader.clone(),
                user_data: None,
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                memory: None,
                memory_dirty: None,
                view_addresses: None,
            };
            let dwords = t.user_data_dwords();
            if dwords > 0 {
                stage.user_data = Some((params.len() as u32, dwords));
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: 0,
                            RegisterSpace: USER_DATA_SPACE + shift,
                            Num32BitValues: dwords,
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
            for (slots, kind, out) in [
                (
                    &t.root_cbvs,
                    D3D12_ROOT_PARAMETER_TYPE_CBV,
                    &mut stage.root_cbvs,
                ),
                (
                    &t.root_srvs,
                    D3D12_ROOT_PARAMETER_TYPE_SRV,
                    &mut stage.root_srvs,
                ),
                (
                    &t.root_uavs,
                    D3D12_ROOT_PARAMETER_TYPE_UAV,
                    &mut stage.root_uavs,
                ),
            ] {
                for &slot in slots {
                    out.push((slot, params.len() as u32));
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: kind,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                ShaderRegister: u32::from(slot),
                                RegisterSpace: ROOT_CBV_SPACE + shift,
                                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                }
            }
            for (used, kind, register, out) in [
                (t.memory, D3D12_ROOT_PARAMETER_TYPE_SRV, 0, &mut stage.memory),
                (t.memory_writes, D3D12_ROOT_PARAMETER_TYPE_UAV, 0, &mut stage.memory_dirty),
                (t.view_addresses, D3D12_ROOT_PARAMETER_TYPE_SRV, 1, &mut stage.view_addresses),
            ] {
                if used {
                    *out = Some(params.len() as u32);
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: kind,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                ShaderRegister: register,
                                RegisterSpace: MEMORY_SPACE + shift,
                                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                }
            }
            for (n, s) in t.static_samplers.iter().enumerate() {
                samplers.push(D3D12_STATIC_SAMPLER_DESC {
                    Filter: D3D12_FILTER(s.filter_for_host(aniso_point_mip_supported) as i32),
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                    MipLODBias: s.mip_lod_bias,
                    MaxAnisotropy: s.max_anisotropy,
                    ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                    BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                    MinLOD: s.min_lod,
                    MaxLOD: s.max_lod,
                    ShaderRegister: n as u32,
                    RegisterSpace: SAMPLER_SPACE + shift,
                    ShaderVisibility: visibility,
                });
            }
            bound.push(stage);
        }
        // One pair for all stages: they share the heap and the bitmap; a
        // mesh stage run as compute (index 0 with a fallback) binds in the
        // moved spaces, so it takes a pair of its own there (rx580).
        let marks_in = |moved: bool| {
            stages.iter().enumerate().any(|(index, (s, _))| {
                (fallback.is_some() && index == 0) == moved
                    && s.translated().is_some_and(|t| t.host.view_marks)
            })
        };
        let pair = |params: &mut Vec<D3D12_ROOT_PARAMETER1>, space: u32| {
            let first = params.len() as u32;
            for (kind, register) in [
                (D3D12_ROOT_PARAMETER_TYPE_SRV, victory_shader::emit::VIEW_MARKS),
                (D3D12_ROOT_PARAMETER_TYPE_UAV, victory_shader::emit::VIEW_WRITES),
            ] {
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: kind,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                            ShaderRegister: register,
                            RegisterSpace: space,
                            Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                        },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                });
            }
            (first, first + 1)
        };
        let mesh_marks = marks_in(true).then(|| pair(&mut params, MEMORY_SPACE + MESH_COMPUTE_SPACES));
        let marks = marks_in(false)
            .then(|| {
                let first = params.len() as u32;
                for (kind, register) in [
                    (D3D12_ROOT_PARAMETER_TYPE_SRV, victory_shader::emit::VIEW_MARKS),
                    (D3D12_ROOT_PARAMETER_TYPE_UAV, victory_shader::emit::VIEW_WRITES),
                ] {
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: kind,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                ShaderRegister: register,
                                RegisterSpace: MEMORY_SPACE,
                                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                            },
                        },
                        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                    });
                }
                (first, first + 1)
            });
        // The fallback's buffers: u0-u2 for the compute pass, t0-t2 for the
        // vertex shader.
        let fallback_params = fallback.as_ref().map(|_| {
            let first = params.len() as u32;
            let (uav, srv) = (D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_ROOT_PARAMETER_TYPE_SRV);
            let (all, vertex) = (D3D12_SHADER_VISIBILITY_ALL, D3D12_SHADER_VISIBILITY_VERTEX);
            for (register, kind, visibility) in [
                (0, uav, all),
                (1, uav, all),
                (2, uav, all),
                (0, srv, vertex),
                (1, srv, vertex),
                (2, srv, vertex),
            ] {
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: kind,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                            ShaderRegister: register,
                            RegisterSpace: MESH_OUT_SPACE,
                            Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
            (
                [first, first + 1, first + 2],
                [first + 3, first + 4, first + 5],
            )
        });
        let (root, root_blob) = match root_signature(&host.device, &params, &samplers, compute.is_some()) {
            Ok(root) => root,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host root signature refused");
                return None;
            }
        };
        let code = |i: usize| {
            stages.get(i).and_then(|(s, _)| s.translated()).map_or(
                D3D12_SHADER_BYTECODE::default(),
                |t| D3D12_SHADER_BYTECODE {
                    pShaderBytecode: t.host.dxil.as_ptr().cast(),
                    BytecodeLength: t.host.dxil.len(),
                },
            )
        };
        if compute.is_some() {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: code(0),
                ..Default::default()
            };
            let name = super::library::name("compute", &root_blob, &[&code_bytes(&code(0))], "");
            let made = super::library::pipeline(
                &name,
                // SAFETY: the description points at live data.
                |library, name| unsafe { library.LoadComputePipeline(name, &desc) },
                // SAFETY: as above.
                || unsafe { host.device.CreateComputePipelineState(&desc) },
            );
            let pso = match made {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host pipeline refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::info!(?shaders, "host pipeline");
            crate::host::name(&pso, || format!("{shaders:?}"));
            return Some(HostPipeline {
                compute: true,
                mesh: false,
                fallback: None,
                pso,
                root,
                stages: bound,
                name: format!("{shaders:?}"),
                rectangles: false,
                slots: 0,
                inputs: Vec::new(),
                marks,
                mesh_marks,
                sort_block: SORT_BLOCK_UAV,
                uav_reason: UAV_REASON_ROOT,
                rt_sig: (0, 0),
            });
        }
        let Some(g) = g else {
            return refuse("graphics state not kept (plain description)", shaders);
        };
        let mut uav_reason = 0u8;
        for s in &bound {
            if !s.root_uavs.is_empty() {
                uav_reason |= UAV_REASON_ROOT;
            }
            let t = s.translated();
            if t.host.heap_writes {
                uav_reason |= UAV_REASON_HEAP;
            }
            if t.host.memory_writes {
                uav_reason |= UAV_REASON_MEM;
            }
            if t.used
                .iter()
                .any(|u| u.kind == victory_shader::ResourceType::Uav)
            {
                uav_reason |= UAV_REASON_USED;
            }
            if t.host.view_marks {
                uav_reason |= UAV_REASON_VIEW_MARKS;
            }
            // SFI0 bit 0x0400 = D3D_SHADER_REQUIRES_ROVS.
            let is_rov = victory_shader::Container::parse(&t.host.dxil)
                .ok()
                .and_then(|c| {
                    c.part(victory_shader::FourCC::SFI0)?
                        .data
                        .get(..4)?
                        .try_into()
                        .ok()
                })
                .is_some_and(|b: [u8; 4]| u32::from_le_bytes(b) & 0x0000_0400 != 0);
            if is_rov {
                uav_reason |= UAV_REASON_ROV;
            }
        }
        // Only real title UAV/ROV/memory writes block reordering; `view_marks`
        // alone is our own commutative atomic-OR read-tracking instrumentation
        // (`mark_view_read`), emitted on read-only bindless MS/PS shaders.
        let has_uav_or_rov = (uav_reason & UAV_BLOCK_MASK) != 0;
        let sort_block = classify_sort_block(g, has_uav_or_rov);
        let rt_sig = (g.targets.NumRenderTargets, g.depth_format.0);
        let state = g.describe();
        if let (Some((f, vertex)), Some((outputs, inputs))) = (fallback, fallback_params) {
            let bytes = |dxil: &[u8]| D3D12_SHADER_BYTECODE {
                pShaderBytecode: dxil.as_ptr().cast(),
                BytecodeLength: dxil.len(),
            };
            let cs = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: bytes(&f.compute.dxil),
                ..Default::default()
            };
            let name = super::library::name("mesh-fallback-cs", &root_blob, &[&f.compute.dxil], "");
            let made = super::library::pipeline(
                &name,
                // SAFETY: the description points at live data.
                |library, name| unsafe { library.LoadComputePipeline(name, &cs) },
                // SAFETY: as above.
                || unsafe { host.device.CreateComputePipelineState(&cs) },
            );
            let compute_pso = match made {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host mesh fallback compute pipeline refused");
                    host.log_messages();
                    return None;
                }
            };
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                VS: bytes(&vertex.dxil),
                PS: code(1),
                BlendState: g.blend,
                SampleMask: g.sample_mask,
                RasterizerState: g.rasterizer,
                DepthStencilState: g.depth,
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: g.targets.NumRenderTargets,
                RTVFormats: g.targets.RTFormats,
                DSVFormat: g.depth_format,
                SampleDesc: g.samples,
                ..Default::default()
            };
            let name = super::library::name(
                "mesh-fallback",
                &root_blob,
                &[&vertex.dxil, &code_bytes(&code(1))],
                &state,
            );
            let made = super::library::pipeline(
                &name,
                // SAFETY: the description points at live data.
                |library, name| unsafe { library.LoadGraphicsPipeline(name, &desc) },
                // SAFETY: as above.
                || unsafe { host.device.CreateGraphicsPipelineState(&desc) },
            );
            let pso = match made {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host mesh fallback pipeline refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::info!(
                ?shaders,
                layout = ?f.layout,
                expanded = f.expanded,
                "host mesh pipeline, run as compute"
            );
            crate::host::name(&pso, || format!("{shaders:?} fallback"));
            crate::host::name(&compute_pso, || format!("{shaders:?} fallback compute"));
            let signatures = crate::mesh_indirect::signatures(
                &host.device,
                &root,
                outputs,
                inputs[0],
                f.expanded,
                bound.first().and_then(|s| s.user_data),
                bound.get(1).and_then(|s| s.user_data),
            );
            if let Err(e) = &signatures {
                tracing::warn!(error = %e, ?shaders, "no mesh fallback command signatures");
            }
            let signatures = signatures.ok();
            let ms_vs = match (&f.direct_vs, &f.index_compute) {
                (Some(dvs), Some(ics)) if !f.expanded => Some(Arc::new(MsVsSlot {
                    state: std::sync::atomic::AtomicU8::new(0),
                    ready: std::sync::OnceLock::new(),
                    job: std::sync::Mutex::new(Some(MsVsJob {
                        root: root.clone(),
                        root_blob: root_blob.clone(),
                        idx_cs_dxil: ics.dxil.clone(),
                        direct_vs_dxil: dvs.dxil.clone(),
                        ps_dxil: code_bytes(&code(1)).to_vec(),
                        state_desc: state.clone(),
                        blend: g.blend,
                        sample_mask: g.sample_mask,
                        rasterizer: g.rasterizer,
                        depth: g.depth,
                        num_rts: g.targets.NumRenderTargets,
                        rt_formats: g.targets.RTFormats,
                        depth_format: g.depth_format,
                        samples: g.samples,
                        label: format!("{shaders:?}"),
                    })),
                })),
                _ => None,
            };
            let flat = match (&f.flat_compute, &f.flat_vertex) {
                (Some(_), Some(_)) if !f.expanded => Some(Arc::new(FlatSlot {
                    state: std::sync::atomic::AtomicU8::new(0),
                    ready: std::sync::OnceLock::new(),
                    job: std::sync::Mutex::new(Some(FlatJob {
                        mesh_shader: stages[0].0.clone(),
                        ps_shader: stages.get(1).map(|&(s, _)| s.clone()),
                        state_desc: state.clone(),
                        blend: g.blend,
                        sample_mask: g.sample_mask,
                        rasterizer: g.rasterizer,
                        depth: g.depth,
                        num_rts: g.targets.NumRenderTargets,
                        rt_formats: g.targets.RTFormats,
                        depth_format: g.depth_format,
                        samples: g.samples,
                        aniso_point_mip_supported,
                        label: format!("{shaders:?}"),
                    })),
                })),
                _ => None,
            };
            return Some(HostPipeline {
                compute: false,
                mesh: true,
                fallback: Some(MeshFallback {
                    compute: compute_pso,
                    ms_vs,
                    flat,
                    layout: f.layout,
                    outputs,
                    inputs,
                    expanded: f.expanded,
                    signatures,
                }),
                pso,
                root,
                stages: bound,
                name: format!("{shaders:?} fallback"),
                rectangles: false,
                slots: 0,
                inputs: Vec::new(),
                marks,
                mesh_marks,
                sort_block,
                uav_reason,
                rt_sig,
            });
        }
        if mesh.is_some() {
            let name = super::library::name(
                "mesh",
                &root_blob,
                &[&code_bytes(&code(0)), &code_bytes(&code(1))],
                &state,
            );
            let pso = match mesh_pipeline(&host.device, &root, code(0), code(1), g, &name) {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host mesh pipeline refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::info!(?shaders, "host mesh pipeline");
            crate::host::name(&pso, || format!("{shaders:?}"));
            return Some(HostPipeline {
                compute: false,
                mesh: true,
                fallback: None,
                pso,
                root,
                stages: bound,
                name: format!("{shaders:?}"),
                rectangles: false,
                slots: 0,
                inputs: Vec::new(),
                marks,
                mesh_marks,
                sort_block,
                uav_reason,
                rt_sig,
            });
        }

        // Rectangle lists: a geometry shader made for the vertex shader adds
        // each rectangle's fourth corner (else rectangles are expanded on
        // the CPU from vertex inputs, see `draw`).
        let gs = match (g.topology.0, stages.first().and_then(|(s, _)| s.translated())) {
            (RECTANGLES, Some(vs)) => match victory_shader::emit::rectangle_gs(&vs.host.dxil) {
                Ok(gs) => gs,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "no rectangle geometry shader");
                    Vec::new()
                }
            },
            _ => Vec::new(),
        };
        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(0),
            PS: code(1),
            GS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: if gs.is_empty() { std::ptr::null() } else { gs.as_ptr().cast() },
                BytecodeLength: gs.len(),
            },
            BlendState: g.blend,
            SampleMask: g.sample_mask,
            RasterizerState: g.rasterizer,
            DepthStencilState: g.depth,
            InputLayout: D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: g.inputs.as_ptr(),
                NumElements: g.inputs.len() as u32,
            },
            IBStripCutValue: g.strip_cut,
            PrimitiveTopologyType: host_topology(g),
            NumRenderTargets: g.targets.NumRenderTargets,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        let name = super::library::name(
            "graphics",
            &root_blob,
            &[&code_bytes(&code(0)), &code_bytes(&code(1)), &gs],
            &state,
        );
        let started = std::time::Instant::now();
        let made = super::library::pipeline(
            &name,
            // SAFETY: the description points at live data.
            |library, name| unsafe { library.LoadGraphicsPipeline(name, &desc) },
            // SAFETY: as above.
            || unsafe { host.device.CreateGraphicsPipelineState(&desc) },
        );
        let pso = match made {
            Ok(pso) => pso,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host pipeline refused");
                host.log_messages();
                return None;
            }
        };
        tracing::info!(?shaders, ms = started.elapsed().as_millis(), rectangles = !gs.is_empty(), "host pipeline");
        crate::host::name(&pso, || format!("{shaders:?}"));
        tracing::debug!(
            ?shaders,
            depth = ?g.depth,
            dsv = g.depth_format.0,
            targets = ?&g.targets.RTFormats[..g.targets.NumRenderTargets.min(8) as usize],
            blend = ?g.blend.RenderTarget[0],
            cull = g.rasterizer.CullMode.0,
            "host graphics state"
        );
        Some(HostPipeline {
            compute: false,
            mesh: false,
            fallback: None,
            pso,
            root,
            stages: bound,
            name: format!("{shaders:?}"),
            rectangles: !gs.is_empty(),
            slots: g.slots(),
            inputs: g.elements(),
            marks,
            mesh_marks,
            sort_block,
            uav_reason,
            rt_sig,
        })
    }
}

/// The host's topology type: the console's rectangle and quad types draw
/// as triangles on the host (see `draw`).
fn host_topology(g: &GraphicsState) -> D3D12_PRIMITIVE_TOPOLOGY_TYPE {
    match g.topology.0 {
        RECTANGLES | QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        _ => g.topology,
    }
}

/// A mesh pipeline from the title's graphics state: the pipeline-state
/// stream form (no input layout).
fn mesh_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &GraphicsState,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    /// A stream subobject: its type, then its description, pointer-aligned.
    #[repr(C, align(8))]
    struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);
    #[repr(C)]
    struct Stream {
        root: Sub<*mut std::ffi::c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }
    let mut stream = Stream {
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, g.blend),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, g.sample_mask),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth),
        targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
        dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
        // The type the host derives from the mesh shader anyway, given: a
        // pipeline library compares descriptions with it, and loads none
        // made from a stream without it.
        topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, host_topology(g)),
    };
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<Stream>(),
        pPipelineStateSubobjectStream: (&raw mut stream).cast(),
    };
    let device = device.cast::<ID3D12Device2>()?;
    super::library::pipeline(
        name,
        // SAFETY: the stream holds whole subobjects pointing at live data.
        |library, name| unsafe { library.LoadPipeline(name, &desc) },
        // SAFETY: as above.
        || unsafe { device.CreatePipelineState(&desc) },
    )
}

/// The bytes of shader code (none for an absent stage).
fn code_bytes(code: &D3D12_SHADER_BYTECODE) -> Vec<u8> {
    if code.pShaderBytecode.is_null() {
        return Vec::new();
    }
    // SAFETY: a translation's own bytes, alive while its shader is.
    unsafe { std::slice::from_raw_parts(code.pShaderBytecode.cast::<u8>(), code.BytecodeLength) }.to_vec()
}

fn root_signature(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
) -> windows::core::Result<(ID3D12RootSignature, Vec<u8>)> {
    let input = if compute {
        D3D12_ROOT_SIGNATURE_FLAG_NONE
    } else {
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
    };
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: input
                    | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read in
    // full before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(
                    error.GetBufferPointer().cast::<u8>(),
                    error.GetBufferSize(),
                );
                tracing::warn!("root signature: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        Ok((device.CreateRootSignature(0, bytes)?, bytes.to_vec()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn element(format: DXGI_FORMAT, offset: u32) -> D3D12_INPUT_ELEMENT_DESC {
        D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(c"TEXCOORD".as_ptr().cast()),
            SemanticIndex: 0,
            Format: format,
            InputSlot: 0,
            AlignedByteOffset: offset,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        }
    }

    fn offsets(inputs: &[D3D12_INPUT_ELEMENT_DESC]) -> Vec<u32> {
        let state = GraphicsState {
            inputs: inputs.to_vec(),
            ..GraphicsState::default()
        };
        state.elements().iter().map(|e| e.offset).collect()
    }

    /// An appended element after one of 1 or 2 bytes started right after
    /// it; D3D12 aligns it to min(4, its size), so the rectangle expansion
    /// read its vertices from the wrong bytes.
    #[test]
    fn appended_elements_are_aligned() {
        const APPEND: u32 = D3D12_APPEND_ALIGNED_ELEMENT;
        // RG8 (2 bytes) then RG32 float: 4, not 2.
        let a = [
            element(DXGI_FORMAT_R8G8_UNORM, 0),
            element(DXGI_FORMAT_R32G32_FLOAT, APPEND),
        ];
        assert_eq!(offsets(&a), [0, 4]);
        // R8 then R16 float: 2, not 1; then R8 packs right after it.
        let b = [
            element(DXGI_FORMAT_R8_UNORM, 0),
            element(DXGI_FORMAT_R16_FLOAT, APPEND),
            element(DXGI_FORMAT_R8_UNORM, APPEND),
        ];
        assert_eq!(offsets(&b), [0, 2, 4]);
        // Already aligned layouts are unchanged.
        let c = [
            element(DXGI_FORMAT_R8G8B8A8_UNORM, 0),
            element(DXGI_FORMAT_R32G32_FLOAT, APPEND),
            element(DXGI_FORMAT_R32G32B32_FLOAT, APPEND),
        ];
        assert_eq!(offsets(&c), [0, 4, 12]);
    }

    /// An explicit offset near 4 GiB overflowed the next appended offset
    /// (a panic in debug builds).
    #[test]
    fn a_huge_explicit_offset_does_not_overflow() {
        let inputs = [
            element(DXGI_FORMAT_R32G32B32A32_FLOAT, u32::MAX - 8),
            element(DXGI_FORMAT_R32_FLOAT, D3D12_APPEND_ALIGNED_ELEMENT),
        ];
        let _ = offsets(&inputs);
    }

    #[test]
    fn ei_flat_sort_classify_block_flags() {
        let opaque_revz = || {
            let mut g = GraphicsState::default();
            g.targets.NumRenderTargets = 3;
            g.depth.DepthEnable = true.into();
            g.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
            g.depth.DepthFunc = D3D12_COMPARISON_FUNC_GREATER;
            g
        };

        // Strict opaque reversed-Z and standard-Z are fully reorderable.
        let mut g = opaque_revz();
        assert_eq!(classify_sort_block(&g, false), 0);
        g.depth.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
        assert_eq!(classify_sort_block(&g, false), 0);

        // LESS_EQUAL / GREATER_EQUAL with depth write -> mode-2-only flag.
        g.depth.DepthFunc = D3D12_COMPARISON_FUNC_GREATER_EQUAL;
        assert_eq!(classify_sort_block(&g, false), SORT_BLOCK_DEPTH_LE);
        g.depth.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
        assert_eq!(classify_sort_block(&g, false), SORT_BLOCK_DEPTH_LE);

        // Read-only EQUAL (Z-prepass shading) -> mode-2-only flag.
        g.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        g.depth.DepthFunc = D3D12_COMPARISON_FUNC_EQUAL;
        assert_eq!(classify_sort_block(&g, false), SORT_BLOCK_DEPTH_EQ_RO);

        // Read-only GREATER or DepthEnable=false -> always blocked.
        g.depth.DepthFunc = D3D12_COMPARISON_FUNC_GREATER;
        assert_eq!(classify_sort_block(&g, false), SORT_BLOCK_DEPTH);
        g.depth.DepthEnable = false.into();
        assert_eq!(classify_sort_block(&g, false), SORT_BLOCK_DEPTH);

        // Blending on RT0 or independent RT2 -> blocked.
        let mut b = opaque_revz();
        b.blend.RenderTarget[0].BlendEnable = true.into();
        assert_eq!(classify_sort_block(&b, false), SORT_BLOCK_BLEND);
        b.blend.RenderTarget[0].BlendEnable = false.into();
        b.blend.IndependentBlendEnable = true.into();
        b.blend.RenderTarget[2].BlendEnable = true.into();
        assert_eq!(classify_sort_block(&b, false), SORT_BLOCK_BLEND);

        // Depth-only pass ignores RT blend flags.
        b.targets.NumRenderTargets = 0;
        assert_eq!(classify_sort_block(&b, false), 0);

        // Stencil: ALWAYS + KEEP/KEEP/REPLACE is safe; EQUAL or INCR blocks.
        let mut s = opaque_revz();
        s.depth.StencilEnable = true.into();
        let safe_op = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_REPLACE,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        s.depth.FrontFace = safe_op;
        s.depth.BackFace = safe_op;
        assert_eq!(classify_sort_block(&s, false), 0);
        s.depth.FrontFace.StencilFunc = D3D12_COMPARISON_FUNC_EQUAL;
        assert_eq!(classify_sort_block(&s, false), SORT_BLOCK_STENCIL);
        s.depth.FrontFace.StencilFunc = D3D12_COMPARISON_FUNC_ALWAYS;
        s.depth.BackFace.StencilPassOp = D3D12_STENCIL_OP_INCR;
        assert_eq!(classify_sort_block(&s, false), SORT_BLOCK_STENCIL);

        // UAV / ROV flag always blocks.
        assert_eq!(classify_sort_block(&opaque_revz(), true), SORT_BLOCK_UAV);
    }
}
