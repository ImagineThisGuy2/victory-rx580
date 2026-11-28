//! Host work that a host library records into a title's command list in
//! place of a console one (the host's FidelityFX upscaler, say): the host
//! device, a title texture's host copy in the state the library is told,
//! and the host list itself.

use windows::Win32::Graphics::Direct3D12::{
    ID3D12Device, ID3D12GraphicsCommandList, ID3D12Resource,
};

use crate::object::Object;

/// The host D3D12 device, created on first use; `None` without a host GPU.
pub fn host_device() -> Option<ID3D12Device> {
    crate::host::host().map(|h| h.device.clone())
}

/// A title texture's host copy, moved to the host resource `state` in the
/// title list `list`, and the state it is in: `state` without the bits the
/// host copy cannot take (see `host::legal_state`). What the list records
/// next finds it there and must leave it there. The list holds the texture
/// until it is reset. `None` for a buffer, or without a host list.
pub fn host_texture(
    list: *const Object,
    resource: *const Object,
    state: u32,
) -> Option<(ID3D12Resource, u32)> {
    let list = crate::list::thin::sync_back(list);
    let host = crate::list::host_list(list)?;
    let texture = crate::resource::host_resource(resource)?.clone();
    crate::list::ensure_state(host, resource, state);
    let state = crate::host::legal_state(&texture, state);
    Some((texture, state))
}

/// Unordered access, as a host resource state.
const UNORDERED: u32 = 0x8;

/// A texture the library writes in place of a title texture whose host copy
/// cannot take unordered access (made without it: the title never asked,
/// its console library writes through its own path). Without castable
/// formats (GCN cards: RX 580) nothing else can write it. The library writes
/// the stand-in; [`StandIn::copy_back`] then copies it into the host copy.
pub struct StandIn {
    /// What the library is given, in the unordered access state.
    pub texture: ID3D12Resource,
    target: ID3D12Resource,
    target_state: u32,
}

/// Stand-ins by the address of the host copy they write, kept for later
/// frames (same size and format, or made again).
static STAND_INS: std::sync::Mutex<Vec<(usize, ID3D12Resource)>> = std::sync::Mutex::new(Vec::new());

/// [`host_texture`] for a texture the library will use in `state`; if the
/// host copy cannot take unordered access the library is to write, a
/// [`StandIn`] that can (`None` for other states the copy cannot take).
pub fn host_texture_or_stand_in(
    list: *const Object,
    resource: *const Object,
    state: u32,
) -> Option<(ID3D12Resource, Option<StandIn>)> {
    let (texture, got) = host_texture(list, resource, state)?;
    if got == state {
        return Some((texture, None));
    }
    if state != UNORDERED {
        return None;
    }
    let stand = stand_in_for(&texture)?;
    Some((
        stand.clone(),
        Some(StandIn {
            texture: stand,
            target: texture,
            target_state: got,
        }),
    ))
}

fn stand_in_for(target: &ID3D12Resource) -> Option<ID3D12Resource> {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    use windows::core::Interface;
    // SAFETY: a plain query.
    let mut desc = unsafe { target.GetDesc() };
    if desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0 {
        return None;
    }
    desc.Flags.0 |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
    // The host has no sRGB unordered access: the UNORM format of its family
    // (copies between the two are allowed).
    if let Some(&(_, unorm)) = crate::resource::SRGB.iter().find(|&&(srgb, _)| srgb == desc.Format.0 as u32) {
        desc.Format = DXGI_FORMAT(unorm as i32);
    }
    desc.Alignment = 0;
    let key = target.as_raw() as usize;
    let mut stand_ins = STAND_INS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, s)) = stand_ins.iter().find(|(k, _)| *k == key) {
        // SAFETY: as above.
        let d = unsafe { s.GetDesc() };
        if d.Width == desc.Width && d.Height == desc.Height && d.Format == desc.Format && d.MipLevels == desc.MipLevels {
            return Some(s.clone());
        }
    }
    stand_ins.retain(|(k, _)| *k != key);
    let host = crate::host::host()?;
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a host description and our out pointer.
    let result = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            None,
            &mut made,
        )
    };
    if let Err(e) = result {
        tracing::warn!(error = %e, width = desc.Width, height = desc.Height, format = desc.Format.0, "no writable stand-in for a library's output");
        return None;
    }
    let made = made?;
    tracing::info!(
        width = desc.Width,
        height = desc.Height,
        format = desc.Format.0,
        "a library's output is written through a stand-in with unordered access, then copied"
    );
    crate::host::name(&made, || format!("stand-in {}x{} f{}", desc.Width, desc.Height, desc.Format.0));
    stand_ins.push((key, made.clone()));
    Some(made)
}

impl StandIn {
    /// After the library's work on `list`: copies the stand-in into the host
    /// copy, which ends in the state it had; the stand-in is ready to be
    /// written again.
    pub fn copy_back(&self, list: &ID3D12GraphicsCommandList) {
        use windows::Win32::Graphics::Direct3D12::*;
        use crate::host::transition;
        let unordered = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let target = D3D12_RESOURCE_STATES(self.target_state as i32);
        // SAFETY: live resources in the states named; recording on an open list.
        unsafe {
            list.ResourceBarrier(&[
                transition(&self.texture, unordered, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(&self.target, target, D3D12_RESOURCE_STATE_COPY_DEST),
            ]);
            list.CopyResource(&self.target, &self.texture);
            list.ResourceBarrier(&[
                transition(&self.texture, D3D12_RESOURCE_STATE_COPY_SOURCE, unordered),
                transition(&self.target, D3D12_RESOURCE_STATE_COPY_DEST, target),
            ]);
        }
    }
}

/// What frame generation needs of an upscaled frame besides its depth and
/// motion vectors: the upscale's constants (as its description has them)
/// and the motion and depth bits of its creation flags.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameInputs {
    pub render: [u32; 2],
    pub jitter: [f32; 2],
    pub motion_scale: [f32; 2],
    pub frame_time_ms: f32,
    pub reset: bool,
    /// Near, far, vertical field of view, metres per view-space unit.
    pub camera: [f32; 4],
    pub flags: u32,
    /// The FidelityFX descriptions of the depth and motion textures.
    pub depth_desc: [u32; 8],
    pub motion_desc: [u32; 8],
}

/// Turns on AMD frame generation for upscaled frames (diagnostics builds)
/// with `amd_fidelityfx_framegeneration_dx12.dll` from `dir`: the presenter's
/// swap chain becomes its proxy. The DLL's path, or why not.
#[cfg(feature = "diagnostics")]
pub fn use_frame_generation(dir: &std::path::Path) -> Result<String, String> {
    crate::framegen::load(dir)
}

/// At a host upscale recorded into the title list `list`: its depth and
/// motion textures (title resources) and constants feed frame generation
/// for the next present, once the list has run. Nothing when it is off.
#[cfg(feature = "diagnostics")]
pub fn frame_generation_inputs(
    list: *const Object,
    depth: *const Object,
    motion: *const Object,
    frame: FrameInputs,
) {
    if !crate::framegen::enabled() {
        return;
    }
    let list = crate::list::thin::sync_back(list);
    let (Some(host), Some(depth), Some(motion)) = (
        crate::list::host_list(list),
        crate::resource::host_copy(depth),
        crate::resource::host_copy(motion),
    ) else {
        return;
    };
    crate::framegen::record(host, crate::framegen::Inputs { depth, motion, frame });
}

/// Runs `f` with the host list behind the title list `list` (open for
/// recording); `None` without one. What `f` binds (descriptor heaps, root
/// signatures, pipeline) is replaced before the list's next draw or
/// dispatch.
pub fn record<R>(
    list: *const Object,
    f: impl FnOnce(&ID3D12GraphicsCommandList) -> R,
) -> Option<R> {
    let mut out = None;
    let list = crate::list::thin::sync_back(list);
    crate::list::with_state(list, |host, state| {
        state.flush_mesh_batch(host);
        out = Some(f(&host.list));
        state.host_state_lost();
    });
    out
}
