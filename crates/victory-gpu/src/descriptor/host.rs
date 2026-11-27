//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). Translated shaders index the heaps directly at the
//! title's descriptor positions, so each host heap keeps the title heap's
//! order: slot `i` is made from what the title wrote at slot `i`, when it
//! writes it (view creation and descriptor copies) and again when a draw
//! reads it through a table and finds the slot changed.

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{VIEW_TAG, View, entries_current, view_at, views_current};
use crate::host::host;

pub(crate) struct HostHeap {
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    /// Cached shader-visible handle of slot 0 (asked once at heap creation).
    gpu: u64,
    step: u32,
    /// Slots mirroring the title's; view heaps have `dynamic` more.
    count: u32,
    /// Dynamic slots past `count` (none in sampler heaps): [`DYNAMIC`]
    /// where the host takes them, else [`MIN_DYNAMIC`].
    dynamic: u32,
    sampler: bool,
    /// The record (view index and generation) each slot was last made from.
    /// Stored atomically for lock-free reads (`sync_pages`, `mirror`, `flush_shown`);
    /// mutations serialize per-slot via `slot_locks`.
    made: Vec<std::sync::atomic::AtomicU64>,
    /// Striped per-slot write locks (`SLOT_LOCKS` stripes) so recording threads
    /// mirroring different draw-table ring slots never contend on one heap-wide lock.
    slot_locks: Box<[Mutex<()>]>,
    /// Lock-free mirror of `made` for `fast_record=1` (`ka1/main 31a9fd2e`):
    /// written under `made.write()`, cleared before modifying/nulling/evicting
    /// and published `Release` only once the descriptor and `kept` resource are
    /// in place (never published for deferred/neutral textures).
    made_fast: Vec<std::sync::atomic::AtomicU64>,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    /// Sharded in [`KEPT_PIECE`]-slot chunks so recording threads don't contend
    /// on a single heap-wide mutex (`ka1/main 31a9fd2e`).
    kept: Vec<Mutex<Vec<Kept>>>,
    /// Where the search for free dynamic slots starts, and which are taken
    /// (by lists not yet reset).
    next: Mutex<(u32, Vec<bool>)>,
    /// Slot pairs kept for host copies' views (`crate::memory`), past the
    /// dynamic slots and below the null buffer views: the next never
    /// taken, those given back, and where they end.
    pairs: Mutex<(u32, Vec<u32>)>,
    pairs_end: u32,
    /// View heaps: the view-stride table translated shaders read
    /// (`victory_shader::emit::VIEW_STRIDES`), a dword per title slot: the
    /// byte stride of the buffer view there, 0 for none. Mapped at the
    /// address kept beside it.
    strides: Option<(ID3D12Resource, usize)>,
    /// View heaps: the view-mark table translated shaders read
    /// (`victory_shader::emit`, "Write marks"), two dwords per slot as the
    /// stride table has one: the mark bit and phase of the unordered buffer
    /// view there, `VIEW_MARK_NONE` for none. Mapped at the address kept
    /// beside it.
    marks: Option<(ID3D12Resource, usize)>,
    /// Per title slot, the console descriptor's dwords 0-3 as far as the
    /// host knows them (shaders reading a descriptor as data, `crate::memory`;
    /// [`write_address`]): the buffer, its mapping and host address, made on
    /// first use.
    addresses: std::sync::OnceLock<Option<(ID3D12Resource, usize, u64)>>,
    /// What the title slots view that title memory feeds (`crate::bindless`).
    pub(crate) viewed: std::sync::Arc<crate::bindless::Viewed>,
    /// Slots held on neutral 1x1 gray (`show_after`) until their texture's
    /// first upload submission completes: `(slot_index, title_handle, key)`.
    pending_show: Mutex<Vec<(u32, u64, u64)>>,
    /// Shadow of the title heap's 32-byte records for `sync_in_place` (AVX2 diff);
    /// lazily allocated when `sync_in_place` is enabled and freed if toggled off.
    seen: Mutex<Vec<u8>>,
    /// Non-zero wrapping frame stamp (`(frame % 65535) + 1`) when slot `i` was
    /// last read through a draw's descriptor table (`mirror(..., for_draw=true)`).
    /// Used by `skip_draw_tables` (`fxceless 9376fd60`) so `sync_heaps` leaves
    /// per-frame draw-table ring slots to their draws.
    tabled: Vec<std::sync::atomic::AtomicU16>,
    /// Tracks `skip_draw_tables` state on the previous `sync_pages_in_place`
    /// call so toggling `1 -> 0` invalidates `seen` cleanly.
    last_skip_tables: std::sync::atomic::AtomicBool,
}

/// Whether newly created / unuploaded texture slots show a neutral 1x1 gray
/// texture until their upload submission finishes (`VICTORY_SHOW_AFTER=1` or
/// live `show_after=1`; off by default).
pub(crate) fn show_after() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::show_after()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_SHOW_AFTER").is_some_and(|v| v != "0"))
    }
}

fn stamp_rebound_on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::stamp_rebound()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_STAMP_REBOUND").is_some_and(|v| v == "1"))
    }
}

fn stamp_new_tex_on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::stamp_new_tex()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_STAMP_NEW_TEX").is_some_and(|v| v == "1"))
    }
}

/// Diagnostics since last frame-rate line:
/// `[0]` already-made placed textures rebound immediately instead of nulled,
/// `[1]` slots held on neutral by `show_after`, `[2]` slots flipped to real SRV,
/// `[3]` `already_made` placed texture rebinds stamped for `bindless::uploads`.
static SHOW_STATS: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

pub(crate) fn take_show_stats() -> (u64, u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        SHOW_STATS[0].swap(0, Relaxed),
        SHOW_STATS[1].swap(0, Relaxed),
        SHOW_STATS[2].swap(0, Relaxed),
        SHOW_STATS[3].swap(0, Relaxed),
    )
}

/// Diagnostics since last frame-rate line for `sync_in_place`:
/// `[0]` 32-byte records changed, `[1]` 32-byte records scanned.
static SYNC_IN_PLACE_STATS: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

pub(crate) fn take_sync_in_place_stats() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        SYNC_IN_PLACE_STATS[0].swap(0, Relaxed),
        SYNC_IN_PLACE_STATS[1].swap(0, Relaxed),
    )
}

/// Whether `sync_heaps` skips slots that draws read through descriptor tables
/// lately (`VICTORY_SKIP_DRAW_TABLES=1` or live `skip_draw_tables=1`; default off).
pub(crate) fn skip_draw_tables() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::skip_draw_tables()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var_os("VICTORY_SKIP_DRAW_TABLES").is_some_and(|v| v != "0")
        })
    }
}

/// Slots per shard of [`HostHeap::kept`].
const KEPT_PIECE: u32 = 1024;

/// Number of striped slot write locks in [`HostHeap::slot_locks`].
const SLOT_LOCKS: usize = 1024;

/// Whether `HostHeap::keep` records per-slot `resource::life::SLOT` events
/// (`VICTORY_TRACK_LIFE=1`; off by default to avoid `GetDesc` + global mutex
/// churn on every draw-table ring overwrite in diagnostics builds).
#[cfg(feature = "diagnostics")]
fn track_life() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TRACK_LIFE").is_some_and(|v| v != "0"))
}

/// Whether `HostHeap::mirror` uses the lock-free `made_fast` atomic fast path
/// (`VICTORY_FAST_RECORD=1` or live `fast_record=1`; default off for A/B).
pub(crate) fn fast_record() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::fast_record()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var_os("VICTORY_FAST_RECORD").is_some_and(|v| v != "0")
        })
    }
}

static MIRROR_FAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn take_mirror_fast() -> u64 {
    MIRROR_FAST.swap(0, std::sync::atomic::Ordering::Relaxed)
}

/// Diagnostics (`mirror_diag:` 5s log): why draw-table slots fell into
/// `mirror_for_draw` and where time inside `mirror_for_draw` went.
/// Miss counts: `[0]` no_tag/empty, `[1]` key_changed, `[2]` lazy_tex,
/// `[3]` hold_neutral, `[4]` make_failed, `[5]` already_up_to_date.
/// Sub-step ns: `[0]` view_at, `[1]` prepare, `[2]` make, `[3]` viewed,
/// `[4]` keep, `[5]` readable.
#[cfg(feature = "diagnostics")]
static MIRROR_MISS: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];
#[cfg(feature = "diagnostics")]
static MIRROR_SUB_NS: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Diagnostics (`prepare_diag:` 5s log): branch breakdown of `prepare()` on
/// `for_draw` calls.
/// Counts: `[0]` const, `[1]` placed_tex, `[2]` tex, `[3]` buf,
/// `[4]` exact_own, `[5]` buf_cache_hit, `[6]` buf_cache_miss.
/// Ns: `[0]` const, `[1]` placed_tex, `[2]` tex, `[3]` buf.
#[cfg(feature = "diagnostics")]
static PREP_COUNT: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];
#[cfg(feature = "diagnostics")]
static PREP_NS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

#[cfg(feature = "diagnostics")]
#[inline]
pub(crate) fn add_mirror_readable_ns(ns: u64) {
    MIRROR_SUB_NS[5].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(feature = "diagnostics")]
pub(crate) fn take_mirror_diag() -> ([u64; 6], [u64; 6]) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        std::array::from_fn(|i| MIRROR_MISS[i].swap(0, Relaxed)),
        std::array::from_fn(|i| MIRROR_SUB_NS[i].swap(0, Relaxed)),
    )
}

#[cfg(feature = "diagnostics")]
pub(crate) fn take_prepare_diag() -> ([u64; 7], [u64; 4]) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        std::array::from_fn(|i| PREP_COUNT[i].swap(0, Relaxed)),
        std::array::from_fn(|i| PREP_NS[i].swap(0, Relaxed)),
    )
}

/// Task I addendum (`prep_cache` stats):
/// `[0]` gen_clears, `[1]` full_clears, `[2]` fifo_evicts, `[3]` all_hits, `[4]` all_misses.
#[cfg(feature = "diagnostics")]
static PREP_CACHE_STATS: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

#[cfg(feature = "diagnostics")]
pub(crate) fn take_prep_cache_stats() -> [u64; 5] {
    use std::sync::atomic::Ordering::Relaxed;
    std::array::from_fn(|i| PREP_CACHE_STATS[i].swap(0, Relaxed))
}

#[inline]
fn prep_cache_keep_on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::prep_cache_keep()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_PREP_CACHE_KEEP").is_some_and(|v| v == "1"))
    }
}

static SKIP_TABLED_STATS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn take_skip_tabled() -> u64 {
    SKIP_TABLED_STATS.swap(0, std::sync::atomic::Ordering::Relaxed)
}

fn frame_stamp() -> u16 {
    ((crate::frame::current() % 65_535) + 1) as u16
}

fn stamp_within(now: u16, seen: u16, window: u16) -> bool {
    if seen == 0 {
        return false;
    }
    let diff = if now >= seen {
        now - seen
    } else {
        (65_535 - seen) + now
    };
    diff <= window
}

/// A 1x1 neutral gray texture (0x80 RGBA8), shown by `show_after` in place of
/// a 2D/2DArray texture whose host copy or upload has not finished yet.
fn neutral() -> Option<&'static ID3D12Resource> {
    static TEXTURE: std::sync::OnceLock<Option<ID3D12Resource>> = std::sync::OnceLock::new();
    TEXTURE
        .get_or_init(|| {
            let host = host()?;
            let device = &host.device;
            let (from, data) = host.upload_buffer(256)?;
            // SAFETY: persistent upload buffer mapping; copy completes before return.
            unsafe {
                std::ptr::write_bytes(data, 0x80, 256);
                let mut made: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_DEFAULT,
                            ..Default::default()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: 1,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut made,
                    )
                    .ok()?;
                let made = made?;
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_COPY,
                        ..Default::default()
                    })
                    .ok()?;
                let allocator: ID3D12CommandAllocator = device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)
                    .ok()?;
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)
                    .ok()?;
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&made),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: 1,
                        Height: 1,
                        Depth: 1,
                        RowPitch: 256,
                    },
                };
                let source = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&from),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: footprint,
                    },
                };
                list.CopyTextureRegion(&to, 0, 0, 0, &source, None);
                list.Close().ok()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list).ok()?)]);
                queue.Signal(&fence, 1).ok()?;
                fence
                    .SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default())
                    .ok()?;
                Some(made)
            }
        })
        .as_ref()
}

/// Whether DXGI format `f` is an integer (`UINT`/`SINT`) format that must not
/// receive a float/UNORM neutral texture stand-in.
fn is_int_format(f: u32) -> bool {
    matches!(
        f,
        3 | 4
            | 12
            | 14
            | 17
            | 18
            | 30
            | 32
            | 36
            | 38
            | 42
            | 43
            | 50
            | 52
            | 57
            | 59
            | 62
            | 64
            | 25
    )
}

/// Writes the 1x1 neutral gray SRV for non-integer 2D/2DArray texture views,
/// falling back to [`null_for`] for cubes, 3D, buffers, or integer formats.
fn neutral_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    const TEXTURE2D: u32 = 4;
    const TEXTURE2D_ARRAY: u32 = 5;
    let (fmt, dimension) = match view {
        View::Shader(_, Some(desc)) => (crate::resource::pc_format(desc[0]), desc[1]),
        View::Placed(false, resource, desc) if resource[0] != 1 => {
            (crate::resource::pc_format(desc[0]), desc[1])
        }
        _ => (0, 0),
    };
    if is_int_format(fmt) || !matches!(dimension, TEXTURE2D | TEXTURE2D_ARRAY) {
        null_for(view, at);
        return;
    }
    let (Some(host), Some(tex)) = (host(), neutral()) else {
        null_for(view, at);
        return;
    };
    let desc = if dimension == TEXTURE2D {
        D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MipLevels: 1,
                    ..Default::default()
                },
            },
        }
    } else {
        D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                    MipLevels: 1,
                    ArraySize: 1,
                    ..Default::default()
                },
            },
        }
    };
    // SAFETY: live static texture and valid host CPU descriptor slot.
    unsafe { host.device.CreateShaderResourceView(tex, Some(&desc), at) };
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
/// (rx580) Host descriptor heaps made so far (each view heap ~2 M slots plus
/// ~24 MB of upload memory for strides and marks).
pub(crate) static HOST_HEAPS_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!("{:#x} past its end (slot {})", va - start - bytes, (va - start) / step)
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
const PORTABLE_VIEWS: u32 = 1_000_000;

/// Slots past the title's in a view heap, for tables a draw needs made
/// afresh (constant buffers copied per draw). A list holds the slots it
/// took until it is reset (its submissions have run) or released.
/// 2^16 ran out seconds into the world (every world run on an RX 9070 XT,
/// each a device removal shortly after; #59).
const DYNAMIC: u32 = 1 << 18;

/// The dynamic slots of a heap whose host would not take [`DYNAMIC`] more
/// (a capped heap, NVIDIA): the title's slots keep their room first.
const MIN_DYNAMIC: u32 = 1 << 16;

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // SAFETY: plain heap creation.
            unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            }
        };
        // Every slot a shader can index (title slots, also past a capped
        // heap, and dynamic ones): shaders read the table as a root view,
        // which has no bounds, at indices clamped below `HEAP_VIEWS`.
        let strides = (!sampler)
            .then(|| host.upload_buffer(u64::from(count.max(victory_shader::emit::HEAP_VIEWS)) * 4))
            .flatten()
            .map(|(buffer, data)| (buffer, data as usize));
        let marks = (!sampler)
            .then(|| {
                let bytes = u64::from(count.max(victory_shader::emit::HEAP_VIEWS)) * 8;
                let (buffer, data) = host.upload_buffer(bytes)?;
                crate::host::name(&buffer, || "view marks".into());
                // Every slot unmarked (all ones) until a view is made there.
                // SAFETY: our mapped buffer of `bytes` bytes.
                unsafe { std::ptr::write_bytes(data, 0xFF, bytes as usize) };
                Some((buffer, data as usize))
            })
            .flatten();
        // The larger dynamic range only where the host takes it on top of
        // every title slot; else the smaller one, and the cap after that.
        // Translated shaders clamp their indices below `HEAP_VIEWS` or
        // `HEAP_SAMPLERS`: slots up to there exist and stay null.
        let (views, samplers) = (victory_shader::emit::HEAP_VIEWS, victory_shader::emit::HEAP_SAMPLERS);
        let (heap, count, extra) = if sampler {
            match make(count.max(samplers)) {
                Ok(heap) => (heap, count, 0),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else if let Ok(heap) = make((count + DYNAMIC).max(views)) {
            (heap, count, DYNAMIC)
        } else {
            // shortcut: a host that caps its heaps below `HEAP_VIEWS` (NVIDIA)
            // faults on an index past them, as before the clamp.
            match make(count + MIN_DYNAMIC) {
                Ok(heap) => (heap, count, MIN_DYNAMIC),
                Err(e) if count + MIN_DYNAMIC > PORTABLE_VIEWS => {
                    // shortcut: descriptors past the host's limit are left
                    // out; a title that reaches them needs remapping.
                    tracing::warn!(error = %e, count, "host view heap capped at {PORTABLE_VIEWS}");
                    (make(PORTABLE_VIEWS).ok()?, PORTABLE_VIEWS - MIN_DYNAMIC, MIN_DYNAMIC)
                }
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        tracing::debug!(count, sampler, "host descriptor heap");
        HOST_HEAPS_MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: a live shader-visible heap.
        let (gpu, total) = unsafe {
            (heap.GetGPUDescriptorHandleForHeapStart().ptr, heap.GetDesc().NumDescriptors)
        };
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            gpu,
            u64::from(total) * u64::from(step),
            u64::from(step),
            sampler,
        ));
        let h = HostHeap {
            heap,
            cpu,
            gpu,
            step,
            count,
            dynamic: extra,
            sampler,
            made: (0..count as usize)
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            slot_locks: (0..SLOT_LOCKS)
                .map(|_| Mutex::new(()))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            made_fast: (0..count as usize)
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            kept: (0..(count + extra).div_ceil(KEPT_PIECE))
                .map(|_| Mutex::new(vec![None; KEPT_PIECE as usize]))
                .collect(),
            next: Mutex::new((0, vec![false; extra as usize])),
            pairs: Mutex::new((count + extra, Vec::new())),
            pairs_end: match victory_shader::emit::NULL_BUFFER_VIEW {
                null if !sampler && null > count + extra && null < total => null - 1,
                _ => total,
            },
            strides,
            marks,
            addresses: std::sync::OnceLock::new(),
            viewed: Default::default(),
            pending_show: Mutex::new(Vec::new()),
            seen: Mutex::new(Vec::new()),
            tabled: if sampler {
                Vec::new()
            } else {
                (0..count as usize)
                    .map(|_| std::sync::atomic::AtomicU16::new(0))
                    .collect()
            },
            last_skip_tables: std::sync::atomic::AtomicBool::new(false),
        };
        if !sampler {
            crate::bindless::register(&h.viewed);
        }
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every slot starts
        // null instead.
        let started = std::time::Instant::now();
        if let Err(e) = h.fill_null(kind, total) {
            tracing::warn!(error = %e, "host descriptor heap not made null");
        }
        tracing::debug!(ms = started.elapsed().as_millis(), "host descriptor heap made null");
        // What shaders read instead of a slot without a buffer view where
        // they take one at a computed index (`victory_shader::emit`, "Buffer
        // views at computed heap indices"): a null raw SRV, and UAV below it.
        let null = victory_shader::emit::NULL_BUFFER_VIEW;
        if !sampler && null > count + extra && null < total {
            h.raw_view_at(null, None, 0, 0, false);
            h.raw_view_at(null - 1, None, 0, 0, true);
        } else if !sampler {
            tracing::warn!(count, total, "no room for the null buffer views: computed indices of slots without a buffer view read what is there");
        }
        Some(h)
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        const BLOCK: u32 = 1 << 16;
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: BLOCK,
                    ..Default::default()
                })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            if self.sampler {
                null_sampler(start);
            } else {
                null_view(start);
            }
            let mut filled = 1;
            while filled < BLOCK {
                let n = filled.min(BLOCK - filled);
                host.device.CopyDescriptorsSimple(n, at(filled), start, kind);
                filled += n;
            }
            let mut done = 0;
            while done < total {
                let n = BLOCK.min(total - done);
                host.device.CopyDescriptorsSimple(n, self.cpu(done), start, kind);
                done += n;
            }
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.cpu(index));
    }
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    };
    // SAFETY: a slot of a sampler heap of ours.
    unsafe { host.device.CreateSampler(&desc, at) };
}

impl HostHeap {
    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let (next, taken) = &mut *guard;
        let n = n as usize;
        // Search from `next` on, then from the start (extending past cursor by
        // n - 1 so contiguous runs crossing the cursor are not missed).
        let cursor = *next as usize;
        let end = self.dynamic as usize;
        let second_end = cursor.saturating_add(n.saturating_sub(1)).min(end);
        let starts = (cursor..end).chain(0..second_end);
        let mut run = 0;
        let mut found = None;
        let mut last = usize::MAX;
        for at in starts {
            // A run cannot wrap past the end.
            if at != last.wrapping_add(1) {
                run = 0;
            }
            last = at;
            run = if taken[at] { 0 } else { run + 1 };
            if run == n {
                found = Some(at + 1 - n);
                break;
            }
        }
        let Some(first) = found else {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(n, "no free dynamic descriptor slots: a table is not made"));
            return None;
        };
        taken[first..first + n].fill(true);
        *next = ((first + n) % self.dynamic as usize) as u32;
        Some(self.count + first as u32)
    }

    /// Two consecutive slots (view heaps only) kept until
    /// [`HostHeap::free_pair`]: past the dynamic slots where the heap has
    /// room (a host copy's views, `crate::memory`, for as long as it
    /// lives), else dynamic ones.
    pub(crate) fn pair(&self) -> Option<u32> {
        if self.sampler {
            return None;
        }
        {
            let mut pairs = self.pairs.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(index) = pairs.1.pop() {
                return Some(index);
            }
            if pairs.0 + 2 <= self.pairs_end {
                pairs.0 += 2;
                return Some(pairs.0 - 2);
            }
        }
        self.dynamic(2)
    }

    /// Gives back a pair [`HostHeap::pair`] returned.
    pub(crate) fn free_pair(&self, index: u32) {
        if index >= self.count + self.dynamic {
            self.pairs.lock().unwrap_or_else(|e| e.into_inner()).1.push(index);
        } else {
            self.release(index, 2);
        }
    }

    /// The title slots this heap has host slots for; fewer than the title's
    /// when the host caps its size.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned).
    ///
    /// [`dynamic`]: HostHeap::dynamic
    pub(crate) fn release(&self, first: u32, n: u32) {
        let Some(at) = first.checked_sub(self.count) else {
            return;
        };
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let end = (at + n).min(self.dynamic) as usize;
        if let Some(slots) = guard.1.get_mut(at as usize..end) {
            slots.fill(false);
        }
    }

    /// Makes slot `index` (a dynamic one) from `view`; a null view if the
    /// host cannot.
    pub(crate) fn make_at(&self, index: u32, view: &View) {
        let (kept, mark) = make_marked(view, self.cpu(index));
        if kept.is_none() {
            null_for(view, self.cpu(index));
        }
        self.keep(index, kept.flatten());
        self.set_stride(index, Some(view));
        self.set_mark(index, mark);
    }

    /// Makes slot `index` (a dynamic one) a raw view, shader resource or
    /// unordered access (`uav`), of `bytes` of `buffer` from byte `first`
    /// (both multiples of 4), which it holds; a null one for no buffer, or
    /// for unordered access to a buffer shaders cannot write.
    pub(crate) fn raw_view_at(&self, index: u32, buffer: Option<&ID3D12Resource>, first: u64, bytes: u64, uav: bool) {
        let Some(host) = host() else { return };
        let writable = |b: &ID3D12Resource| {
            // SAFETY: a live buffer.
            unsafe { b.GetDesc() }.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
        };
        let buffer = buffer.filter(|&b| !uav || writable(b));
        // shortcut: a buffer view holds at most 2^27 elements (512 MiB raw).
        let (first, elements) = match buffer {
            Some(_) => (first / 4, (bytes / 4).clamp(1, 1 << 27) as u32),
            // A null view still names its size.
            None => (0, 1),
        };
        // SAFETY: a slot of our heap; the buffer is live (or none: a null view).
        unsafe {
            if uav {
                let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            FirstElement: first,
                            NumElements: elements,
                            Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                            ..Default::default()
                        },
                    },
                };
                host.device
                    .CreateUnorderedAccessView(buffer, None, Some(&desc), self.cpu(index));
            } else {
                let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV {
                            FirstElement: first,
                            NumElements: elements,
                            StructureByteStride: 0,
                            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                        },
                    },
                };
                host.device
                    .CreateShaderResourceView(buffer, Some(&desc), self.cpu(index));
            }
        }
        self.keep(index, buffer.map(|b| (b.clone(), None)));
        self.write_stride(index, 4);
        self.set_mark(index, None);
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    pub(crate) fn make_null(&self, index: u32) {
        if self.sampler {
            self.null_sampler(index);
        } else {
            null_view(self.cpu(index));
        }
        self.keep(index, None);
        self.set_stride(index, None);
        self.set_mark(index, None);
        if index < self.count {
            self.viewed.set(index, None, false);
        }
    }

    /// Enters the byte stride of `view` (0 for none or not a buffer view)
    /// for slot `index` in the view-stride table, with the integer-format
    /// bits of a typed buffer view ([`view_kind`]).
    fn set_stride(&self, index: u32, view: Option<&View>) {
        self.write_stride(index, view.map_or(0, |v| view_stride(v) | view_kind(v)));
    }

    fn write_stride(&self, index: u32, stride: u32) {
        let Some((_, data)) = &self.strides else { return };
        if index >= self.count.max(victory_shader::emit::HEAP_VIEWS) {
            return;
        }
        // SAFETY: a dword of the mapped table, which has one per slot below
        // the larger of the title's count and `HEAP_VIEWS`.
        unsafe { (*data as *mut u32).add(index as usize).write_volatile(stride) };
    }

    /// The view-stride table, for root SRV `VIEW_STRIDES`.
    pub(crate) fn strides(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|(buffer, _)| buffer)
    }

    /// Enters slot `index`'s view-mark entry: the mark bit and phase of the
    /// unordered buffer view there ([`crate::shadow::Shadow::mark_entry`]),
    /// none for anything else.
    pub(crate) fn set_mark(&self, index: u32, entry: Option<(u32, u32)>) {
        let Some((_, data)) = &self.marks else { return };
        if index >= self.count.max(victory_shader::emit::HEAP_VIEWS) {
            return;
        }
        let entry = entry.unwrap_or((victory_shader::emit::VIEW_MARK_NONE, 0));
        // SAFETY: two dwords of the mapped table, which has two per slot
        // below the larger of the title's count and `HEAP_VIEWS`.
        unsafe {
            let at = (*data as *mut u32).add(2 * index as usize);
            at.write_volatile(entry.0);
            at.add(1).write_volatile(entry.1);
        }
    }

    /// The view-mark table, for the root SRV of shaders marking their writes.
    pub(crate) fn marks(&self) -> Option<&ID3D12Resource> {
        self.marks.as_ref().map(|(buffer, _)| buffer)
    }

    #[inline]
    fn slot_lock(&self, index: u32) -> std::sync::MutexGuard<'_, ()> {
        self.slot_locks[(index as usize) & (SLOT_LOCKS - 1)]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    #[inline]
    fn made_load(&self, index: u32) -> u64 {
        self.made
            .get(index as usize)
            .map_or(0, |slot| slot.load(std::sync::atomic::Ordering::Acquire))
    }

    fn kept_piece(&self, index: u32) -> Option<(std::sync::MutexGuard<'_, Vec<Kept>>, usize)> {
        if index >= self.count + self.dynamic {
            return None;
        }
        let piece = self.kept.get((index / KEPT_PIECE) as usize)?;
        Some((piece.lock().unwrap_or_else(|e| e.into_inner()), (index % KEPT_PIECE) as usize))
    }

    fn kept_is_some(&self, index: u32) -> bool {
        self.kept_piece(index).is_some_and(|(kept, at)| kept[at].is_some())
    }

    fn made_fast_set(&self, index: u32, key: u64) {
        if let Some(slot) = self.made_fast.get(index as usize) {
            slot.store(key, std::sync::atomic::Ordering::Release);
        }
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    fn keep(&self, index: u32, resource: Kept) {
        let Some((mut kept, at)) = self.kept_piece(index) else {
            return;
        };
        let slot = &mut kept[at];
        let old = std::mem::replace(slot, resource);
        let same_raw = match (&old, slot.as_ref()) {
            (Some((a, _)), Some((b, _))) => {
                windows::core::Interface::as_raw(a) == windows::core::Interface::as_raw(b)
            }
            _ => false,
        };
        #[cfg(feature = "diagnostics")]
        let changed_tex = if track_life()
            && !same_raw
            && !self.sampler
            && let Some((old, _)) = &old
            // SAFETY: a live resource.
            && unsafe { old.GetDesc() }.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
        {
            use windows::core::Interface;
            Some((old.as_raw() as usize, crate::resource::life::holders(old)))
        } else {
            None
        };
        drop(kept);
        #[cfg(feature = "diagnostics")]
        if let Some((raw, left)) = changed_tex {
            crate::resource::life::note(raw, crate::resource::life::SLOT, u64::from(index), left);
        }
        // Title threads rewrite slots while the GPU runs a submission;
        // one of its shaders may hold the old descriptor (or read the
        // slot at an index from wrong data): what it views is freed
        // only once that work has run (outside the piece lock).
        // When the new slot still holds a COM ref to the exact same host
        // resource (`same_raw`), dropping `old` cannot hit refcount 0, so
        // skip the retired queue completely.
        if !same_raw && let Some((old, _)) = old {
            crate::host::retire(old);
        }
    }

    /// The host address of the slots' view addresses (see the field), made
    /// on first use from the slots made so far.
    pub(crate) fn view_addresses(&self) -> Option<u64> {
        let made = self.addresses.get_or_init(|| {
            let (buffer, data) = host()?.upload_buffer(u64::from(self.count) * 16)?;
            crate::host::name(&buffer, || "view addresses".into());
            let data = data as usize;
            for (i, slot) in self.made.iter().enumerate() {
                let key = slot.load(std::sync::atomic::Ordering::Acquire);
                let view = (key != 0).then(|| view_at(key as u32, (key >> 32) as u32)).flatten();
                write_address(data, i, view.as_ref());
            }
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            Some((buffer, data, gpu))
        });
        made.as_ref().map(|m| m.2)
    }

    /// Slot `index` now holds `view` (or no view): its view address.
    fn note_address(&self, index: u32, view: Option<&View>) {
        if let Some(Some((_, data, _))) = self.addresses.get() {
            write_address(*data, index as usize, view);
        }
    }

    /// Makes slots `index` and `index + 1` (dynamic ones) a raw shader
    /// resource view and a raw unordered access view of the first `bytes`
    /// (a multiple of 4) of `buffer`, which they hold; null views for no
    /// buffer.
    pub(crate) fn raw_pair_at(&self, index: u32, buffer: Option<&ID3D12Resource>, bytes: u64) {
        let Some(host) = host() else { return };
        // shortcut: a buffer view holds at most 2^27 elements (512 MiB raw);
        // a longer copy's rest reads 0 through it.
        let elements = (bytes / 4).min(1 << 27) as u32;
        let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 0,
                    NumElements: elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: elements,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: slots of our heap; the buffer is live (or none: null views).
        unsafe {
            host.device
                .CreateShaderResourceView(buffer, Some(&srv), self.cpu(index));
            host.device
                .CreateUnorderedAccessView(buffer, None, Some(&uav), self.cpu(index + 1));
        }
        self.keep(index, buffer.map(|b| (b.clone(), None)));
        self.keep(index + 1, buffer.map(|b| (b.clone(), None)));
        self.write_stride(index, 4);
        self.write_stride(index + 1, 4);
        // Writes through these are title memory's, marked in its page table.
        self.set_mark(index, None);
        self.set_mark(index + 1, None);
    }

    /// The shader-visible handle of slot `index`.
    pub(crate) fn gpu(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.gpu + u64::from(index) * u64::from(self.step),
        }
    }

    fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    /// A heap sync of slots `first..last`, whose records are at `start` +
    /// index × `step`: [`HostHeap::mirror`] of each slot whose record
    /// differs from what the slot holds, the rest passed by as `mirror`
    /// would, with one lock of each kind for them all instead of two per slot
    /// (a world frame looks at ~700,000 slots, run perf3: ~75 ms).
    pub(crate) fn sync_slots(&self, first: u32, last: u32, start: u64, step: u64) {
        let at = |i: u32| start + u64::from(i) * step;
        // SAFETY: records in title heap memory the caller found mapped.
        let records: Vec<[u32; 3]> =
            (first..last).map(|i| unsafe { (at(i) as *const [u32; 3]).read_unaligned() }).collect();
        let current = views_current(&records);
        let stale: Vec<u32> = (first..last)
            .zip(records.iter().zip(current))
            .filter(|&(i, (&[_, view, generation], current))| match self.made.get(i as usize) {
                Some(m) if current => {
                    m.load(std::sync::atomic::Ordering::Acquire)
                        != (u64::from(generation) << 32 | u64::from(view))
                }
                Some(m) => m.load(std::sync::atomic::Ordering::Acquire) != 0,
                None => true,
            })
            .map(|(i, _)| i)
            .collect();
        for i in stale {
            self.mirror(i, at(i), false);
        }
    }

    /// Parallel heap sync across dirty `(from, to)` page slices: when
    /// `sync_in_place` is active, compares 32-byte records in-place with AVX2
    /// against `self.seen` and inspects only changed slots; otherwise reads
    /// each page via `read_into`, skips empty slots without touching `VIEWS`,
    /// checks only tagged slots under `VIEWS.read()`, and mirrors stale slots.
    pub(crate) fn sync_pages(&self, pages: &[(usize, usize)], start: u64, step: u64, count: u32) -> (u64, u64) {
        #[cfg(target_arch = "x86_64")]
        if crate::safecopy::sync_in_place() && step == 32 && start % 32 == 0 && self.count > 0 {
            return self.sync_pages_in_place(pages, start, count);
        }
        if let Ok(mut seen) = self.seen.try_lock()
            && !seen.is_empty()
        {
            seen.clear();
            seen.shrink_to_fit();
        }
        let skip_tables = !self.sampler && skip_draw_tables();
        let now_stamp = if skip_tables { frame_stamp() } else { 0 };
        let scan_chunk = |chunk: &[(usize, usize)]| -> (u64, u64, Vec<u32>) {
            let mut page_bytes = Vec::new();
            let mut tagged: Vec<(u32, u32, u32)> = Vec::new();
            let mut stale = Vec::new();
            let mut looked = 0u64;
            let mut skipped_tabled = 0u64;
            for &(from, to) in chunk {
                let len = to - from;
                page_bytes.resize(len, 0);
                if !crate::host::read_into(from as *const u8, &mut page_bytes) {
                    continue;
                }
                let first = ((from as u64 - start) / step) as u32;
                let last = ((to as u64 - start).div_ceil(step)).min(u64::from(count)) as u32;
                if first >= last {
                    continue;
                }
                looked += u64::from(last - first);
                tagged.clear();
                for i in first..last {
                    if skip_tables && self.tabled_lately(i, now_stamp) {
                        skipped_tabled += 1;
                        continue;
                    }
                    let slot_addr = (start + u64::from(i) * step) as usize;
                    let [tag, view, generation] = if slot_addr >= from && slot_addr + 12 <= to {
                        let off = slot_addr - from;
                        let b = &page_bytes[off..off + 12];
                        [
                            u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                            u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
                            u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
                        ]
                    } else {
                        // SAFETY: record straddling page boundary on mapped heap.
                        unsafe { (slot_addr as *const [u32; 3]).read_unaligned() }
                    };
                    let m = self
                        .made
                        .get(i as usize)
                        .map(|a| a.load(std::sync::atomic::Ordering::Acquire));
                    if tag != VIEW_TAG {
                        if m.is_none_or(|v| v != 0) {
                            stale.push(i);
                        }
                    } else {
                        tagged.push((i, view, generation));
                    }
                }
                if !tagged.is_empty() {
                    let pairs: Vec<(u32, u32)> = tagged.iter().map(|&(_, v, g)| (v, g)).collect();
                    let current = entries_current(&pairs);
                    for (&(i, view, generation), cur) in tagged.iter().zip(current) {
                        let need = match self.made.get(i as usize) {
                            Some(m) if cur => {
                                m.load(std::sync::atomic::Ordering::Acquire)
                                    != (u64::from(generation) << 32 | u64::from(view))
                            }
                            Some(m) => m.load(std::sync::atomic::Ordering::Acquire) != 0,
                            None => true,
                        };
                        if need {
                            stale.push(i);
                        }
                    }
                }
            }
            (looked, skipped_tabled, stale)
        };

        const CHUNK: usize = 4;
        let stale: Vec<u32> = if pages.len() >= CHUNK * 2 {
            let chunks: Vec<&[(usize, usize)]> = pages.chunks(CHUNK).collect();
            let results: Vec<Mutex<(u64, u64, Vec<u32>)>> =
                (0..chunks.len()).map(|_| Mutex::new((0, 0, Vec::new()))).collect();
            crate::texture::in_parallel(chunks.len(), |c| {
                let res = scan_chunk(chunks[c]);
                *results[c].lock().unwrap_or_else(|e| e.into_inner()) = res;
            });
            let mut all = Vec::new();
            for r in results {
                let (looked, skipped, s) = r.into_inner().unwrap_or_else(|e| e.into_inner());
                if skipped > 0 {
                    SKIP_TABLED_STATS.fetch_add(skipped, std::sync::atomic::Ordering::Relaxed);
                }
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::SyncSlots, looked);
                let _ = looked;
                all.extend(s);
            }
            all
        } else {
            let (looked, skipped, s) = scan_chunk(pages);
            if skipped > 0 {
                SKIP_TABLED_STATS.fetch_add(skipped, std::sync::atomic::Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::SyncSlots, looked);
            let _ = looked;
            s
        };
        let stale_n = stale.len() as u64;
        let short_mode = super::mirror_fast_mode() & 2 != 0 && !self.sampler;
        if stale.len() >= 64 {
            if short_mode {
                let chunks: Vec<&[u32]> = stale.chunks(64).collect();
                crate::texture::in_parallel(chunks.len(), |c| {
                    self.mirror_batch_short(chunks[c], start, step);
                });
            } else {
                crate::texture::in_parallel(stale.len(), |k| {
                    let i = stale[k];
                    self.mirror(i, start + u64::from(i) * step, false);
                });
            }
        } else if short_mode && stale.len() >= 8 {
            self.mirror_batch_short(&stale, start, step);
        } else {
            for i in stale {
                self.mirror(i, start + u64::from(i) * step, false);
            }
        }
        (stale_n, stale_n)
    }

    /// `VICTORY_MIRROR_FAST=short|all` (ka1 59b827e0): within a batch of stale
    /// slots, caches `(View, Prepared)` per `(generation << 32 | view_id)`
    /// record key (valid while `shadow::generation()` is unchanged) so repeated
    /// identical buffer/texture views skip redundant `VIEWS` and `shadow::find`
    /// lookups.
    fn mirror_batch_short(&self, stale: &[u32], start: u64, step: u64) {
        let mut cache: std::collections::HashMap<u64, (View, Prepared)> =
            std::collections::HashMap::new();
        let mut buf_gen = crate::shadow::generation();
        let mut hits = 0u64;
        for &i in stale {
            let handle = start + u64::from(i) * step;
            let now_gen = crate::shadow::generation();
            if now_gen != buf_gen {
                cache.clear();
                buf_gen = now_gen;
            }
            // SAFETY: the handle is a descriptor slot in title memory.
            let [tag, id, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            let key = u64::from(generation) << 32 | u64::from(id);
            if tag == VIEW_TAG
                && key != 0
                && let Some((view, prepared)) = cache.get(&key)
            {
                hits += 1;
                let _ = self.mirror_with_prepared(i, handle, [tag, id, generation], view.clone(), prepared.clone());
                continue;
            }
            if let Some((view, prepared, _)) = self.mirror_ex(i, handle, false)
                && tag == VIEW_TAG
                && key != 0
                && !is_placed_texture(&view)
            {
                cache.insert(key, (view, prepared));
            }
        }
        if hits > 0 {
            MIRROR_SHORT_HITS.fetch_add(hits, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Mirrors slot `index` (`for_draw = false`) reusing an already-resolved
    /// `(view, prepared)` from `mirror_batch_short`.
    fn mirror_with_prepared(
        &self,
        index: u32,
        handle: u64,
        record: [u32; 3],
        view: View,
        prepared: Prepared,
    ) -> Option<()> {
        if index >= self.count {
            return None;
        }
        let [tag, i, generation] = record;
        let key = u64::from(generation) << 32 | u64::from(i);
        if self.made_load(index) == key {
            return Some(());
        }
        let _guard = self.slot_lock(index);
        // SAFETY: descriptor slot in title memory.
        if unsafe { (handle as *const [u32; 3]).read_unaligned() } != [tag, i, generation] {
            drop(_guard);
            let _ = self.mirror_ex(index, handle, false);
            return Some(());
        }
        if self.made_load(index) == key {
            return Some(());
        }
        if stamp_new_tex_on()
            && let Prepared::Texture(_, copy) = &prepared
            && copy.title_written()
            && !copy.host_written.load(std::sync::atomic::Ordering::Relaxed)
            && !copy.uploaded.load(std::sync::atomic::Ordering::Relaxed)
        {
            copy.stamp();
        }
        let hold_neutral = !self.sampler && show_after() && needs_upload_prepared(&view, &prepared);
        self.made_fast_set(index, 0);
        self.set_stride(index, Some(&view));
        self.note_address(index, Some(&view));
        self.made[index as usize].store(key, std::sync::atomic::Ordering::Release);
        let (kept, mark) = if hold_neutral {
            (None, None)
        } else {
            make_marked_prepared(&view, &prepared, self.cpu(index))
        };
        self.set_mark(index, mark);
        if kept.is_none() && !self.sampler {
            if show_after() && hold_neutral {
                neutral_for(&view, self.cpu(index));
            } else {
                null_for(&view, self.cpu(index));
            }
        }
        let kept_ok = kept.is_some();
        if !self.sampler {
            let seen = seen_from_prepared(&view, &prepared, kept_ok || hold_neutral);
            self.viewed.set_seen(index, seen);
        }
        let kept_res = kept.flatten();
        let has_kept = kept_res.is_some();
        self.keep(index, kept_res);
        if !hold_neutral && (self.sampler || !is_texture(&view) || has_kept) {
            self.made_fast_set(index, key);
        }
        if hold_neutral {
            SHOW_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut pending = self.pending_show.lock().unwrap_or_else(|e| e.into_inner());
            pending.push((index, handle, key));
        }
        Some(())
    }

    fn tabled_lately(&self, index: u32, now_stamp: u16) -> bool {
        let Some(slot) = self.tabled.get(index as usize) else {
            return false;
        };
        let seen = slot.load(std::sync::atomic::Ordering::Relaxed);
        stamp_within(now_stamp, seen, 16)
    }

    #[cfg(target_arch = "x86_64")]
    fn sync_pages_in_place(&self, pages: &[(usize, usize)], start: u64, count: u32) -> (u64, u64) {
        let limit = count.min(self.count) as usize;
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(pages.len());
        let mut disjoint = true;
        let mut prev_end = 0usize;
        for &(from, to) in pages {
            let first = ((from as u64).saturating_sub(start) / 32) as usize;
            let last = ((to as u64).saturating_sub(start).div_ceil(32) as usize).min(limit);
            if first >= last {
                continue;
            }
            if first < prev_end {
                disjoint = false;
            }
            prev_end = prev_end.max(last);
            ranges.push((first, last));
        }
        if ranges.is_empty() {
            return (0, 0);
        }
        if !disjoint {
            ranges.sort_unstable();
            let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
            for (a, b) in ranges {
                match merged.last_mut() {
                    Some((_, end)) if *end >= a => *end = (*end).max(b),
                    _ => merged.push((a, b)),
                }
            }
            ranges = merged;
        }
        let skip_tables = !self.sampler && skip_draw_tables();
        let was_skip = self
            .last_skip_tables
            .swap(skip_tables, std::sync::atomic::Ordering::Relaxed);
        let now_stamp = if skip_tables { frame_stamp() } else { 0 };
        #[cfg(feature = "diagnostics")]
        let diag = crate::live::diag_timers();
        #[cfg(feature = "diagnostics")]
        let t_scan = diag.then(std::time::Instant::now);
        let use_pool = sync_pool_on() || crate::texture::work_pool_threads() >= 2;
        let (changed_total, stale): (u64, Vec<u32>) = {
            let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
            let need_bytes = (self.count as usize) * 32;
            if was_skip && !skip_tables {
                // Toggled skip_draw_tables 1 -> 0: force re-check of skipped slots once.
                seen.fill(0xFF);
            }
            if seen.len() < need_bytes {
                seen.resize(need_bytes, 0xFF);
            }
            let seen_base = seen.as_mut_ptr() as usize;

            let scan_chunk = |chunk: &[(usize, usize)]| -> (u64, u64, u64, Vec<u32>) {
                let mut bits: Vec<u64> = Vec::new();
                let mut tagged: Vec<(u32, u32, u32)> = Vec::new();
                let mut stale: Vec<u32> = Vec::new();
                let mut scanned = 0u64;
                let mut changed = 0u64;
                let mut skipped_tabled = 0u64;
                for &(first, last) in chunk {
                    let n = last - first;
                    scanned += n as u64;
                    bits.clear();
                    bits.resize(n.div_ceil(64), 0);
                    let title_ptr = (start as usize + first * 32) as *const u8;
                    let seen_ptr = (seen_base + first * 32) as *mut u8;
                    // SAFETY: `ranges` are strictly disjoint within `0..self.count`,
                    // `seen` is exclusively locked with `self.count * 32` bytes, and
                    // `safecopy::sync_in_place()` verified AVX2 + VEH handler.
                    let _ = unsafe { crate::safecopy::changed(title_ptr, seen_ptr, n, &mut bits) };
                    if bits.iter().all(|&w| w == 0) {
                        continue;
                    }
                    tagged.clear();
                    for (wi, &word) in bits.iter().enumerate() {
                        let mut w = word;
                        while w != 0 {
                            let bit = w.trailing_zeros() as usize;
                            w &= w - 1;
                            let rel = wi * 64 + bit;
                            if rel >= n {
                                break;
                            }
                            changed += 1;
                            let slot = (first + rel) as u32;
                            if skip_tables && self.tabled_lately(slot, now_stamp) {
                                skipped_tabled += 1;
                                continue;
                            }
                            // SAFETY: `rel < n`, `seen_ptr + rel * 32` holds the
                            // 32-byte record just copied from title memory.
                            let [tag, view, generation] = unsafe {
                                (seen_ptr.add(rel * 32) as *const [u32; 3]).read_unaligned()
                            };
                            let m = self
                                .made
                                .get(slot as usize)
                                .map(|a| a.load(std::sync::atomic::Ordering::Acquire));
                            if tag != VIEW_TAG {
                                if m.is_none_or(|v| v != 0) {
                                    #[cfg(feature = "diagnostics")]
                                    if diag {
                                        crate::copystat::note_stale_kind(0, 1);
                                    }
                                    stale.push(slot);
                                }
                            } else {
                                tagged.push((slot, view, generation));
                            }
                        }
                    }
                    if !tagged.is_empty() {
                        let pairs: Vec<(u32, u32)> = tagged.iter().map(|&(_, v, g)| (v, g)).collect();
                        let current = entries_current(&pairs);
                        for (&(slot, view, generation), cur) in tagged.iter().zip(current) {
                            let need = match self.made.get(slot as usize) {
                                Some(m) if cur => {
                                    m.load(std::sync::atomic::Ordering::Acquire)
                                        != (u64::from(generation) << 32 | u64::from(view))
                                }
                                Some(m) => {
                                    let dead = m.load(std::sync::atomic::Ordering::Acquire) != 0;
                                    #[cfg(feature = "diagnostics")]
                                    if diag && dead {
                                        crate::copystat::note_stale_kind(1, 1);
                                    }
                                    dead
                                }
                                None => true,
                            };
                            if need {
                                stale.push(slot);
                            }
                        }
                    }
                }
                (scanned, changed, skipped_tabled, stale)
            };

            const CHUNK: usize = 4;
            if ranges.len() >= CHUNK * 2 {
                let chunks: Vec<&[(usize, usize)]> = ranges.chunks(CHUNK).collect();
                let results: Vec<Mutex<(u64, u64, u64, Vec<u32>)>> =
                    (0..chunks.len()).map(|_| Mutex::new((0, 0, 0, Vec::new()))).collect();
                if use_pool {
                    crate::texture::in_parallel_pooled(chunks.len(), 1, |c| {
                        let res = scan_chunk(chunks[c]);
                        *results[c].lock().unwrap_or_else(|e| e.into_inner()) = res;
                    });
                } else {
                    crate::texture::in_parallel(chunks.len(), |c| {
                        let res = scan_chunk(chunks[c]);
                        *results[c].lock().unwrap_or_else(|e| e.into_inner()) = res;
                    });
                }
                let mut all = Vec::new();
                let mut chg_sum = 0u64;
                for r in results {
                    let (scanned, changed, skipped, s) =
                        r.into_inner().unwrap_or_else(|e| e.into_inner());
                    chg_sum += changed;
                    SYNC_IN_PLACE_STATS[0].fetch_add(changed, std::sync::atomic::Ordering::Relaxed);
                    SYNC_IN_PLACE_STATS[1].fetch_add(scanned, std::sync::atomic::Ordering::Relaxed);
                    if skipped > 0 {
                        SKIP_TABLED_STATS.fetch_add(skipped, std::sync::atomic::Ordering::Relaxed);
                    }
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::SyncSlots, scanned);
                    all.extend(s);
                }
                (chg_sum, all)
            } else {
                let (scanned, changed, skipped, s) = scan_chunk(&ranges);
                SYNC_IN_PLACE_STATS[0].fetch_add(changed, std::sync::atomic::Ordering::Relaxed);
                SYNC_IN_PLACE_STATS[1].fetch_add(scanned, std::sync::atomic::Ordering::Relaxed);
                if skipped > 0 {
                    SKIP_TABLED_STATS.fetch_add(skipped, std::sync::atomic::Ordering::Relaxed);
                }
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::SyncSlots, scanned);
                (changed, s)
            }
        };
        #[cfg(feature = "diagnostics")]
        {
            if let Some(t) = t_scan {
                crate::copystat::sync_sub_us(
                    crate::copystat::SyncSub::Avx2Scan,
                    t.elapsed().as_micros() as u64,
                );
            }
            crate::copystat::sync_sub_counts(false, 0, stale.len() as u64);
            if diag && stale.len() >= 8 {
                let mut uniq = std::collections::HashSet::with_capacity(stale.len());
                let mut dups = 0u64;
                for &slot in &stale {
                    let at = (start + u64::from(slot) * 32) as *const [u32; 3];
                    // SAFETY: descriptor slot in title memory.
                    let [tag, id, g] = unsafe { at.read_unaligned() };
                    if tag == VIEW_TAG {
                        let k = u64::from(g) << 32 | u64::from(id);
                        if !uniq.insert(k) {
                            dups += 1;
                        }
                    }
                }
                if dups > 0 {
                    crate::copystat::note_stale_kind(7, dups);
                }
            }
        }
        let stale_total = stale.len() as u64;
        #[cfg(feature = "diagnostics")]
        let t_mirror = diag.then(std::time::Instant::now);
        let short_mode = super::mirror_fast_mode() & 2 != 0 && !self.sampler;
        if stale.len() >= 64 {
            if short_mode {
                let chunks: Vec<&[u32]> = stale.chunks(64).collect();
                if use_pool {
                    crate::texture::in_parallel_pooled(chunks.len(), 1, |c| {
                        self.mirror_batch_short(chunks[c], start, 32);
                    });
                } else {
                    crate::texture::in_parallel(chunks.len(), |c| {
                        self.mirror_batch_short(chunks[c], start, 32);
                    });
                }
            } else if use_pool {
                crate::texture::in_parallel_pooled(stale.len(), 32, |k| {
                    let i = stale[k];
                    self.mirror(i, start + u64::from(i) * 32, false);
                });
            } else {
                crate::texture::in_parallel(stale.len(), |k| {
                    let i = stale[k];
                    self.mirror(i, start + u64::from(i) * 32, false);
                });
            }
        } else if short_mode && stale.len() >= 8 {
            self.mirror_batch_short(&stale, start, 32);
        } else {
            for i in stale {
                self.mirror(i, start + u64::from(i) * 32, false);
            }
        }
        #[cfg(feature = "diagnostics")]
        if let Some(t) = t_mirror {
            crate::copystat::sync_sub_us(
                crate::copystat::SyncSub::MirrorStale,
                t.elapsed().as_micros() as u64,
            );
        }
        (changed_total, stale_total)
    }

    /// Lock-free check (`fast_record=1`): returns the packed view `key` if host
    /// slot `index` is already mirrored from the exact record at `handle`
    /// without locking `VIEWS` or cloning `View`.
    #[inline]
    pub(crate) fn mirror_fast_key(&self, index: u32, handle: u64) -> Option<u64> {
        if index >= self.count || !fast_record() {
            return None;
        }
        if let Some(slot) = self.tabled.get(index as usize) {
            slot.store(frame_stamp(), std::sync::atomic::Ordering::Relaxed);
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        if tag == VIEW_TAG
            && key != 0
            && self.made_fast[index as usize].load(std::sync::atomic::Ordering::Acquire) == key
        {
            #[cfg(feature = "diagnostics")]
            if crate::live::diag_timers() {
                MIRROR_FAST.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            #[cfg(not(feature = "diagnostics"))]
            MIRROR_FAST.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Some(key);
        }
        None
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws (`for_draw`), which also copy their
    /// data: a host copy of a buffer is made on first use.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        self.mirror_ex(index, handle, for_draw).map(|(v, _, _)| v)
    }

    /// Draw-table variant of [`HostHeap::mirror`]: also returns the
    /// already-resolved [`Prepared`] resource (so `readable` skips redundant
    /// `placed_texture` / `view_copy` / `host_copy` lookups) and the published
    /// `made_fast` key (`0` if not published) so the caller can populate its
    /// per-list `readable_seen` cache immediately.
    pub(crate) fn mirror_for_draw(
        &self,
        index: u32,
        handle: u64,
    ) -> Option<(View, Prepared, u64)> {
        self.mirror_ex(index, handle, true)
    }

    fn mirror_ex(
        &self,
        index: u32,
        handle: u64,
        for_draw: bool,
    ) -> Option<(View, Prepared, u64)> {
        if index >= self.count {
            // Diagnostic (NVIDIA heap cap): the highest title slot past the
            // host heap seen so far.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "title slot past the host heap"
                );
            }
            return None;
        }
        if for_draw
            && let Some(slot) = self.tabled.get(index as usize)
        {
            slot.store(frame_stamp(), std::sync::atomic::Ordering::Relaxed);
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        // Lock-free fast path (`fast_record=1`): a slot already made from this
        // exact record (and with its texture resource in place if it is a
        // texture) needs neither slot nor `kept` locks.
        if tag == VIEW_TAG
            && key != 0
            && fast_record()
            && self.made_fast[index as usize].load(std::sync::atomic::Ordering::Acquire) == key
            && let Some(view) = view_at(i, generation)
        {
            #[cfg(feature = "diagnostics")]
            if crate::live::diag_timers() {
                MIRROR_FAST.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            #[cfg(not(feature = "diagnostics"))]
            MIRROR_FAST.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Some((view, Prepared::None, key));
        }
        // Task G (`list_views=1`): reuse an already-created CPU staging buffer
        // descriptor for `key` on this thread via `CopyDescriptorsSimple`,
        // skipping `view_at`, `prepare`, `shadow::find`/`exact`, and
        // `CreateShaderResourceView`/`CreateUnorderedAccessView`.
        if tag == VIEW_TAG && key != 0 && !self.sampler && list_views_on() {
            if let Some((src_cpu, cached)) = draw_view_cache_get(key) {
                let _guard = self.slot_lock(index);
                // SAFETY: the handle is a descriptor slot in title memory.
                if unsafe { (handle as *const [u32; 3]).read_unaligned() } != [tag, i, generation] {
                    drop(_guard);
                    return self.mirror_ex(index, handle, for_draw);
                }
                if self.made_load(index) == key {
                    let fast = self.made_fast[index as usize].load(std::sync::atomic::Ordering::Acquire);
                    return Some((cached.view, cached.prepared, if fast == key { key } else { 0 }));
                }
                self.made_fast_set(index, 0);
                self.write_stride(index, cached.stride);
                self.note_address(index, Some(&cached.view));
                self.made[index as usize].store(key, std::sync::atomic::Ordering::Release);
                if let Some(h) = host() {
                    // SAFETY: `self.cpu(index)` is in our shader-visible heap;
                    // `src_cpu` is in this thread's non-shader-visible staging heap.
                    unsafe {
                        h.device.CopyDescriptorsSimple(
                            1,
                            self.cpu(index),
                            src_cpu,
                            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        );
                    }
                }
                self.set_mark(index, cached.mark);
                #[cfg(feature = "diagnostics")]
                let skip_viewed = for_draw && crate::live::skip_draw_viewed();
                #[cfg(not(feature = "diagnostics"))]
                let skip_viewed = false;
                if !skip_viewed {
                    self.viewed.set_seen(index, cached.seen);
                }
                self.keep(index, cached.kept);
                self.made_fast_set(index, key);
                LIST_VIEWS_STATS[if for_draw { 0 } else { 2 }]
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Some((cached.view, cached.prepared, key));
            }
            LIST_VIEWS_STATS[if for_draw { 1 } else { 3 }]
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        let dt = crate::live::diag_timers();
        #[cfg(feature = "diagnostics")]
        let timed = for_draw && dt;
        #[cfg(feature = "diagnostics")]
        let timed_sync = !for_draw && dt;
        #[cfg(feature = "diagnostics")]
        let t_va = timed.then(std::time::Instant::now);
        #[cfg(feature = "diagnostics")]
        let t_va_sync = timed_sync.then(std::time::Instant::now);
        let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        #[cfg(feature = "diagnostics")]
        if let Some(t) = t_va_sync {
            crate::copystat::add_stale_sub_ns(0, t.elapsed().as_nanos() as u64);
        }
        #[cfg(feature = "diagnostics")]
        if let Some(t) = t_va {
            MIRROR_SUB_NS[0].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        // Lock-free up-to-date check before preparing or taking the slot lock.
        if let Some(ref view) = view {
            if self.made_load(index) == key
                && !(for_draw && is_texture(view) && !self.kept_is_some(index))
            {
                #[cfg(feature = "diagnostics")]
                if timed {
                    MIRROR_MISS[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                let fast = self.made_fast[index as usize].load(std::sync::atomic::Ordering::Acquire);
                return Some((view.clone(), Prepared::None, if fast == key { key } else { 0 }));
            }
        } else {
            #[cfg(feature = "diagnostics")]
            if timed {
                MIRROR_MISS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            if self.made_load(index) == 0 {
                return None;
            }
            let _guard = self.slot_lock(index);
            if self.made_load(index) != 0 {
                self.made_fast_set(index, 0);
                self.made[index as usize].store(0, std::sync::atomic::Ordering::Release);
                self.make_null(index);
                self.note_address(index, None);
            }
            return None;
        }
        let view = view.unwrap();
        // Shaders index the heap itself (`crate::bindless`): buffer views
        // are made when written. Placed textures not yet in VRAM stay deferred
        // until read (`later = true`), but if a host texture for that memory
        // ALREADY exists in VRAM, bind it immediately so rewritten heap slots
        // never flash pitch-black for 1-2 frames.
        #[cfg(feature = "diagnostics")]
        let t_hp_sync = timed_sync.then(std::time::Instant::now);
        let already_made = !for_draw && is_placed_texture(&view) && has_made_placed_texture(&view);
        let later = !for_draw && is_placed_texture(&view) && !already_made;
        #[cfg(feature = "diagnostics")]
        if let Some(t) = t_hp_sync {
            crate::copystat::add_stale_sub_ns(1, t.elapsed().as_nanos() as u64);
            let kind = if later {
                2 // placed_later
            } else if already_made {
                3 // placed_made
            } else if is_texture(&view) {
                4 // committed tex
            } else if matches!(view, View::Constant(..)) {
                5 // buf_const
            } else {
                6 // buf_other
            };
            crate::copystat::note_stale_kind(kind, 1);
        }
        if already_made {
            SHOW_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        // Prepare what the view needs (texture or buffer host copy) ONCE,
        // outside the slot lock, and keep the Arc alive through `make_marked`,
        // `viewed.set_seen`, and the caller's `readable` (no double `exact()`
        // arena alloc/free, no double slot lock).
        #[cfg(feature = "diagnostics")]
        let t_prep = timed.then(std::time::Instant::now);
        #[cfg(feature = "diagnostics")]
        let t_prep_sync = timed_sync.then(std::time::Instant::now);
        let prepared = if !later {
            prepare(&view, for_draw)
        } else {
            Prepared::None
        };
        #[cfg(feature = "diagnostics")]
        if let Some(t) = t_prep_sync {
            crate::copystat::add_stale_sub_ns(2, t.elapsed().as_nanos() as u64);
        }
        if let Prepared::Texture(_, copy) = &prepared {
            if already_made {
                if stamp_rebound_on() {
                    // Ensure `bindless::uploads` sees `used_recently() == true` and
                    // checks `staging.maybe_changed()` on this frame if console memory
                    // at this placed texture's address was overwritten with a new asset.
                    copy.stamp();
                    SHOW_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            } else if stamp_new_tex_on()
                && copy.title_written()
                && !copy.host_written.load(std::sync::atomic::Ordering::Relaxed)
                && !copy.uploaded.load(std::sync::atomic::Ordering::Relaxed)
            {
                // Stamp brand-new / un-uploaded title-written textures
                // (even when `show_after` is off) so `bindless::uploads` uploads
                // them before the submission runs instead of exposing recycled
                // placement-heap bytes.
                copy.stamp();
            }
        }
        #[cfg(feature = "diagnostics")]
        if let Some(t) = t_prep {
            MIRROR_SUB_NS[1].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        let _guard = self.slot_lock(index);
        if !later {
            // The title may have written another record there meanwhile (and
            // another thread made it): that one is the slot's.
            // SAFETY: as above.
            if unsafe { (handle as *const [u32; 3]).read_unaligned() } != [tag, i, generation] {
                drop(_guard);
                return self.mirror_ex(index, handle, for_draw);
            }
        }
        // A placed texture's view left null below is made when a draw reads
        // the slot through a table; until then the slot is not made again
        // (heap syncs revisit it at every submission).
        let prev_key = self.made_load(index);
        let lazy = for_draw && is_texture(&view) && !self.kept_is_some(index);
        if prev_key == key && !lazy {
            #[cfg(feature = "diagnostics")]
            if timed {
                MIRROR_MISS[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            let fast = self.made_fast[index as usize].load(std::sync::atomic::Ordering::Acquire);
            return Some((view, prepared, if fast == key { key } else { 0 }));
        }
        let hold_neutral =
            !later && !self.sampler && show_after() && needs_upload_prepared(&view, &prepared);
        #[cfg(feature = "diagnostics")]
        if timed {
            if prev_key != key {
                MIRROR_MISS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else if lazy {
                MIRROR_MISS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            if hold_neutral {
                MIRROR_MISS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        // Clear `made_fast` before modifying descriptor/kept so a lock-free
        // reader never observes `key` before the new view & resource land.
        self.made_fast_set(index, 0);
        self.set_stride(index, Some(&view));
        self.note_address(index, Some(&view));
        if later {
            // Made once a shader reads it (`crate::shadow::take_reads`).
            crate::shadow::forget_read(index);
        }
        self.made[index as usize].store(key, std::sync::atomic::Ordering::Release);
        #[cfg(feature = "diagnostics")]
        let t_make = timed.then(std::time::Instant::now);
        #[cfg(feature = "diagnostics")]
        let t_make_sync = timed_sync.then(std::time::Instant::now);
        let (kept, mark) = if later || hold_neutral {
            (None, None)
        } else if !self.sampler
            && list_views_on()
            && matches!(prepared, Prepared::Buffer(..))
        {
            // Create the buffer descriptor in this thread's non-shader-visible
            // staging heap first, then copy it into the shader-visible slot so
            // subsequent draws/tables reusing `key` hit `CopyDescriptorsSimple`.
            if let Some((slot_idx, stage_cpu)) = draw_view_cache_alloc() {
                let (k, m) = make_marked_prepared(&view, &prepared, stage_cpu);
                if let Some(ref kept_inner) = k {
                    if let Some(h) = host() {
                        // SAFETY: `stage_cpu` is non-shader-visible, `self.cpu(index)` is valid.
                        unsafe {
                            h.device.CopyDescriptorsSimple(
                                1,
                                self.cpu(index),
                                stage_cpu,
                                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            );
                        }
                    }
                    let stride = view_stride(&view) | view_kind(&view);
                    let seen = seen_from_prepared(&view, &prepared, true);
                    draw_view_cache_insert(
                        key,
                        CachedDrawView {
                            slot: slot_idx,
                            view: view.clone(),
                            prepared: prepared.clone(),
                            kept: kept_inner.clone(),
                            mark: m,
                            stride,
                            seen,
                        },
                    );
                }
                (k, m)
            } else {
                make_marked_prepared(&view, &prepared, self.cpu(index))
            }
        } else {
            make_marked_prepared(&view, &prepared, self.cpu(index))
        };
        self.set_mark(index, mark);
        if kept.is_none() && !self.sampler {
            #[cfg(feature = "diagnostics")]
            if timed && !later && !hold_neutral {
                MIRROR_MISS[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            if show_after() && (later || hold_neutral) {
                neutral_for(&view, self.cpu(index));
            } else {
                null_for(&view, self.cpu(index));
            }
        }
        #[cfg(feature = "diagnostics")]
        if let Some(t) = t_make {
            MIRROR_SUB_NS[2].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        if let Some(t) = t_make_sync {
            crate::copystat::add_stale_sub_ns(3, t.elapsed().as_nanos() as u64);
        }
        let kept_ok = kept.is_some();
        #[cfg(feature = "diagnostics")]
        let t_viewed = timed.then(std::time::Instant::now);
        #[cfg(feature = "diagnostics")]
        let t_viewed_sync = timed_sync.then(std::time::Instant::now);
        if !self.sampler {
            #[cfg(feature = "diagnostics")]
            let skip_viewed =
                for_draw && matches!(prepared, Prepared::Buffer(..)) && crate::live::skip_draw_viewed();
            #[cfg(not(feature = "diagnostics"))]
            let skip_viewed = false;
            if !skip_viewed {
                // Register `hold_neutral` as made in `viewed` so `bindless::uploads`
                // uploads it on the next submission, then `flush_shown` flips it.
                let seen = seen_from_prepared(&view, &prepared, kept_ok || hold_neutral);
                self.viewed.set_seen(index, seen);
            }
        }
        #[cfg(feature = "diagnostics")]
        if let Some(t) = t_viewed {
            MIRROR_SUB_NS[3].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        if let Some(t) = t_viewed_sync {
            crate::copystat::add_stale_sub_ns(4, t.elapsed().as_nanos() as u64);
        }
        let kept_res = kept.flatten();
        let has_kept = kept_res.is_some();
        #[cfg(feature = "diagnostics")]
        let t_keep = timed.then(std::time::Instant::now);
        #[cfg(feature = "diagnostics")]
        let t_keep_sync = timed_sync.then(std::time::Instant::now);
        self.keep(index, kept_res);
        #[cfg(feature = "diagnostics")]
        if let Some(t) = t_keep {
            MIRROR_SUB_NS[4].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        if let Some(t) = t_keep_sync {
            crate::copystat::add_stale_sub_ns(5, t.elapsed().as_nanos() as u64);
        }
        let published = if !later && !hold_neutral && (self.sampler || !is_texture(&view) || has_kept)
        {
            self.made_fast_set(index, key);
            key
        } else {
            0
        };
        if hold_neutral {
            SHOW_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut pending = self.pending_show.lock().unwrap_or_else(|e| e.into_inner());
            pending.push((index, handle, key));
        }
        Some((view, prepared, published))
    }

    /// After a submission finishes: flips any slot held on neutral by
    /// `show_after` whose texture has now been uploaded into its real SRV.
    pub(crate) fn flush_shown(&self) {
        let items: Vec<(u32, u64, u64)> = {
            let mut pending = self.pending_show.lock().unwrap_or_else(|e| e.into_inner());
            if pending.is_empty() {
                return;
            }
            std::mem::take(&mut *pending)
        };
        let mut still = Vec::new();
        for (index, handle, key) in items {
            let cur_key = self.made_load(index);
            if cur_key != key {
                continue;
            }
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                continue;
            };
            if show_after() && needs_upload(&view) {
                still.push((index, handle, key));
                continue;
            }
            self.mirror(index, handle, true);
            SHOW_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if !still.is_empty() {
            self.pending_show
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend(still);
        }
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        let key = self.made.get(index as usize)?.load(std::sync::atomic::Ordering::Acquire);
        // A view the host could not make leaves a null view, its record
        // noted all the same; it keeps no resource.
        let kept = self.kept_is_some(index);
        if key == 0 || (!kept && !self.sampler) {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }

    /// Slots viewing one of the host textures `textures` (raw pointers),
    /// which are given up: each gets a null view of its kind and holds the
    /// texture no more (retired until the running submission has run), its
    /// record stays noted so heap syncs leave it, and the next draw reading
    /// it through a table or shader reading it through the heap (its read
    /// mark, cleared) makes it again.
    /// The slots are found by a walk of the heap, once per pass that gives
    /// textures up: a map of each texture's slots, kept at every slot the
    /// title rewrote, cost ~25 us a slot (a texture viewed in thousands of
    /// slots had its list searched each time; 62,000 slots a frame, run
    /// evict3).
    pub(crate) fn evict(&self, textures: &std::collections::HashSet<usize>) {
        let total = self.count + self.dynamic;
        let mut slots = Vec::new();
        for (pi, piece) in self.kept.iter().enumerate() {
            let base = (pi as u32) * KEPT_PIECE;
            let kept = piece.lock().unwrap_or_else(|e| e.into_inner());
            for (off, entry) in kept.iter().enumerate() {
                let index = base + off as u32;
                if index >= total {
                    break;
                }
                if entry.as_ref().is_some_and(|k| {
                    k.1.is_none()
                        && textures.contains(&(windows::core::Interface::as_raw(&k.0) as usize))
                }) {
                    slots.push(index);
                }
            }
        }
        if slots.is_empty() {
            return;
        }
        EVICT_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        for index in slots {
            let _guard = self.slot_lock(index);
            self.made_fast_set(index, 0);
            let key = self.made_load(index);
            let view = (key != 0).then(|| view_at(key as u32, (key >> 32) as u32)).flatten();
            match &view {
                Some(v) => null_for(v, self.cpu(index)),
                None => null_view(self.cpu(index)),
            }
            self.keep(index, None);
            if index < self.count {
                self.viewed.set(index, view.as_ref(), false);
                crate::shadow::forget_read(index);
            }
        }
    }

    /// The host textures (raw pointers) slots `slots` view.
    pub(crate) fn textures_at(&self, slots: &[u32]) -> Vec<usize> {
        let mut out = Vec::new();
        for &i in slots {
            if let Some((kept, at)) = self.kept_piece(i)
                && let Some(k) = kept[at].as_ref().filter(|k| k.1.is_none())
            {
                out.push(windows::core::Interface::as_raw(&k.0) as usize);
            }
        }
        out
    }

    /// The view of slot `index` if it is a placed texture's left without a
    /// host view (made when read).
    pub(crate) fn unmade_placed(&self, index: u32) -> Option<View> {
        let key = self.made.get(index as usize)?.load(std::sync::atomic::Ordering::Acquire);
        let view = (key != 0).then(|| view_at(key as u32, (key >> 32) as u32)).flatten()?;
        let kept = self.kept_is_some(index);
        (is_placed_texture(&view) && !kept).then_some(view)
    }

    /// A shader read slot `index` through the heap: the texture it views
    /// was used now.
    pub(crate) fn stamp_read(&self, index: u32) {
        let key = self.made_load(index);
        let Some(view) = (key != 0).then(|| view_at(key as u32, (key >> 32) as u32)).flatten() else {
            return;
        };
        let view = placed_texture(&view).unwrap_or(view);
        if let View::Shader(r, _) = view
            && let Some(t) = crate::resource::made_copy(r as crate::object::This)
        {
            t.stamp();
        }
    }

    /// Whether slot `index` was made from a record (tests).
    #[cfg(test)]
    pub(crate) fn made(&self, index: u32) -> bool {
        self.made_load(index) != 0
    }

    /// Whether slot `index` holds a host view of a resource (tests).
    #[cfg(test)]
    pub(crate) fn kept(&self, index: u32) -> bool {
        self.kept_is_some(index)
    }
}

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A view description from its words, with the format as the host has it.
fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// The byte stride of a buffer view (its element size, at least 1), 0 for
/// other views: what the view-stride table holds for it.
fn view_stride(view: &View) -> u32 {
    let (unordered, words): (bool, &[u32; 10]) = match view {
        // Read as raw buffers (`make`).
        View::Constant(..) => return 4,
        View::Shader(_, Some(desc)) => (false, desc),
        View::Unordered(_, _, Some(desc)) => (true, desc),
        View::Placed(unordered, resource, desc) if resource[0] == 1 => {
            match desc[..10].try_into() {
                Ok(words) => (*unordered, words),
                Err(_) => return 0,
            }
        }
        _ => return 0,
    };
    // The view dimension: buffer (1) for shader and unordered views alike.
    if words[1] != 1 {
        return 0;
    }
    let element = if unordered {
        let desc = uav_desc(words);
        // SAFETY: a buffer view's union member.
        let buffer = unsafe { desc.Anonymous.Buffer };
        if buffer.StructureByteStride > 0 {
            u64::from(buffer.StructureByteStride)
        } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
            4
        } else {
            crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
        }
    } else {
        element_size(&srv_desc(words))
    };
    // Nonzero: shaders taking views at computed indices read the null buffer
    // view where the table holds 0 (`victory_shader::emit`).
    element.max(1) as u32
}

/// The view-stride table's format-kind bits of a buffer view: a typed view
/// (no structure stride, not raw) of an integer format gets
/// `VIEW_INTEGER`, a signed one also `VIEW_SIGNED`; anything else none.
/// Translated shaders pass 16-bit typed data of such views as bits, not as
/// halves (`victory_shader::emit`, "d16").
fn view_kind(view: &View) -> u32 {
    use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    let (unordered, words): (bool, &[u32; 10]) = match view {
        View::Shader(_, Some(desc)) => (false, desc),
        View::Unordered(_, _, Some(desc)) => (true, desc),
        View::Placed(unordered, resource, desc) if resource[0] == 1 => match desc[..10].try_into() {
            Ok(words) => (*unordered, words),
            Err(_) => return 0,
        },
        _ => return 0,
    };
    // Buffer views only (dimension 1); a structured or raw one is no typed view.
    let (format, typed) = if unordered {
        let desc = uav_desc(words);
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        (desc.Format.0 as u32, b.StructureByteStride == 0 && b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 == 0)
    } else {
        let desc = srv_desc(words);
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        (desc.Format.0 as u32, b.StructureByteStride == 0 && b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 == 0)
    };
    match (words[1] == 1 && typed).then(|| integer_format(format)).flatten() {
        Some(true) => VIEW_INTEGER | VIEW_SIGNED,
        Some(false) => VIEW_INTEGER,
        None => 0,
    }
}

/// Whether a DXGI format is an integer one, and if so whether signed:
/// `Some(false)` for `UINT`, `Some(true)` for `SINT`, `None` otherwise.
fn integer_format(format: u32) -> Option<bool> {
    match format {
        3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => Some(false),
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => Some(true),
        _ => None,
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// Writes slot `index`'s words into the view addresses at `data`, 16 bytes
/// a slot: a buffer view's title address (dword 0 low, dword 1 bits 0-15
/// high), a texture view's size fields ([`texture_words`]), zeros for
/// anything else.
fn write_address(data: usize, index: usize, view: Option<&View>) {
    let address = view.and_then(buffer_range).map_or(0, |(a, _)| a);
    let words = match view.and_then(texture_words) {
        Some(words) => words,
        None => [address as u32, (address >> 32) as u32 & 0xFFFF, 0, 0],
    };
    // SAFETY: the mapped view addresses hold 16 bytes per title slot.
    unsafe { ((data + 16 * index) as *mut [u32; 4]).write_unaligned(words) };
}

/// A texture view's console image descriptor dwords 0-3 as far as its size
/// goes: width - 1 and height - 1 of the resource's level 0 (dword 1 bits
/// 30-31, dword 2 bits 0-13 and 14-29), dword 3 an identity swizzle, the
/// view's first and last level (bits 12-15, 16-19) and the image type (bits
/// 28-31). `None` for buffers and samplers.
// shortcut: the address, format and tiling fields read 0 (no translated
// shader reads them: the shader refuses such reads where it can tell),
// and the swizzle is the identity whatever the view's component mapping.
fn texture_words(view: &View) -> Option<[u32; 4]> {
    let (resource, desc, unordered) = match view {
        View::Shader(r, desc) => (crate::resource::texture_desc(*r as crate::object::This)?, *desc, false),
        View::Unordered(r, _, desc) => (crate::resource::texture_desc(*r as crate::object::This)?, *desc, true),
        View::Placed(unordered, resource, desc) if resource[0] != 1 => {
            (*resource, desc[..10].try_into().ok(), *unordered)
        }
        _ => return None,
    };
    Some(image_words(&resource, desc.as_ref(), unordered))
}

/// [`texture_words`] of a texture of resource description `resource` (as
/// words) through a view of description `desc` (none: the resource's own).
fn image_words(resource: &[u32; 14], desc: Option<&[u32; 10]>, unordered: bool) -> [u32; 4] {
    let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
    let height = resource[6];
    let (depth, mips) = (resource[7] & 0xFFFF, resource[7] >> 16);
    let (samples, dimension) = (resource[9], resource[0]);
    // Mip count 0: the whole chain.
    let deepest = if dimension == 4 { depth } else { 1 };
    let chain = 64 - (width.max(u64::from(height)).max(u64::from(deepest)) | 1).leading_zeros();
    let mips = if mips == 0 { chain } else { mips };
    // Image types: 8 1D, 9 2D, 10 3D, 11 cube, 12 1D array, 13 2D array,
    // 14 2D MSAA, 15 2D MSAA array.
    let (ty, first, count) = match desc {
        // Shader and unordered view dimensions number alike up to 3D (8).
        Some(d) => {
            let ty = [0, 0, 8, 12, 9, 13, 14, 15, 10, 11, 11].get(d[1] as usize).copied().unwrap_or(0);
            match (unordered, d[1]) {
                (_, 6 | 7) => (ty, 0, 1),
                (true, _) => (ty, d[4], 1),
                (false, _) => (ty, d[4], if d[5] == u32::MAX { mips.saturating_sub(d[4]) } else { d[5] }),
            }
        }
        None => {
            let array = depth > 1;
            let ty = match dimension {
                2 if array => 12,
                2 => 8,
                3 if samples > 1 => 14 + u32::from(array),
                3 => 9 + 4 * u32::from(array),
                _ => 10,
            };
            (ty, 0, if unordered { 1 } else { mips })
        }
    };
    let (w, h) = (width.saturating_sub(1) as u32, height.saturating_sub(1));
    let last = first + count.max(1) - 1;
    [
        0,
        (w & 3) << 30,
        (w >> 2 & 0x3FFF) | (h & 0xFFFF) << 14,
        0xFAC | (first & 0xF) << 12 | (last & 0xF) << 16 | ty << 28,
    ]
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The host copy a buffer view's bytes are in (the one its host view
/// reads, [`crate::shadow::for_view`]) and the view's title range.
pub(crate) fn view_copy(view: &View) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    let (address, len) = buffer_range(view)?;
    let (shadow, _) = crate::shadow::for_view(address, len, u64::from(view_stride(view)))?;
    Some((shadow, address, len))
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32)?.0
    };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The host resource a slot made by [`make`] views, if any, and the view's
/// own copy of title memory ([`crate::shadow::for_view`]): the slot holds
/// it, so that draws reading the view find and refresh that copy.
type Kept = Option<(ID3D12Resource, Option<std::sync::Arc<crate::shadow::Shadow>>)>;

/// Buffer views refused so far (diagnostics: the first are logged).
#[cfg(feature = "diagnostics")]
static REFUSED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Pre-resolved host backing resource for a [`View`], created once in
/// [`prepare`] outside the slot lock and reused across [`make_marked_prepared`],
/// `Viewed::set_seen`, and `draw::readable_prepared`.
static MIRROR_SHORT_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn take_mirror_short_hits() -> u64 {
    MIRROR_SHORT_HITS.swap(0, std::sync::atomic::Ordering::Relaxed)
}

/// Task G (`list_views=1`, default OFF): per-thread CPU staging descriptor
/// cache (`CopyDescriptorsSimple`) for buffer views + `readable_seen` reuse.
pub(crate) fn list_views_on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::list_views()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_LIST_VIEWS").is_some_and(|v| v == "1"))
    }
}

pub(crate) fn sync_pool_on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::sync_pool()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_POOL").is_some_and(|v| v == "1"))
    }
}

static EVICT_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// `[0]` draw cache hits, `[1]` draw cache misses,
/// `[2]` sync cache hits, `[3]` sync cache misses,
/// `[4]` draw `readable_seen` skips on `mirror_for_draw`.
static LIST_VIEWS_STATS: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

pub(crate) fn note_list_views_readable_skip() {
    LIST_VIEWS_STATS[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(feature = "diagnostics")]
pub(crate) fn take_list_views_stats() -> [u64; 5] {
    std::array::from_fn(|i| LIST_VIEWS_STATS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

#[derive(Clone)]
struct CachedDrawView {
    slot: u32,
    view: View,
    prepared: Prepared,
    kept: Kept,
    mark: Option<(u32, u32)>,
    stride: u32,
    seen: Option<crate::bindless::Seen>,
}

struct DrawViewCache {
    stamp: (u16, u64, u64),
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
    next: u32,
    map: std::collections::HashMap<u64, CachedDrawView>,
}

impl DrawViewCache {
    const SLOTS: u32 = 8192;

    fn current_stamp() -> (u16, u64, u64) {
        (
            frame_stamp(),
            EVICT_GEN.load(std::sync::atomic::Ordering::Acquire),
            crate::shadow::table_generation(),
        )
    }

    fn new() -> Option<Self> {
        let h = host()?;
        // SAFETY: plain non-shader-visible CPU descriptor heap creation.
        unsafe {
            let heap: ID3D12DescriptorHeap = h
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: Self::SLOTS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
                .ok()?;
            let step = h
                .device
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                as usize;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            Some(Self {
                stamp: Self::current_stamp(),
                _heap: heap,
                start,
                step,
                next: 0,
                map: std::collections::HashMap::with_capacity(512),
            })
        }
    }

    #[inline]
    fn cpu(&self, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.start + (slot as usize) * self.step,
        }
    }

    fn ensure_fresh(&mut self) {
        let now = Self::current_stamp();
        if self.stamp != now {
            self.map.clear();
            self.next = 0;
            self.stamp = now;
        }
    }
}

thread_local! {
    static DRAW_VIEW_CACHE: std::cell::RefCell<Option<DrawViewCache>> =
        const { std::cell::RefCell::new(None) };
}

fn draw_view_cache_get(key: u64) -> Option<(D3D12_CPU_DESCRIPTOR_HANDLE, CachedDrawView)> {
    DRAW_VIEW_CACHE.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let cache = borrow.as_mut()?;
        cache.ensure_fresh();
        let entry = cache.map.get(&key)?;
        Some((cache.cpu(entry.slot), entry.clone()))
    })
}

fn draw_view_cache_alloc() -> Option<(u32, D3D12_CPU_DESCRIPTOR_HANDLE)> {
    DRAW_VIEW_CACHE.with(|cell| {
        let mut borrow = cell.borrow_mut();
        if borrow.is_none() {
            *borrow = DrawViewCache::new();
        }
        let cache = borrow.as_mut()?;
        cache.ensure_fresh();
        if cache.next >= DrawViewCache::SLOTS {
            cache.map.clear();
            cache.next = 0;
        }
        let slot = cache.next;
        cache.next += 1;
        Some((slot, cache.cpu(slot)))
    })
}

fn draw_view_cache_insert(key: u64, entry: CachedDrawView) {
    DRAW_VIEW_CACHE.with(|cell| {
        if let Some(cache) = cell.borrow_mut().as_mut() {
            cache.map.insert(key, entry);
        }
    });
}

#[derive(Clone)]
pub(crate) enum Prepared {
    None,
    /// Resolved buffer copy: `(shadow, own_exact, title_start, len)`.
    Buffer(std::sync::Arc<crate::shadow::Shadow>, bool, u64, u64),
    /// Resolved texture copy: `(title_resource, host_copy)`.
    Texture(usize, std::sync::Arc<crate::resource::HostTexture>),
}

fn buffer_srv_from_shadow(
    shadow: &std::sync::Arc<crate::shadow::Shadow>,
    own: bool,
    start: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<Kept> {
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    if element == 0 {
        return None;
    }
    buffer.FirstElement = shadow.offset(start) / element;
    let (first, count) = (buffer.FirstElement, buffer.NumElements);
    if !within(shadow.buffer_width(), first, count, element) {
        #[cfg(feature = "diagnostics")]
        if REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 200 {
            tracing::info!(
                start = format_args!("{start:#x}"),
                first,
                count,
                element,
                "refused buffer view: empty or past its copy"
            );
        }
        once!(first, count, element, "buffer view empty or past its host copy");
        return None;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateShaderResourceView(&shadow.buffer, Some(&desc), at)
    };
    Some(Some((shadow.buffer.clone(), own.then(|| shadow.clone()))))
}

fn buffer_uav_from_shadow(
    shadow: &std::sync::Arc<crate::shadow::Shadow>,
    own: bool,
    start: u64,
    mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<Kept> {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    if element == 0 {
        return None;
    }
    if !shadow.uav_ok() {
        once!("unordered access to a buffer whose host copy shaders cannot write");
        return None;
    }
    buffer.FirstElement = shadow.offset(start) / element;
    buffer.CounterOffsetInBytes = 0;
    let (first, count) = (buffer.FirstElement, buffer.NumElements);
    if !within(shadow.buffer_width(), first, count, element) {
        once!(first, count, element, "unordered buffer view empty or past its host copy");
        return None;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), at)
    };
    MARK.with(|m| m.set(shadow.mark_entry(start)));
    Some(Some((shadow.buffer.clone(), own.then(|| shadow.clone()))))
}

fn buffer_srv(
    address: u64,
    len: u64,
    desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<Kept> {
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if element == 0 {
        once!(len, "buffer view of elements without a size");
        return None;
    }
    // The copy its own bytes are in, its first element counted from there.
    let start = address + buffer.FirstElement * element;
    let Some((shadow, own)) =
        crate::shadow::for_view(start, u64::from(buffer.NumElements) * element, element)
    else {
        #[cfg(feature = "diagnostics")]
        if REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 200 {
            tracing::info!(start = format_args!("{start:#x}"), len, element, count = buffer.NumElements, "refused buffer view: no host copy");
        }
        return None;
    };
    buffer_srv_from_shadow(&shadow, own, start, desc, at)
}

fn within(width: u64, first: u64, count: u32, element: u64) -> bool {
    count > 0 && first.saturating_add(u64::from(count)).saturating_mul(element) <= width
}

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; false if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
fn buffer_uav(
    address: u64,
    len: u64,
    desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<Kept> {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    if element == 0 {
        once!(len, "unordered buffer view of elements without a size");
        return None;
    }
    let start = address + buffer.FirstElement * element;
    let (shadow, own) = crate::shadow::for_view(start, u64::from(buffer.NumElements) * element, element)?;
    buffer_uav_from_shadow(&shadow, own, start, desc, at)
}

thread_local! {
    /// The view-mark entry of the unordered buffer view [`make`] last made
    /// on this thread ([`make_marked`]).
    static MARK: std::cell::Cell<Option<(u32, u32)>> = const { std::cell::Cell::new(None) };
}

/// [`make`], and the view-mark entry of the view if it is an unordered
/// buffer view whose writes shaders mark (`victory_shader::emit`, "Write
/// marks").
fn make_marked(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> (Option<Kept>, Option<(u32, u32)>) {
    MARK.with(|m| m.set(None));
    let kept = make(view, at);
    (kept, MARK.with(std::cell::Cell::take))
}

fn make_marked_prepared(
    view: &View,
    prepared: &Prepared,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> (Option<Kept>, Option<(u32, u32)>) {
    MARK.with(|m| m.set(None));
    let kept = make_prepared(view, prepared, at);
    (kept, MARK.with(std::cell::Cell::take))
}

/// Cached-desc version of [`fits`] (avoids `ID3D12Resource::GetDesc()` COM call).
fn fits_cached(
    desc_flags: u32,
    own: u32,
    castable: &[u32],
    mut format: Option<&mut DXGI_FORMAT>,
    unordered: bool,
) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    let allowed = if unordered {
        desc_flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32 != 0
    } else {
        desc_flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 as u32 == 0
    };
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        once!(
            unordered,
            format = own,
            flags = desc_flags,
            "view the host does not allow"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = family(own) == own && family(own + 1) == own;
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    if view == 0 {
        return !typeless;
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has (converted, not cast).
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = DXGI_FORMAT(own as i32);
        }
        return true;
    }
    let cast = castable.contains(&view);
    if family(view) != family(own) && !cast {
        once!(view, own, "view format of another family");
        return false;
    }
    if cast && family(view) != family(own) && unordered && !typed_store(view) {
        once!(view, own, "an unordered view in a format the host cannot store");
        return false;
    }
    if let Some(format) = format
        && !typeless
        && !cast
    {
        *format = DXGI_FORMAT(own as i32);
    }
    true
}

/// Whether a view without a description of `resource` (a title texture)
/// may take its host texture's defaults: not when the host texture has
/// another format than the title's (typeless, or shared with a title
/// texture of another format of the same memory).
/// shortcut: such views are null; spell the description out (dimension,
/// mips) if the title makes them.
fn default_view(resource: crate::object::This) -> bool {
    let other = crate::resource::view_format(resource);
    if other.is_some() {
        once!(format = other, "a view without a description of a texture whose host texture has another format");
    }
    other.is_none()
}

/// Whether the host stores to typed unordered views of `format`.
fn typed_store(format: u32) -> bool {
    static KNOWN: Mutex<Vec<(u32, bool)>> = Mutex::new(Vec::new());
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, ok)) = known.iter().find(|(f, _)| *f == format) {
        return ok;
    }
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: DXGI_FORMAT(format as i32),
        ..Default::default()
    };
    let ok = host().is_some_and(|h| {
        // SAFETY: a plain query into a struct of its size.
        unsafe {
            h.device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                size_of_val(&support) as u32,
            )
        }
        .is_ok()
            && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
    });
    known.push((format, ok));
    ok
}

/// Makes the host descriptor for `view` at `at` (in any host view heap):
/// the host resource it views, if it can.
pub(crate) fn make_view(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<ID3D12Resource> {
    make(view, at).flatten().map(|k| k.0)
}

/// Shifts and clamps a guest mip window `(most_detailed, mip_levels)` to account
/// for `drop` omitted top mips on a host texture with `host_mips` surviving levels.
fn adjust_mips(most_detailed: &mut u32, mip_levels: &mut u32, drop: u32, host_mips: u32) {
    if drop == 0 || host_mips == 0 {
        return;
    }
    let old_most = *most_detailed;
    if old_most >= drop {
        let shifted = old_most - drop;
        if shifted >= host_mips {
            *most_detailed = host_mips - 1;
            if *mip_levels != u32::MAX {
                *mip_levels = 1;
            }
            return;
        }
        *most_detailed = shifted;
        if *mip_levels != u32::MAX {
            *mip_levels = (*mip_levels).min(host_mips - shifted).max(1);
        }
        return;
    }
    *most_detailed = 0;
    if *mip_levels != u32::MAX {
        let skipped = drop - old_most;
        *mip_levels = (*mip_levels).saturating_sub(skipped).min(host_mips).max(1);
    }
}

fn adjust_srv_window(
    most_detailed: &mut u32,
    mip_levels: &mut u32,
    min_lod_clamp: &mut f32,
    drop: u32,
    host_mips: u32,
) {
    adjust_mips(most_detailed, mip_levels, drop, host_mips);
    if *min_lod_clamp > 0.0 {
        *min_lod_clamp = (*min_lod_clamp - drop as f32).max(0.0);
    }
}

/// Adjusts an SRV's `MostDetailedMip`, `MipLevels`, and `ResourceMinLODClamp`
/// to map guest mip indices onto a mip-dropped host texture.
///
/// Only the SRV mip window is shifted; shader-side `image_get_resinfo` reports
/// the smaller host dimensions (`width >> drop`, `height >> drop`), and D3D12
/// out-of-bounds `image_load` / `image_load_mip` texel reads return `0` without
/// faulting.
fn adjust_srv_for_dropped_mips(
    desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC,
    drop: u32,
    host_mips: u32,
) {
    if drop == 0 || host_mips == 0 {
        return;
    }
    match desc.ViewDimension {
        D3D12_SRV_DIMENSION_TEXTURE1D => {
            // SAFETY: matching union variant for ViewDimension.
            let tex = unsafe { &mut desc.Anonymous.Texture1D };
            adjust_srv_window(
                &mut tex.MostDetailedMip,
                &mut tex.MipLevels,
                &mut tex.ResourceMinLODClamp,
                drop,
                host_mips,
            );
        }
        D3D12_SRV_DIMENSION_TEXTURE1DARRAY => {
            // SAFETY: matching union variant for ViewDimension.
            let tex = unsafe { &mut desc.Anonymous.Texture1DArray };
            adjust_srv_window(
                &mut tex.MostDetailedMip,
                &mut tex.MipLevels,
                &mut tex.ResourceMinLODClamp,
                drop,
                host_mips,
            );
        }
        D3D12_SRV_DIMENSION_TEXTURE2D => {
            // SAFETY: matching union variant for ViewDimension.
            let tex = unsafe { &mut desc.Anonymous.Texture2D };
            adjust_srv_window(
                &mut tex.MostDetailedMip,
                &mut tex.MipLevels,
                &mut tex.ResourceMinLODClamp,
                drop,
                host_mips,
            );
        }
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
            // SAFETY: matching union variant for ViewDimension.
            let tex = unsafe { &mut desc.Anonymous.Texture2DArray };
            adjust_srv_window(
                &mut tex.MostDetailedMip,
                &mut tex.MipLevels,
                &mut tex.ResourceMinLODClamp,
                drop,
                host_mips,
            );
        }
        D3D12_SRV_DIMENSION_TEXTURE3D => {
            // SAFETY: matching union variant for ViewDimension.
            let tex = unsafe { &mut desc.Anonymous.Texture3D };
            adjust_srv_window(
                &mut tex.MostDetailedMip,
                &mut tex.MipLevels,
                &mut tex.ResourceMinLODClamp,
                drop,
                host_mips,
            );
        }
        D3D12_SRV_DIMENSION_TEXTURECUBE => {
            // SAFETY: matching union variant for ViewDimension.
            let tex = unsafe { &mut desc.Anonymous.TextureCube };
            adjust_srv_window(
                &mut tex.MostDetailedMip,
                &mut tex.MipLevels,
                &mut tex.ResourceMinLODClamp,
                drop,
                host_mips,
            );
        }
        D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
            // SAFETY: matching union variant for ViewDimension.
            let tex = unsafe { &mut desc.Anonymous.TextureCubeArray };
            adjust_srv_window(
                &mut tex.MostDetailedMip,
                &mut tex.MipLevels,
                &mut tex.ResourceMinLODClamp,
                drop,
                host_mips,
            );
        }
        _ => {}
    }
}

fn make_texture_srv(
    device: &ID3D12Device,
    resource: crate::object::This,
    copy: &crate::resource::HostTexture,
    desc: Option<&[u32; 10]>,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<Kept> {
    copy.viewed.store(true, std::sync::atomic::Ordering::Relaxed);
    let texture = &copy.texture;
    let mut desc = desc.map(srv_desc);
    if desc.is_none() && !default_view(resource) {
        return None;
    }
    if !fits_cached(
        copy.desc_flags,
        copy.desc_format,
        &copy.castable,
        desc.as_mut().map(|d| &mut d.Format),
        false,
    ) {
        return None;
    }
    if copy.mip_drop > 0
        && let Some(d) = desc.as_mut()
    {
        adjust_srv_for_dropped_mips(d, u32::from(copy.mip_drop), copy.host_mips());
    }
    // SAFETY: a live texture and a slot of our heap.
    unsafe {
        device.CreateShaderResourceView(texture, desc.as_ref().map(std::ptr::from_ref), at)
    };
    Some(Some((texture.clone(), None)))
}

fn make_texture_uav(
    device: &ID3D12Device,
    resource: crate::object::This,
    copy: &std::sync::Arc<crate::resource::HostTexture>,
    desc: Option<&[u32; 10]>,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<Kept> {
    copy.viewed.store(true, std::sync::atomic::Ordering::Relaxed);
    let texture = &copy.texture;
    // A depth texture's unordered views write its twin.
    if copy.desc_flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 as u32 != 0 {
        return crate::twin::uav(resource, copy, desc, at).map(|twin| Some((twin, None)));
    }
    let mut desc = desc.map(uav_desc);
    if desc.is_none() && !default_view(resource) {
        return None;
    }
    if !fits_cached(
        copy.desc_flags,
        copy.desc_format,
        &copy.castable,
        desc.as_mut().map(|d| &mut d.Format),
        true,
    ) {
        return None;
    }
    // SAFETY: a live texture and a slot of our heap.
    unsafe {
        device.CreateUnorderedAccessView(
            texture,
            None::<&ID3D12Resource>,
            desc.as_ref().map(std::ptr::from_ref),
            at,
        )
    };
    Some(Some((texture.clone(), None)))
}

/// Fast path of [`make`] using the resource already resolved by [`prepare`].
fn make_prepared(
    view: &View,
    prepared: &Prepared,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<Kept> {
    let host = host()?;
    let device = &host.device;
    match (view, prepared) {
        (&View::Constant(address, _), Prepared::Buffer(shadow, own, _, bytes)) => {
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        NumElements: (*bytes / 4) as u32,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            };
            buffer_srv_from_shadow(shadow, *own, address, desc, at)
        }
        (View::Shader(resource, desc), Prepared::Texture(_, copy)) => {
            make_texture_srv(device, *resource as crate::object::This, copy, desc.as_ref(), at)
        }
        (View::Shader(_, Some(desc)), Prepared::Buffer(shadow, own, start, _)) => {
            buffer_srv_from_shadow(shadow, *own, *start, srv_desc(desc), at)
        }
        (View::Unordered(resource, _, desc), Prepared::Texture(_, copy)) => {
            make_texture_uav(device, *resource as crate::object::This, copy, desc.as_ref(), at)
        }
        (View::Unordered(_, _, Some(desc)), Prepared::Buffer(shadow, own, start, _)) => {
            buffer_uav_from_shadow(shadow, *own, *start, uav_desc(desc), at)
        }
        (View::Placed(false, _, desc), Prepared::Texture(r, copy)) => {
            let words: Option<&[u32; 10]> = desc[..10].try_into().ok();
            make_texture_srv(device, *r as crate::object::This, copy, words, at)
        }
        (View::Placed(unordered, _, desc), Prepared::Buffer(shadow, own, start, _)) => {
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            if *unordered {
                buffer_uav_from_shadow(shadow, *own, *start, uav_desc(words), at)
            } else {
                buffer_srv_from_shadow(shadow, *own, *start, srv_desc(words), at)
            }
        }
        _ => make(view, at),
    }
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, or `None` if it cannot.
fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<Kept> {
    let host = host()?;
    let device = &host.device;
    match view {
        &View::Constant(address, size) => {
            // Constant buffers in the title's slots, through the heap itself
            // or a table, are read as raw buffers by translated shaders
            // (`victory_shader::emit`, "Constant buffers in the heap"): the
            // console needs 16-byte alignment, a host constant buffer view
            // 256, which most of the title's do not have on the host.
            let shadow = crate::shadow::find(address, u64::from(size))?;
            let bytes = u64::from(size).min(shadow.left(address));
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        NumElements: (bytes / 4) as u32,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            };
            buffer_srv(address, bytes, desc, at)
        }
        View::Shader(resource, desc) => {
            let resource = *resource as crate::object::This;
            if let Some(copy) = crate::resource::host_copy(resource) {
                make_texture_srv(device, resource, &copy, desc.as_ref(), at)
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), desc)
            {
                buffer_srv(data as u64, len, srv_desc(desc), at)
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some(copy) = crate::resource::host_copy(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => {
                        buffer_uav(data as u64, len, uav_desc(desc), at)
                    }
                    _ => None,
                };
            };
            make_texture_uav(device, resource, &copy, desc.as_ref(), at)
        }
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's layout.
            let desc = unsafe {
                std::ptr::from_ref(words)
                    .cast::<D3D12_SAMPLER_DESC>()
                    .read_unaligned()
            };
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::ConsoleSampler(words) => {
            let desc = crate::sampler::console(words);
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::Placed(unordered, resource, desc) => {
            if let Some(view) = placed_texture(view) {
                return make(&view, at);
            }
            const BUFFER: u32 = 1;
            if resource[0] != BUFFER {
                // shortcut: unordered access to a texture the title placed
                // itself is not mirrored; give it a resource as shader
                // views of such textures get when a dispatch writes one.
                once!(dimension = resource[0], "placed unordered texture view not mirrored");
                return None;
            }
            // The resource description's width, after the alignment.
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            if *unordered {
                buffer_uav(address, len, uav_desc(words), at)
            } else {
                buffer_srv(address, len, srv_desc(words), at)
            }
        }
    }
}

/// Whether `view` is a view of a texture the title placed in memory itself.
fn is_placed_texture(view: &View) -> bool {
    matches!(view, View::Placed(_, resource, _) if resource[0] != 1)
}

/// Exact element byte size of a buffer view (0 if invalid/unknown, unlike
/// [`view_stride`] which clamps to `>= 1`).
fn buffer_element(view: &View) -> u64 {
    let (unordered, words): (bool, &[u32; 10]) = match view {
        View::Shader(_, Some(desc)) => (false, desc),
        View::Unordered(_, _, Some(desc)) => (true, desc),
        View::Placed(unordered, resource, desc) if resource[0] == 1 => {
            match desc[..10].try_into() {
                Ok(words) => (*unordered, words),
                Err(_) => return 0,
            }
        }
        _ => return 0,
    };
    if unordered {
        let desc = uav_desc(words);
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        if b.StructureByteStride > 0 {
            u64::from(b.StructureByteStride)
        } else if b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
            4
        } else {
            crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
        }
    } else {
        element_size(&srv_desc(words))
    }
}

enum CachedBuf {
    Shared(std::sync::Arc<crate::shadow::Shadow>),
    Exact(std::sync::Weak<crate::shadow::Shadow>),
}

struct PrepBufCache {
    generation: u64,
    keep_mode: bool,
    map: std::collections::HashMap<(u64, u64, u64), CachedBuf>,
    order: std::collections::VecDeque<(u64, u64, u64)>,
}

const PREP_BUF_CACHE_MAX: usize = 8192;

thread_local! {
    static PREP_BUF_CACHE: std::cell::RefCell<PrepBufCache> = std::cell::RefCell::new(PrepBufCache {
        generation: u64::MAX,
        keep_mode: false,
        map: std::collections::HashMap::new(),
        order: std::collections::VecDeque::new(),
    });
}

fn prep_buf_lookup(
    address: u64,
    len: u64,
    element: u64,
    for_draw: bool,
) -> Option<(std::sync::Arc<crate::shadow::Shadow>, bool)> {
    let keep = prep_cache_keep_on();
    let cur_gen = if keep {
        crate::shadow::prep_generation()
    } else {
        crate::shadow::generation()
    };
    let hit = PREP_BUF_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if cache.keep_mode != keep {
            cache.map.clear();
            cache.order.clear();
            cache.keep_mode = keep;
            cache.generation = cur_gen;
            return None;
        }
        if cache.generation != cur_gen {
            if !cache.map.is_empty() {
                #[cfg(feature = "diagnostics")]
                PREP_CACHE_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            cache.map.clear();
            cache.order.clear();
            cache.generation = cur_gen;
            return None;
        }
        match cache.map.get(&(address, len, element))? {
            CachedBuf::Shared(s) => Some((s.clone(), false)),
            CachedBuf::Exact(w) => w.upgrade().map(|s| (s, true)),
        }
    });
    #[cfg(feature = "diagnostics")]
    if crate::live::diag_timers() {
        PREP_CACHE_STATS[if hit.is_some() { 3 } else { 4 }]
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if for_draw {
            PREP_COUNT[if hit.is_some() { 5 } else { 6 }]
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = for_draw;
    hit
}

fn prep_buf_store(
    address: u64,
    len: u64,
    element: u64,
    shadow: &std::sync::Arc<crate::shadow::Shadow>,
    own: bool,
) {
    let keep = prep_cache_keep_on();
    let cur_gen = if keep {
        crate::shadow::prep_generation()
    } else {
        crate::shadow::generation()
    };
    let val = if own {
        CachedBuf::Exact(std::sync::Arc::downgrade(shadow))
    } else {
        CachedBuf::Shared(shadow.clone())
    };
    let key = (address, len, element);
    PREP_BUF_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if cache.keep_mode != keep {
            cache.map.clear();
            cache.order.clear();
            cache.keep_mode = keep;
            cache.generation = cur_gen;
        } else if cache.generation != cur_gen {
            if !cache.map.is_empty() {
                #[cfg(feature = "diagnostics")]
                PREP_CACHE_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            cache.map.clear();
            cache.order.clear();
            cache.generation = cur_gen;
        } else if !cache.map.contains_key(&key) && cache.map.len() >= PREP_BUF_CACHE_MAX {
            if keep {
                while cache.map.len() >= PREP_BUF_CACHE_MAX {
                    if let Some(old_k) = cache.order.pop_front() {
                        if cache.map.remove(&old_k).is_some() {
                            #[cfg(feature = "diagnostics")]
                            PREP_CACHE_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    } else {
                        cache.map.clear();
                        break;
                    }
                }
            } else {
                #[cfg(feature = "diagnostics")]
                PREP_CACHE_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                cache.map.clear();
                cache.order.clear();
            }
        }
        let inserted_new = cache.map.insert(key, val).is_none();
        if keep && inserted_new {
            cache.order.push_back(key);
        }
    });
}

/// Makes what a host view of `view` needs, if it is not made yet: the
/// texture it views (made on first use) or the host copy of the buffer
/// memory it views, returning the live handle so [`make_marked_prepared`],
/// `Viewed::set_seen`, and `draw::readable_prepared` reuse it without
/// redundant lookups or double `exact()` arena allocations.
fn prepare(view: &View, for_draw: bool) -> Prepared {
    #[cfg(test)]
    tests::while_preparing();
    #[cfg(feature = "diagnostics")]
    let t0 = (for_draw && crate::live::diag_timers()).then(std::time::Instant::now);
    match view {
        &View::Constant(address, size) => {
            let res = if let Some((shadow, own)) =
                prep_buf_lookup(address, u64::from(size), 4, for_draw)
            {
                let bytes = u64::from(size).min(shadow.left(address));
                Prepared::Buffer(shadow, own, address, bytes)
            } else if let Some(base) = crate::shadow::find(address, u64::from(size)) {
                let bytes = u64::from(size).min(base.left(address));
                let raw_len = (bytes / 4) * 4;
                if base.offset(address).is_multiple_of(4) {
                    prep_buf_store(address, u64::from(size), 4, &base, false);
                    Prepared::Buffer(base, false, address, bytes)
                } else {
                    match crate::shadow::for_view(address, raw_len, 4) {
                        Some((shadow, own)) => {
                            #[cfg(feature = "diagnostics")]
                            if t0.is_some() && own {
                                PREP_COUNT[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                            prep_buf_store(address, u64::from(size), 4, &shadow, own);
                            Prepared::Buffer(shadow, own, address, bytes)
                        }
                        None => Prepared::None,
                    }
                }
            } else {
                Prepared::None
            };
            #[cfg(feature = "diagnostics")]
            if let Some(t) = t0 {
                PREP_COUNT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                PREP_NS[0].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            res
        }
        View::Placed(..) if is_placed_texture(view) => {
            let res = match placed_texture(view) {
                Some(View::Shader(r, _)) => match crate::resource::host_copy(r as crate::object::This) {
                    Some(copy) => Prepared::Texture(r, copy),
                    None => Prepared::None,
                },
                _ => Prepared::None,
            };
            #[cfg(feature = "diagnostics")]
            if let Some(t) = t0 {
                PREP_COUNT[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                PREP_NS[1].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            res
        }
        View::Shader(r, _) | View::Unordered(r, _, _)
            if crate::resource::texture_memory(*r as crate::object::This).is_some() =>
        {
            let res = match crate::resource::host_copy(*r as crate::object::This) {
                Some(copy) => Prepared::Texture(*r, copy),
                None => Prepared::None,
            };
            #[cfg(feature = "diagnostics")]
            if let Some(t) = t0 {
                PREP_COUNT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                PREP_NS[2].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            res
        }
        View::Sampler(_) | View::ConsoleSampler(_) => Prepared::None,
        _ => {
            let element = buffer_element(view);
            let res = if element == 0 {
                Prepared::None
            } else if let Some((address, len)) = buffer_range(view) {
                if let Some((shadow, own)) = prep_buf_lookup(address, len, element, for_draw) {
                    #[cfg(feature = "diagnostics")]
                    if t0.is_some() && own {
                        PREP_COUNT[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    Prepared::Buffer(shadow, own, address, len)
                } else {
                    match crate::shadow::for_view(address, len, element) {
                        Some((shadow, own)) => {
                            #[cfg(feature = "diagnostics")]
                            if t0.is_some() && own {
                                PREP_COUNT[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                            prep_buf_store(address, len, element, &shadow, own);
                            Prepared::Buffer(shadow, own, address, len)
                        }
                        None => Prepared::None,
                    }
                }
            } else {
                Prepared::None
            };
            #[cfg(feature = "diagnostics")]
            if let Some(t) = t0 {
                PREP_COUNT[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                PREP_NS[3].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            res
        }
    }
}

/// Builds a [`crate::bindless::Seen`] directly from [`Prepared`] without
/// repeating `placed_texture` / `view_copy` / `GetDesc`.
fn seen_from_prepared(
    view: &View,
    prepared: &Prepared,
    made: bool,
) -> Option<crate::bindless::Seen> {
    if !made {
        return Some(crate::bindless::Seen::Left(crate::bindless::left_kind(view)));
    }
    match prepared {
        Prepared::Texture(r, copy) => copy
            .title_written()
            .then(|| crate::bindless::Seen::Texture(*r, std::sync::Arc::downgrade(copy))),
        Prepared::Buffer(shadow, _, address, len) => {
            if *len == 0 {
                return None;
            }
            let uav = matches!(view, View::Unordered(..) | View::Placed(true, ..));
            let clamped = (*len).min(shadow.left(*address));
            Some(crate::bindless::Seen::Buffer(shadow.clone(), *address, clamped, uav))
        }
        Prepared::None => None,
    }
}

/// Whether `view` references a title-written host texture whose initial upload
/// has not been recorded yet, reusing [`Prepared`] when available.
fn needs_upload_prepared(view: &View, prepared: &Prepared) -> bool {
    match prepared {
        Prepared::Texture(_, copy) => {
            use std::sync::atomic::Ordering::Relaxed;
            let unuploaded = copy.title_written()
                && !copy.host_written.load(Relaxed)
                && !copy.uploaded.load(Relaxed);
            if unuploaded {
                copy.stamp();
            }
            unuploaded
        }
        Prepared::Buffer(..) => false,
        Prepared::None => needs_upload(view),
    }
}

/// Whether `view` is a shader view of a texture (one placed in memory, or a
/// resource object's): such a slot left null is made when read.
fn is_texture(view: &View) -> bool {
    is_placed_texture(view)
        || matches!(view, View::Shader(r, _) if crate::resource::texture_memory(*r as crate::object::This).is_some())
}

/// Whether `view` is a placed texture whose host texture ALREADY exists in VRAM
/// (read-only lookup, allocates nothing).
fn has_made_placed_texture(view: &View) -> bool {
    const BUFFER: u32 = 1;
    let View::Placed(false, resource, desc) = view else {
        return false;
    };
    if resource[0] == BUFFER {
        return false;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    crate::resource::made_texture_at(address, resource).is_some()
}

/// Whether `view` references a title-written host texture whose initial upload
/// from title memory has not been recorded yet.
fn needs_upload(view: &View) -> bool {
    let resolved = placed_texture(view);
    let v = resolved.as_ref().unwrap_or(view);
    let View::Shader(r, _) = *v else {
        return false;
    };
    let Some(copy) = crate::resource::made_copy(r as crate::object::This) else {
        return false;
    };
    use std::sync::atomic::Ordering::Relaxed;
    let unuploaded = copy.title_written()
        && !copy.host_written.load(Relaxed)
        && !copy.uploaded.load(Relaxed);
    if unuploaded {
        // Ensure `bindless::uploads` includes this texture on the next submission.
        copy.stamp();
    }
    unuploaded
}

/// A shader view of a texture the title placed in memory itself, as a view
/// of the resource made for that memory (on first use).
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    const BUFFER: u32 = 1;
    let View::Placed(false, resource, desc) = view else {
        return None;
    };
    if resource[0] == BUFFER {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let texture = crate::resource::texture_at(address, resource)?;
    Some(View::Shader(texture as usize, desc[..10].try_into().ok()))
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            return null_buffer_view(at);
        }
        View::Placed(false, resource, _) if resource[0] == 1 => return null_buffer_view(at),
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => return null_like(desc, at),
        View::Placed(false, _, desc) => {
            return null_like(desc[..10].try_into().unwrap_or(&[0; 10]), at);
        }
        // Read as raw buffers, as made (`make`).
        View::Constant(..) => return null_buffer_view(at),
        _ => return null_view(at),
    };
    let desc = if buffer {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            ..Default::default()
        }
    } else {
        null_uav_desc(dimension)
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth, 2026-11-24).
fn null_uav_desc(dimension: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; 2D if it names none.
fn null_like(words: &[u32; 10], at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        return null_view(at);
    }
    let Some(host) = host() else { return };
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults (2026-11-24, run w10), so they are not the cause.
fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Typed buffer views of integer formats carry their kind in the
    /// view-stride table; float, normalized, raw and structured ones none.
    #[test]
    fn integer_typed_buffer_views_are_marked_in_the_stride_table() {
        use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
        // Format, dimension (buffer), first element, count, stride, counter, flags.
        let uav = |format, stride, flags| View::Unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]));
        assert_eq!(view_kind(&uav(12, 0, 0)), VIEW_INTEGER, "R16G16B16A16_UINT");
        assert_eq!(view_kind(&uav(57, 0, 0)), VIEW_INTEGER, "R16_UINT");
        assert_eq!(view_kind(&uav(59, 0, 0)), VIEW_INTEGER | VIEW_SIGNED, "R16_SINT");
        assert_eq!(view_kind(&uav(64, 0, 0)), VIEW_INTEGER | VIEW_SIGNED, "R8_SINT");
        assert_eq!(view_kind(&uav(10, 0, 0)), 0, "R16G16B16A16_FLOAT");
        assert_eq!(view_kind(&uav(58, 0, 0)), 0, "R16_SNORM");
        assert_eq!(view_kind(&uav(39, 0, 1)), 0, "raw");
        assert_eq!(view_kind(&uav(0, 16, 0)), 0, "structured");
        // Format, dimension, mapping, first element, count, stride, flags.
        let srv = View::Shader(0, Some([62, 1, 5768, 0, 0, 0, 64, 0, 0, 0]));
        assert_eq!(view_kind(&srv), VIEW_INTEGER, "R8_UINT");
        assert_eq!(view_stride(&uav(12, 0, 0)) | view_kind(&uav(12, 0, 0)), 8 | VIEW_INTEGER);
    }

    /// A placed texture's view the title writes into a heap is left null
    /// and noted once: heap syncs (every submission) pass it by, a draw
    /// reading it through a table makes it.
    #[test]
    fn a_placed_texture_slot_left_null_is_made_once_a_draw_reads_it() {
        if host().is_none() {
            return; // no host GPU here
        }
        let null = std::ptr::null();
        let heap_desc: [u32; 8] = [0, 4, 1, 0, 0, 0, 0, 0];
        let mut heap = null;
        let iid = crate::object::guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
        assert_eq!(crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut heap), 0);
        let title_heap = crate::descriptor::heap(heap);
        // A 4x1 RGBA8 texture, linear, in memory of its own, and a 2D view.
        let memory = vec![0u8; 1 << 16];
        let address = memory.as_ptr() as u64;
        let words: [u32; 14] = [3, 0, 0, 0, 4, 0, 1, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0];
        let mut view = [0u32; 16];
        view[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
        (view[10], view[11]) = (address as u32, (address >> 32) as u32);
        crate::descriptor::create_placed_srv(null, &words, &view, title_heap.start);
        let host = title_heap.host().expect("a host view heap");
        for _ in 0..2 {
            assert!(host.mirror(0, title_heap.start, false).is_some());
            assert!(host.made(0), "the record is noted");
            assert!(!host.kept(0), "no host texture for it yet");
        }
        assert!(host.mirror(0, title_heap.start, true).is_some());
        assert!(host.kept(0), "made for the draw");
    }

    /// A slot viewing a texture given up (`crate::resource::evict`) holds it
    /// no more: heap syncs pass it by, a draw reading it through a table
    /// makes it again.
    #[test]
    fn a_slot_viewing_a_texture_given_up_is_made_again_when_read() {
        if host().is_none() {
            return; // no host GPU here
        }
        let null = std::ptr::null();
        let heap_desc: [u32; 8] = [0, 4, 1, 0, 0, 0, 0, 0];
        let mut heap = null;
        let iid = crate::object::guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
        assert_eq!(crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut heap), 0);
        let title_heap = crate::descriptor::heap(heap);
        // A 4x1 RGBA8 texture, linear, in memory of its own, and a 2D view.
        let memory = vec![0u8; 1 << 16];
        let address = memory.as_ptr() as u64;
        let words: [u32; 14] = [3, 0, 0, 0, 4, 0, 1, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0];
        let mut view = [0u32; 16];
        view[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
        (view[10], view[11]) = (address as u32, (address >> 32) as u32);
        crate::descriptor::create_placed_srv(null, &words, &view, title_heap.start);
        let host = title_heap.host().expect("a host view heap");
        assert!(host.mirror(0, title_heap.start, true).is_some());
        assert!(host.kept(0), "made for the draw");
        let texture = crate::resource::texture_at(address, &words).expect("its resource");
        assert!(crate::resource::give_up_now(texture));
        assert!(!host.kept(0), "the slot holds it no more");
        assert!(host.made(0), "its record stays noted");
        assert!(host.mirror(0, title_heap.start, false).is_some());
        assert!(!host.kept(0), "heap syncs pass it by");
        assert!(host.mirror(0, title_heap.start, true).is_some());
        assert!(host.kept(0), "made again for the draw");
        assert!(crate::resource::made_copy(texture).is_some(), "with a host texture again");
    }

    /// Work to run while a view's texture is prepared, once (tests).
    pub(crate) static WHILE_PREPARING: std::sync::Mutex<Option<crate::descriptor::tests::Work>> = std::sync::Mutex::new(None);

    pub(crate) fn while_preparing() {
        let work = WHILE_PREPARING.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(work) = work {
            work();
        }
    }

    /// A record the title writes into a slot while another thread prepares
    /// the slot's old record is the one the slot ends up viewing.
    #[test]
    fn a_slot_rewritten_while_its_view_is_prepared_views_the_new_record() {
        if host().is_none() {
            return; // no host GPU here
        }
        let null = std::ptr::null();
        let heap_desc: [u32; 8] = [0, 1024, 1, 0, 0, 0, 0, 0];
        let mut heap = null;
        let iid = crate::object::guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
        assert_eq!(crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut heap), 0);
        let title_heap = crate::descriptor::heap(heap);
        let s = 960u32;
        let at = title_heap.start + u64::from(s) * 32;
        let memory = vec![0u8; 1 << 17];
        let words: [u32; 14] = [3, 0, 0, 0, 4, 0, 1, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0];
        let view_of = |address: u64| {
            let mut view = [0u32; 16];
            view[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
            (view[10], view[11]) = (address as u32, (address >> 32) as u32);
            view
        };
        let (first, second) = (memory.as_ptr() as u64, memory.as_ptr() as u64 + (1 << 16));
        crate::descriptor::create_placed_srv(null, &words, &view_of(first), at);
        let host = title_heap.host().expect("a host view heap");
        let (done, waited) = std::sync::mpsc::channel();
        let second_view = view_of(second);
        *WHILE_PREPARING.lock().unwrap() = Some(Box::new(move || {
            // The title writes the other record into the slot meanwhile.
            std::thread::spawn(move || {
                crate::descriptor::create_placed_srv(std::ptr::null(), &words, &second_view, at);
                done.send(()).unwrap();
            });
            assert!(waited.recv_timeout(std::time::Duration::from_secs(5)).is_ok(), "the write waits");
        }));
        // A draw reads the slot: its first record is prepared.
        assert!(host.mirror(s, at, true).is_some());
        let second_texture = crate::resource::texture_at(second, &words).expect("its resource");
        let raw = windows::core::Interface::as_raw(&crate::resource::made_copy(second_texture).expect("made").texture) as usize;
        assert_eq!(host.textures_at(&[s]), [raw], "the slot views the record written last");
    }

    /// What a view needs is made without the slot lock: another thread
    /// binding a view of the same heap meanwhile is not held up.
    #[test]
    fn views_bound_while_another_slot_gets_its_texture_do_not_wait() {
        if host().is_none() {
            return; // no host GPU here
        }
        let null = std::ptr::null();
        let heap_desc: [u32; 8] = [0, 1024, 1, 0, 0, 0, 0, 0];
        let mut heap = null;
        let iid = crate::object::guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
        assert_eq!(crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut heap), 0);
        let title_heap = crate::descriptor::heap(heap);
        let (first, second) = (950u32, 951u32);
        let memory = vec![0u8; 1 << 17];
        let words: [u32; 14] = [3, 0, 0, 0, 4, 0, 1, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0];
        let slot = |i: u32| title_heap.start + u64::from(i) * 32;
        for (i, at) in [(first, 0u64), (second, 1 << 16)] {
            let address = memory.as_ptr() as u64 + at;
            let mut view = [0u32; 16];
            view[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
            (view[10], view[11]) = (address as u32, (address >> 32) as u32);
            crate::descriptor::create_placed_srv(null, &words, &view, slot(i));
        }
        let host = title_heap.host().expect("a host view heap");
        let heap_at = title_heap.start;
        let heap = heap as usize;
        let (done, waited) = std::sync::mpsc::channel();
        *WHILE_PREPARING.lock().unwrap() = Some(Box::new(move || {
            std::thread::spawn(move || {
                let h = crate::descriptor::heap(heap as crate::object::This);
                h.host().unwrap().mirror(second, heap_at + u64::from(second) * 32, true);
                done.send(()).unwrap();
            });
            assert!(
                waited.recv_timeout(std::time::Duration::from_secs(5)).is_ok(),
                "a view bound while another slot's texture is made waits"
            );
        }));
        assert!(host.mirror(first, slot(first), true).is_some());
        assert!(WHILE_PREPARING.lock().unwrap().is_none(), "the prepare ran");
        assert!(host.kept(first) && host.kept(second), "both made");
    }

    /// The textures of slots shaders read are made without the heaps' lock:
    /// a title thread writing a view meanwhile is not held up by the make.
    #[test]
    fn views_written_while_read_slots_get_their_textures_do_not_wait() {
        if host().is_none() {
            return; // no host GPU here
        }
        let null = std::ptr::null();
        let heap_desc: [u32; 8] = [0, 1024, 1, 0, 0, 0, 0, 0];
        let mut heap = null;
        let iid = crate::object::guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
        assert_eq!(crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut heap), 0);
        let title_heap = crate::descriptor::heap(heap);
        let (read, written) = (900u32, 901u32);
        // A 4x1 RGBA8 texture, linear, in memory of its own, and a 2D view.
        let memory = vec![0u8; 1 << 16];
        let address = memory.as_ptr() as u64;
        let words: [u32; 14] = [3, 0, 0, 0, 4, 0, 1, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0];
        let mut view = [0u32; 16];
        view[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
        (view[10], view[11]) = (address as u32, (address >> 32) as u32);
        let slot = |i: u32| title_heap.start + u64::from(i) * 32;
        crate::descriptor::create_placed_srv(null, &words, &view, slot(read));
        let host = title_heap.host().expect("a host view heap");
        assert!(!host.kept(read), "left null until read");
        let (done, waited) = std::sync::mpsc::channel();
        let at = slot(written);
        *crate::descriptor::tests::WHILE_MAKING.lock().unwrap() = Some((
            read,
            Box::new(move || {
                std::thread::spawn(move || {
                    crate::descriptor::create_placed_srv(std::ptr::null(), &words, &view, at);
                    done.send(()).unwrap();
                });
                assert!(
                    waited.recv_timeout(std::time::Duration::from_secs(5)).is_ok(),
                    "a view written while a read slot's texture is made waits"
                );
            }),
        ));
        crate::descriptor::make_read(&[read]);
        assert!(crate::descriptor::tests::WHILE_MAKING.lock().unwrap().is_none(), "the make ran");
        assert!(host.kept(read), "made for the read");
    }

    /// A heap sync makes the slots whose records the title changed as bytes
    /// (a copy of another slot's record, a record cleared) and passes the
    /// others by.
    #[test]
    fn heap_syncs_make_the_slots_whose_records_changed() {
        if host().is_none() {
            return; // no host GPU here
        }
        let null = std::ptr::null();
        let heap_desc: [u32; 8] = [0, 4, 1, 0, 0, 0, 0, 0];
        let mut heap = null;
        let iid = crate::object::guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
        assert_eq!(crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut heap), 0);
        let title_heap = crate::descriptor::heap(heap);
        let start = title_heap.start;
        // A view of no memory: a view of the test's own heap memory would get
        // a host copy whose 4 MiB window the guards may cover (the process
        // heap guarded read-only hung the suite).
        crate::descriptor::create_cbv(null, &[0, 0, 256, 0], start);
        let host = title_heap.host().expect("a host view heap");
        // SAFETY: slots 0 and 1 of the heap's memory, 32 bytes each.
        unsafe { std::ptr::copy_nonoverlapping(start as *const u8, (start + 32) as *mut u8, 32) };
        assert!(!host.made(1), "copied as bytes: not seen yet");
        host.sync_slots(0, 4, start, 32);
        assert!(host.made(0) && host.made(1) && !host.made(2));
        // SAFETY: as above.
        unsafe { std::ptr::write_bytes((start + 32) as *mut u8, 0, 32) };
        host.sync_slots(0, 4, start, 32);
        assert!(host.made(0) && !host.made(1), "a cleared record leaves its slot");
    }

    /// The world's 16-byte view of 0 elements removed the device.
    #[test]
    fn empty_and_overlong_buffer_views_are_refused() {
        assert!(within(64, 0, 4, 16));
        assert!(within(64, 3, 1, 16));
        assert!(!within(64, 0, 0, 16));
        assert!(!within(64, 3, 2, 16));
        assert!(!within(64, u64::MAX, 1, 16));
    }

    /// A null texture UAV keeps the title's dimension (3D for the world's
    /// wind field), and is 2D when the title names none.
    #[test]
    fn null_uavs_keep_the_titles_dimension() {
        let d = null_uav_desc(Some(8));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE3D);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture3D.WSize }, u32::MAX);
        let d = null_uav_desc(Some(5));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture2DArray.ArraySize }, 1);
        let dimension = |d| null_uav_desc(d).ViewDimension;
        assert_eq!(dimension(Some(2)), D3D12_UAV_DIMENSION_TEXTURE1D);
        assert_eq!(dimension(Some(4)), D3D12_UAV_DIMENSION_TEXTURE2D);
        assert_eq!(dimension(None), D3D12_UAV_DIMENSION_TEXTURE2D);
        // Multisampled UAVs need a cap; they stay 2D.
        assert_eq!(dimension(Some(6)), D3D12_UAV_DIMENSION_TEXTURE2D);
    }

    /// A null 3D UAV made on the real device leaves it alive.
    #[test]
    fn null_3d_uav_is_accepted_by_the_device() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let view = View::Unordered(0, 0, Some([28, 8, 0, 0, 0, 0, 0, 0, 0, 0]));
        null_for(&view, heap.cpu(0));
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// Dynamic slots stay taken until given back, and runs do not wrap.
    #[test]
    fn dynamic_slots_are_held_until_released() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        // Every index a translated shader can reach exists (clamped below
        // `HEAP_VIEWS`, `HEAP_SAMPLERS`).
        // SAFETY: plain queries of live heaps.
        unsafe {
            assert!(heap.heap.GetDesc().NumDescriptors >= victory_shader::emit::HEAP_VIEWS);
            let samplers = HostHeap::new(true, 128).unwrap();
            assert!(samplers.heap.GetDesc().NumDescriptors >= victory_shader::emit::HEAP_SAMPLERS);
        }
        // A slot that stops viewing a resource leaves it alive until the GPU
        // work in flight has run (a read of a freed host texture otherwise).
        // SAFETY: a plain committed buffer; one reference taken and given back.
        unsafe {
            let host = host().unwrap();
            let mut buffer: Option<ID3D12Resource> = None;
            host.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .unwrap();
            let buffer = buffer.unwrap();
            let references = |b: &ID3D12Resource| {
                let raw = windows::core::Interface::as_raw(b);
                let unknown = &*(raw as *const *const windows::core::IUnknown_Vtbl);
                ((**unknown).AddRef)(raw);
                ((**unknown).Release)(raw)
            };
            let slot = heap.count + 2;
            heap.raw_view_at(slot, Some(&buffer), 0, 256, false);
            assert_eq!(references(&buffer), 2, "ours and the slot's");
            heap.make_null(slot);
            assert!(references(&buffer) >= 2, "the slot's, retired");
            crate::host::release_retired();
            // Released on a thread of its own.
            let since = std::time::Instant::now();
            while references(&buffer) > 1 && since.elapsed() < std::time::Duration::from_secs(5) {
                std::thread::yield_now();
            }
            assert_eq!(references(&buffer), 1, "ours");
        }
        let a = heap.dynamic(heap.dynamic - 100).unwrap();
        let b = heap.dynamic(60).unwrap();
        assert_eq!((a, b), (4, 4 + heap.dynamic - 100));
        // 40 left at the end: 50 do not fit until something is given back.
        assert_eq!(heap.dynamic(50), None);
        heap.release(a, 50);
        assert_eq!(heap.dynamic(50), Some(4));
        assert_eq!(heap.dynamic(40), Some(4 + heap.dynamic - 40));
    }

    #[test]
    fn dynamic_search_can_find_a_run_across_the_cursor() {
        let Some(heap) = HostHeap::new(false, 4) else {
            eprintln!("no host descriptor heap; skipped");
            return;
        };
        let first = heap.dynamic(1).unwrap();
        let left = heap.dynamic(2).unwrap();
        let right = heap.dynamic(2).unwrap();
        let rest = heap.dynamic(heap.dynamic - 5).unwrap();
        assert_eq!((first, left, right, rest), (4, 5, 7, 9));

        // Reallocating the left half puts the cursor back in the middle.
        heap.release(left, 2);
        assert_eq!(heap.dynamic(2), Some(left));
        heap.release(left, 2);
        heap.release(right, 2);
        assert_eq!(heap.dynamic(4), Some(left));
        assert_eq!(heap.dynamic(1), None);

        // A free slot at each physical end does not form a two-slot range.
        heap.release(first, 1);
        let last = first + heap.dynamic - 1;
        heap.release(last, 1);
        assert_eq!(heap.dynamic(2), None);
    }

    /// A texture view's size words are the console image descriptor's
    /// fields: level 0's size of the resource, the view's levels, its type.
    #[test]
    fn a_texture_view_gives_its_image_descriptor_size_fields() {
        // A 1000x600 2D texture of 10 levels, then an array of 6 with the
        // whole chain (mip count 0, 1024 wide: 11 levels).
        let mut texture = [0u32; 14];
        (texture[0], texture[4], texture[6], texture[7], texture[9]) = (3, 1000, 600, 1 | 10 << 16, 1);
        let mut array = texture;
        (array[4], array[7]) = (1024, 6);
        let mut view = [0u32; 10];
        // Levels 2-4 of the texture: width - 1 = 999 (0b11_1110_0111).
        (view[1], view[4], view[5]) = (4, 2, 3);
        let words = image_words(&texture, Some(&view), false);
        assert_eq!(words, [0, 3 << 30, 249 | 599 << 14, 0xFAC | 2 << 12 | 4 << 16 | 9 << 28]);
        // Its whole chain from level 1.
        (view[4], view[5]) = (1, u32::MAX);
        assert_eq!(image_words(&texture, Some(&view), false)[3], 0xFAC | 1 << 12 | 9 << 16 | 9 << 28);
        // An unordered view of level 3: that level alone.
        let uav = [0, 4, 0, 0, 3, 0, 0, 0, 0, 0];
        assert_eq!(image_words(&texture, Some(&uav), true)[3], 0xFAC | 3 << 12 | 3 << 16 | 9 << 28);
        // The array's own view: a 2D array, levels 0-10.
        let words = image_words(&array, None, false);
        assert_eq!(words[1..], [3 << 30, 255 | 599 << 14, 0xFAC | 10 << 16 | 13 << 28]);
    }

    /// Dropped mips correctly clamp straddled, unbounded, and out-of-range SRV windows.
    #[test]
    fn srv_mips_adjustment_handles_straddled_and_dropped_views() {
        let mut most_detailed = 1;
        let mut mip_levels = 3;
        adjust_mips(&mut most_detailed, &mut mip_levels, 2, 5);
        assert_eq!(most_detailed, 0);
        assert_eq!(mip_levels, 2);

        let mut most_detailed = 0;
        let mut mip_levels = 2;
        adjust_mips(&mut most_detailed, &mut mip_levels, 2, 5);
        assert_eq!(most_detailed, 0);
        assert_eq!(mip_levels, 1);

        let mut most_detailed = 3;
        let mut mip_levels = 2;
        adjust_mips(&mut most_detailed, &mut mip_levels, 2, 5);
        assert_eq!(most_detailed, 1);
        assert_eq!(mip_levels, 2);

        let mut most_detailed = 1;
        let mut mip_levels = u32::MAX;
        adjust_mips(&mut most_detailed, &mut mip_levels, 2, 5);
        assert_eq!(most_detailed, 0);
        assert_eq!(mip_levels, u32::MAX);

        let mut most_detailed = 8;
        let mut mip_levels = 2;
        adjust_mips(&mut most_detailed, &mut mip_levels, 2, 5);
        assert_eq!(most_detailed, 4);
        assert_eq!(mip_levels, 1);

        let mut srv2d = D3D12_SHADER_RESOURCE_VIEW_DESC {
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 1,
                    MipLevels: 3,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 3.5,
                },
            },
            ..Default::default()
        };
        adjust_srv_for_dropped_mips(&mut srv2d, 2, 5);
        // SAFETY: `ViewDimension` is `TEXTURE2D`.
        let t2 = unsafe { srv2d.Anonymous.Texture2D };
        assert_eq!((t2.MostDetailedMip, t2.MipLevels), (0, 2));
        assert_eq!(t2.ResourceMinLODClamp, 1.5);
    }
}
