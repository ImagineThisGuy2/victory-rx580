//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::{HostList, ScratchPool, transition};
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// A root argument as the title set it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    host_heaps: [usize; 2],
    /// Tables made afresh in this list: (table, what it holds) → first
    /// dynamic slot.
    fresh_tables: std::collections::HashMap<(u64, u64), u32>,
    /// The dynamic slots the list holds: title heap, first, count; given
    /// back when the list is reset or released.
    dynamic: Vec<(usize, u32, u32)>,
    /// A fresh table of the stage being bound could not be made.
    table_failed: bool,
    /// The title-memory page table made for this list (`crate::memory`)
    /// and its view heap.
    memory: Option<(usize, crate::memory::Map)>,
    /// Views made for root SRVs and UAVs in this list ([`State::root_view`]):
    /// (view heap, host copy, unordered access) → dynamic slot.
    root_slots: std::collections::HashMap<(usize, usize, bool), u32>,
    /// The run of dynamic slots root views take from (view heap, next
    /// slot, end): taken [`ROOT_VIEW_RUN`] at a time, so that single slots
    /// do not break up the runs fresh tables need.
    root_run: (usize, u32, u32),
    /// What was set straight onto the host list, for the next segment of
    /// the list ([`State::cut`]).
    fixed: Fixed,
    /// Pending consecutive indirect mesh fallback calls (`mesh_batch > 0`),
    /// executed in 3 batched phases (convert+clamp -> compute -> draw) to
    /// amortize per-call full-GPU pipeline barriers.
    mesh_batch: Vec<BatchedMesh>,
    /// Per-list `readable()` deduplication cache (`fast_record=1`): invalidated
    /// automatically whenever `list.state_epoch()` advances (state transition,
    /// twin route, `defer_copy`, `defer`, or list reset).
    readable_epoch: u64,
    readable_seen: std::collections::HashSet<(u64, u8)>,
    /// Active clamped indirect argument window (`VICTORY_INDIRECT_WINDOW=1` /
    /// live `indirect_window=1`, default off).
    window: Option<IndirectWindow>,
    /// Incremented on every `BeginQuery`/`EndQuery` so `ei_flat_sort` never
    /// reorders draws across a query boundary.
    query_epoch: u64,
}

/// A window of consecutive indirect draw records clamped in one pass.
struct IndirectWindow {
    list_ptr: usize,
    copy: usize,
    kind: u32,
    stride: u32,
    step: u32,
    base: u64,
    records: u32,
    buffer: ID3D12Resource,
}

const WINDOW_MOST: u32 = 64;

/// Fast-path diagnostics since last frame-rate line:
/// `[0]` `readable_seen` cache hits, `[1]` `indirect_window` hits, `[2]` fills.
static FAST_STATS: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

pub(crate) fn take_fast_stats() -> (u64, u64, u64) {
    (
        FAST_STATS[0].swap(0, Ordering::Relaxed),
        FAST_STATS[1].swap(0, Ordering::Relaxed),
        FAST_STATS[2].swap(0, Ordering::Relaxed),
    )
}

fn indirect_window_on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::indirect_window()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var_os("VICTORY_INDIRECT_WINDOW").is_some_and(|v| v != "0")
        })
    }
}

fn declare_once_on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::declare_once()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_DECLARE_ONCE").is_none_or(|v| v != "0"))
    }
}

/// One queued indirect (or direct, under `ei_merge`) mesh fallback call awaiting a batched flush.
struct BatchedMesh {
    pipeline: usize,
    heaps: [usize; 2],
    graphics: Vec<Root>,
    args_gpu: u64,
    args_buf: Option<ID3D12Resource>,
    count_gpu: Option<u64>,
    count_buf: Option<ID3D12Resource>,
    stride: u32,
    records: u32,
    direct_groups: Option<u32>,
    regions: crate::mesh_indirect::Regions,
    draws32: u32,
    index_bytes: u32,
    data: Option<crate::host::ScratchRegion>,
    commands: Option<crate::host::ScratchRegion>,
    /// (rx580-main-fps, `batch_state`) The fixed-function state the call was
    /// made with, set again before its draw so state changes need not end
    /// the batch.
    state: ItemState,
    /// Query epoch when this draw was recorded (`ei_flat_sort` query fence).
    query_epoch: u64,
}

/// Viewports, scissors, blend factor and stencil reference of a batched call.
#[derive(Clone, PartialEq, Default)]
struct ItemState {
    viewports: Option<Vec<D3D12_VIEWPORT>>,
    scissors: Option<Vec<RECT>>,
    blend_factor: Option<Option<[f32; 4]>>,
    stencil_ref: Option<u32>,
}

impl ItemState {
    fn of(fixed: &Fixed) -> Self {
        ItemState {
            viewports: fixed.viewports.clone(),
            scissors: fixed.scissors.clone(),
            blend_factor: fixed.blend_factor,
            stencil_ref: fixed.stencil_ref,
        }
    }

    /// Sets on `l` what differs from `was` (all of it when `was` is `None`).
    fn apply(&self, l: &ID3D12GraphicsCommandList, was: Option<&ItemState>) {
        // SAFETY: an open list.
        unsafe {
            if let Some(v) = &self.viewports
                && was.is_none_or(|w| w.viewports != self.viewports)
            {
                l.RSSetViewports(v);
            }
            if let Some(s) = &self.scissors
                && was.is_none_or(|w| w.scissors != self.scissors)
            {
                l.RSSetScissorRects(s);
            }
            if let Some(b) = self.blend_factor
                && was.is_none_or(|w| w.blend_factor != self.blend_factor)
            {
                l.OMSetBlendFactor(b.as_ref());
            }
            if let Some(r) = self.stencil_ref
                && was.is_none_or(|w| w.stencil_ref != self.stencil_ref)
            {
                l.OMSetStencilRef(r);
            }
        }
    }
}

/// Whether fixed-function state changes keep the mesh batch going
/// (`batch_state`, live).
fn batch_state() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::batch_state()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        std::env::var_os("VICTORY_BATCH_STATE").is_some_and(|v| v == "1")
    }
}

static MESH_BATCH_STATS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
/// Per-present counters for the overlay box: `[calls, merged_eis, pipe_runs]`.
static EI_MERGE_BOX: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
/// Per-5s counters for `run.log`: `[calls, merged_eis, pipe_runs, direct_calls]`.
static EI_MERGE_LOG: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
/// Per-present counters for `async_mesh` in the overlay box: `[batches, overlapped]`.
static ASYNC_MESH_BOX: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
/// Per-5s counters for `async_mesh` in `run.log`: `[batches, overlapped, sync_fallback]`.
static ASYNC_MESH_LOG: [AtomicU64; 3] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

pub(crate) fn take_mesh_batch_stats() -> (u64, u64) {
    (
        MESH_BATCH_STATS[0].swap(0, Ordering::Relaxed),
        MESH_BATCH_STATS[1].swap(0, Ordering::Relaxed),
    )
}

pub(crate) fn take_ei_merge_box() -> (u64, u64, u64) {
    (
        EI_MERGE_BOX[0].swap(0, Ordering::Relaxed),
        EI_MERGE_BOX[1].swap(0, Ordering::Relaxed),
        EI_MERGE_BOX[2].swap(0, Ordering::Relaxed),
    )
}

pub(crate) fn take_ei_merge_log() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| EI_MERGE_LOG[i].swap(0, Ordering::Relaxed))
}

#[cfg(feature = "diagnostics")]
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EiFlatCensus {
    pub runs: u64,
    pub records: u64,
    pub calls: u64,
    pub distinct_cs_ud: u64,
    pub distinct_gfx_ud: u64,
    pub distinct_state: u64,
    pub cs_subruns: u64,
    pub gfx_subruns: u64,
    pub const_cs_runs: u64,
    pub const_cs_recs: u64,
    pub const_gfx_runs: u64,
    pub const_gfx_recs: u64,
    pub gfx_ud_zero_recs: u64,
    pub non_ud_breaks_cs: u64,
    pub non_ud_breaks_gfx: u64,
    pub buf_cap_breaks: u64,
    pub rec_cap_breaks: u64,
    pub cs_diff_const: u64,
    pub cs_diff_table: u64,
    pub cs_diff_desc: u64,
    pub gfx_diff_const: u64,
    pub gfx_diff_table: u64,
    pub gfx_diff_desc: u64,
    pub cs_ud_max_dw: u64,
    pub gfx_ud_max_dw: u64,
    pub batch_pipe_runs: u64,
    pub batch_unique_pipes: u64,
    pub direct_recs: u64,
    pub multi_rec_calls: u64,
    pub expanded_recs: u64,
}

/// Per-present counters for the overlay box: `[runs, records, distinct_cs_ud, distinct_gfx_ud, gfx_subruns]`.
#[cfg(feature = "diagnostics")]
static EI_FLAT_BOX: [AtomicU64; 5] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Per-5s counters for `ei_flat census` in `run.log`.
#[cfg(feature = "diagnostics")]
static EI_FLAT_LOG: [AtomicU64; 30] = [const { AtomicU64::new(0) }; 30];

#[cfg(feature = "diagnostics")]
pub(crate) fn take_ei_flat_box() -> (u64, u64, u64, u64, u64) {
    (
        EI_FLAT_BOX[0].swap(0, Ordering::Relaxed),
        EI_FLAT_BOX[1].swap(0, Ordering::Relaxed),
        EI_FLAT_BOX[2].swap(0, Ordering::Relaxed),
        EI_FLAT_BOX[3].swap(0, Ordering::Relaxed),
        EI_FLAT_BOX[4].swap(0, Ordering::Relaxed),
    )
}

#[cfg(feature = "diagnostics")]
pub(crate) fn take_ei_flat_log() -> EiFlatCensus {
    let s = |i: usize| EI_FLAT_LOG[i].swap(0, Ordering::Relaxed);
    EiFlatCensus {
        runs: s(0),
        records: s(1),
        calls: s(2),
        distinct_cs_ud: s(3),
        distinct_gfx_ud: s(4),
        distinct_state: s(5),
        cs_subruns: s(6),
        gfx_subruns: s(7),
        const_cs_runs: s(8),
        const_cs_recs: s(9),
        const_gfx_runs: s(10),
        const_gfx_recs: s(11),
        gfx_ud_zero_recs: s(12),
        non_ud_breaks_cs: s(13),
        non_ud_breaks_gfx: s(14),
        buf_cap_breaks: s(15),
        rec_cap_breaks: s(16),
        cs_diff_const: s(17),
        cs_diff_table: s(18),
        cs_diff_desc: s(19),
        gfx_diff_const: s(20),
        gfx_diff_table: s(21),
        gfx_diff_desc: s(22),
        cs_ud_max_dw: s(23),
        gfx_ud_max_dw: s(24),
        batch_pipe_runs: s(25),
        batch_unique_pipes: s(26),
        direct_recs: s(27),
        multi_rec_calls: s(28),
        expanded_recs: s(29),
    }
}

#[cfg(feature = "diagnostics")]
struct CensusItem<'a> {
    pipeline: usize,
    heaps: [usize; 2],
    state: &'a ItemState,
    graphics: &'a [Root],
    records: u32,
    direct_groups: Option<u32>,
    capacity: u32,
    args_buf: Option<usize>,
    count_buf: Option<usize>,
    cs_ud: &'a [victory_shader::emit::UserData],
    cs_ud_dwords: u32,
    cs_cbvs: &'a [(u8, u32)],
    cs_srvs: &'a [(u8, u32)],
    cs_uavs: &'a [(u8, u32)],
    gfx_ud: &'a [victory_shader::emit::UserData],
    gfx_ud_dwords: u32,
    gfx_cbvs: &'a [(u8, u32)],
    gfx_srvs: &'a [(u8, u32)],
    gfx_uavs: &'a [(u8, u32)],
    expanded: bool,
}

#[cfg(feature = "diagnostics")]
fn root_ud_word(roots: &[Root], u: &victory_shader::emit::UserData) -> u64 {
    match (roots.get(usize::from(u.slot)), u.root) {
        (Some(Root::Constants(c)), RootType::Constants) => {
            u64::from(c.get(u.dword as usize).copied().unwrap_or(0))
        }
        (Some(&Root::Table(h)), RootType::Table) => h,
        (Some(&Root::View(a)), RootType::Descriptor) => a,
        _ => 0,
    }
}

#[cfg(feature = "diagnostics")]
fn hash_stage_ud(ud: &[victory_shader::emit::UserData], roots: &[Root]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for u in ud {
        h ^= u64::from(u.index);
        h = h.wrapping_mul(0x1000_0000_01b3);
        h ^= root_ud_word(roots, u);
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h
}

#[cfg(feature = "diagnostics")]
fn stage_ud_eq(ud: &[victory_shader::emit::UserData], a: &[Root], b: &[Root]) -> bool {
    ud.iter().all(|u| root_ud_word(a, u) == root_ud_word(b, u))
}

#[cfg(feature = "diagnostics")]
fn stage_ud_diff_kinds(
    ud: &[victory_shader::emit::UserData],
    a: &[Root],
    b: &[Root],
) -> (bool, bool, bool) {
    let (mut c, mut t, mut d) = (false, false, false);
    for u in ud {
        if root_ud_word(a, u) != root_ud_word(b, u) {
            match u.root {
                RootType::Constants => c = true,
                RootType::Table => t = true,
                RootType::Descriptor => d = true,
                _ => {}
            }
        }
    }
    (c, t, d)
}

#[cfg(feature = "diagnostics")]
fn stage_non_ud_eq(
    cbvs: &[(u8, u32)],
    srvs: &[(u8, u32)],
    uavs: &[(u8, u32)],
    a: &[Root],
    b: &[Root],
) -> bool {
    fn at(r: &[Root], slot: u8) -> &Root {
        r.get(usize::from(slot)).unwrap_or(&Root::None)
    }
    for &(slot, _) in cbvs {
        if at(a, slot) != at(b, slot) {
            return false;
        }
    }
    for &(slot, _) in srvs {
        if slot != victory_shader::emit::VIEW_STRIDES && at(a, slot) != at(b, slot) {
            return false;
        }
    }
    for &(slot, _) in uavs {
        if at(a, slot) != at(b, slot) {
            return false;
        }
    }
    true
}

#[cfg(feature = "diagnostics")]
fn analyze_ei_flat_census(items: &[CensusItem<'_>]) -> EiFlatCensus {
    use crate::mesh_indirect::{MAX_MERGE_BUFS, MAX_MERGE_RECORDS};
    let mut out = EiFlatCensus::default();
    if items.is_empty() {
        return out;
    }

    // Batch-level pipeline run count vs unique (pipeline, heaps) pairs.
    let mut unique_pipes: Vec<(usize, [usize; 2])> = Vec::new();
    for (i, it) in items.iter().enumerate() {
        if i == 0 || it.pipeline != items[i - 1].pipeline || it.heaps != items[i - 1].heaps {
            out.batch_pipe_runs += 1;
            let key = (it.pipeline, it.heaps);
            if !unique_pipes.contains(&key) {
                unique_pipes.push(key);
            }
        }
        out.calls += 1;
        out.records += u64::from(it.records);
        if it.direct_groups.is_some() {
            out.direct_recs += u64::from(it.records);
        }
        if it.records > 1 {
            out.multi_rec_calls += 1;
        }
        if it.expanded {
            out.expanded_recs += u64::from(it.records);
        }
        if it.gfx_ud_dwords == 0 {
            out.gfx_ud_zero_recs += u64::from(it.records);
        }
        out.cs_ud_max_dw = out.cs_ud_max_dw.max(u64::from(it.cs_ud_dwords));
        out.gfx_ud_max_dw = out.gfx_ud_max_dw.max(u64::from(it.gfx_ud_dwords));
    }
    out.batch_unique_pipes = unique_pipes.len() as u64;

    let mut run_start = 0usize;
    let mut run_recs = items[0].records;
    let mut run_dir = items[0].direct_groups.unwrap_or(0);
    let mut run_bufs = [0usize; MAX_MERGE_BUFS];
    let mut run_buf_len = 0usize;
    let add_buf = |bufs: &mut [usize; MAX_MERGE_BUFS], len: &mut usize, b: Option<usize>| -> bool {
        let Some(raw) = b else { return true };
        if bufs[..*len].contains(&raw) {
            return true;
        }
        if *len >= MAX_MERGE_BUFS {
            return false;
        }
        bufs[*len] = raw;
        *len += 1;
        true
    };
    let _ = add_buf(&mut run_bufs, &mut run_buf_len, items[0].args_buf);
    let _ = add_buf(&mut run_bufs, &mut run_buf_len, items[0].count_buf);

    let finish_run = |slice: &[CensusItem<'_>], out: &mut EiFlatCensus| {
        if slice.is_empty() {
            return;
        }
        out.runs += 1;
        let cs_ud = slice[0].cs_ud;
        let gfx_ud = slice[0].gfx_ud;
        let run_total_recs: u64 = slice.iter().map(|it| u64::from(it.records)).sum();

        // Track distinct cs_ud, gfx_ud, and state inside this run (<= 64 items).
        let mut uniq_cs: [(u64, usize); MAX_MERGE_RECORDS] = [(0, 0); MAX_MERGE_RECORDS];
        let mut uniq_cs_len = 1usize;
        uniq_cs[0] = (hash_stage_ud(cs_ud, slice[0].graphics), 0);

        let mut uniq_gfx: [(u64, usize); MAX_MERGE_RECORDS] = [(0, 0); MAX_MERGE_RECORDS];
        let mut uniq_gfx_len = 1usize;
        uniq_gfx[0] = (hash_stage_ud(gfx_ud, slice[0].graphics), 0);

        let mut uniq_st: [usize; MAX_MERGE_RECORDS] = [0; MAX_MERGE_RECORDS];
        let mut uniq_st_len = 1usize;

        let mut cs_sub = 1u64;
        let mut gfx_sub = 1u64;
        for i in 1..slice.len() {
            let prev = &slice[i - 1];
            let cur = &slice[i];

            let cs_same_prev = stage_ud_eq(cs_ud, prev.graphics, cur.graphics);
            if !cs_same_prev {
                cs_sub += 1;
                let (c, t, d) = stage_ud_diff_kinds(cs_ud, prev.graphics, cur.graphics);
                out.cs_diff_const += u64::from(c);
                out.cs_diff_table += u64::from(t);
                out.cs_diff_desc += u64::from(d);
                let h = hash_stage_ud(cs_ud, cur.graphics);
                let seen = uniq_cs[..uniq_cs_len]
                    .iter()
                    .any(|&(uh, idx)| uh == h && stage_ud_eq(cs_ud, slice[idx].graphics, cur.graphics));
                if !seen && uniq_cs_len < MAX_MERGE_RECORDS {
                    uniq_cs[uniq_cs_len] = (h, i);
                    uniq_cs_len += 1;
                }
            }

            let gfx_same_prev = stage_ud_eq(gfx_ud, prev.graphics, cur.graphics);
            if !gfx_same_prev {
                let (c, t, d) = stage_ud_diff_kinds(gfx_ud, prev.graphics, cur.graphics);
                out.gfx_diff_const += u64::from(c);
                out.gfx_diff_table += u64::from(t);
                out.gfx_diff_desc += u64::from(d);
                let h = hash_stage_ud(gfx_ud, cur.graphics);
                let seen = uniq_gfx[..uniq_gfx_len]
                    .iter()
                    .any(|&(uh, idx)| uh == h && stage_ud_eq(gfx_ud, slice[idx].graphics, cur.graphics));
                if !seen && uniq_gfx_len < MAX_MERGE_RECORDS {
                    uniq_gfx[uniq_gfx_len] = (h, i);
                    uniq_gfx_len += 1;
                }
            }

            let st_same_prev = prev.state == cur.state;
            if !st_same_prev {
                let seen = uniq_st[..uniq_st_len].iter().any(|&idx| slice[idx].state == cur.state);
                if !seen && uniq_st_len < MAX_MERGE_RECORDS {
                    uniq_st[uniq_st_len] = i;
                    uniq_st_len += 1;
                }
            }

            if !gfx_same_prev || !st_same_prev {
                gfx_sub += 1;
            }
        }

        out.distinct_cs_ud += uniq_cs_len as u64;
        out.distinct_gfx_ud += uniq_gfx_len as u64;
        out.distinct_state += uniq_st_len as u64;
        out.cs_subruns += cs_sub;
        out.gfx_subruns += gfx_sub;
        if uniq_cs_len == 1 {
            out.const_cs_runs += 1;
            out.const_cs_recs += run_total_recs;
        }
        if uniq_gfx_len == 1 && uniq_st_len == 1 {
            out.const_gfx_runs += 1;
            out.const_gfx_recs += run_total_recs;
        }
    };

    for i in 1..items.len() {
        let prev = &items[i - 1];
        let cur = &items[i];
        let same_pipe = cur.pipeline == prev.pipeline && cur.heaps == prev.heaps;
        let mut can_append = false;
        if same_pipe {
            let cs_non_ud = stage_non_ud_eq(cur.cs_cbvs, cur.cs_srvs, cur.cs_uavs, prev.graphics, cur.graphics);
            let gfx_non_ud =
                stage_non_ud_eq(cur.gfx_cbvs, cur.gfx_srvs, cur.gfx_uavs, prev.graphics, cur.graphics);
            if !cs_non_ud {
                out.non_ud_breaks_cs += 1;
            }
            if !gfx_non_ud {
                out.non_ud_breaks_gfx += 1;
            }
            let fits_rec = (run_recs + cur.records) as usize <= MAX_MERGE_RECORDS;
            let fits_dir = run_dir + cur.direct_groups.unwrap_or(0) <= cur.capacity;
            if cs_non_ud && gfx_non_ud {
                if !fits_rec {
                    out.rec_cap_breaks += 1;
                } else if fits_dir {
                    let mut tmp_bufs = run_bufs;
                    let mut tmp_len = run_buf_len;
                    if add_buf(&mut tmp_bufs, &mut tmp_len, cur.args_buf)
                        && add_buf(&mut tmp_bufs, &mut tmp_len, cur.count_buf)
                    {
                        run_bufs = tmp_bufs;
                        run_buf_len = tmp_len;
                        run_recs += cur.records;
                        run_dir += cur.direct_groups.unwrap_or(0);
                        can_append = true;
                    } else {
                        out.buf_cap_breaks += 1;
                    }
                }
            }
        }
        if !can_append {
            finish_run(&items[run_start..i], &mut out);
            run_start = i;
            run_recs = cur.records;
            run_dir = cur.direct_groups.unwrap_or(0);
            run_buf_len = 0;
            let _ = add_buf(&mut run_bufs, &mut run_buf_len, cur.args_buf);
            let _ = add_buf(&mut run_bufs, &mut run_buf_len, cur.count_buf);
        }
    }
    finish_run(&items[run_start..], &mut out);
    out
}

#[cfg(feature = "diagnostics")]
fn record_ei_flat_census(batch: &[BatchedMesh]) {
    if batch.is_empty() {
        return;
    }
    let mut items: Vec<CensusItem<'_>> = Vec::with_capacity(batch.len());
    for it in batch {
        let Some(p) = crate::pipeline::host_pipeline(it.pipeline as This) else {
            continue;
        };
        let Some(f) = &p.fallback else { continue };
        let Some(s0) = p.stages.first() else { continue };
        let t0 = s0.translated();
        let (gfx_ud, gfx_ud_dwords, gfx_cbvs, gfx_srvs, gfx_uavs) = match p.stages.get(1) {
            Some(s1) => (
                s1.translated().host.user_data.as_slice(),
                s1.user_data.map_or(0, |(_, d)| d),
                s1.root_cbvs.as_slice(),
                s1.root_srvs.as_slice(),
                s1.root_uavs.as_slice(),
            ),
            None => (&[][..], 0, &[][..], &[][..], &[][..]),
        };
        items.push(CensusItem {
            pipeline: it.pipeline,
            heaps: it.heaps,
            state: &it.state,
            graphics: &it.graphics,
            records: it.records,
            direct_groups: it.direct_groups,
            capacity: it.regions.capacity,
            args_buf: it.args_buf.as_ref().map(|b| b.as_raw() as usize),
            count_buf: it.count_buf.as_ref().map(|b| b.as_raw() as usize),
            cs_ud: t0.host.user_data.as_slice(),
            cs_ud_dwords: s0.user_data.map_or(0, |(_, d)| d),
            cs_cbvs: s0.root_cbvs.as_slice(),
            cs_srvs: s0.root_srvs.as_slice(),
            cs_uavs: s0.root_uavs.as_slice(),
            gfx_ud,
            gfx_ud_dwords,
            gfx_cbvs,
            gfx_srvs,
            gfx_uavs,
            expanded: f.expanded,
        });
    }
    let c = analyze_ei_flat_census(&items);
    if c.runs == 0 {
        return;
    }
    EI_FLAT_BOX[0].fetch_add(c.runs, Ordering::Relaxed);
    EI_FLAT_BOX[1].fetch_add(c.records, Ordering::Relaxed);
    EI_FLAT_BOX[2].fetch_add(c.distinct_cs_ud, Ordering::Relaxed);
    EI_FLAT_BOX[3].fetch_add(c.distinct_gfx_ud, Ordering::Relaxed);
    EI_FLAT_BOX[4].fetch_add(c.gfx_subruns, Ordering::Relaxed);

    let add = |i: usize, v: u64| {
        if v != 0 {
            EI_FLAT_LOG[i].fetch_add(v, Ordering::Relaxed);
        }
    };
    add(0, c.runs);
    add(1, c.records);
    add(2, c.calls);
    add(3, c.distinct_cs_ud);
    add(4, c.distinct_gfx_ud);
    add(5, c.distinct_state);
    add(6, c.cs_subruns);
    add(7, c.gfx_subruns);
    add(8, c.const_cs_runs);
    add(9, c.const_cs_recs);
    add(10, c.const_gfx_runs);
    add(11, c.const_gfx_recs);
    add(12, c.gfx_ud_zero_recs);
    add(13, c.non_ud_breaks_cs);
    add(14, c.non_ud_breaks_gfx);
    add(15, c.buf_cap_breaks);
    add(16, c.rec_cap_breaks);
    add(17, c.cs_diff_const);
    add(18, c.cs_diff_table);
    add(19, c.cs_diff_desc);
    add(20, c.gfx_diff_const);
    add(21, c.gfx_diff_table);
    add(22, c.gfx_diff_desc);
    EI_FLAT_LOG[23].fetch_max(c.cs_ud_max_dw, Ordering::Relaxed);
    EI_FLAT_LOG[24].fetch_max(c.gfx_ud_max_dw, Ordering::Relaxed);
    add(25, c.batch_pipe_runs);
    add(26, c.batch_unique_pipes);
    add(27, c.direct_recs);
    add(28, c.multi_rec_calls);
    add(29, c.expanded_recs);
}

pub(crate) fn take_async_mesh_box() -> (u64, u64) {
    (
        ASYNC_MESH_BOX[0].swap(0, Ordering::Relaxed),
        ASYNC_MESH_BOX[1].swap(0, Ordering::Relaxed),
    )
}

pub(crate) fn take_async_mesh_log() -> [u64; 3] {
    [0, 1, 2].map(|i| ASYNC_MESH_LOG[i].swap(0, Ordering::Relaxed))
}

pub(crate) fn note_async_overlapped(batches: u64, overlapped: u64) {
    ASYNC_MESH_BOX[0].fetch_add(batches, Ordering::Relaxed);
    ASYNC_MESH_BOX[1].fetch_add(overlapped, Ordering::Relaxed);
    ASYNC_MESH_LOG[0].fetch_add(batches, Ordering::Relaxed);
    ASYNC_MESH_LOG[1].fetch_add(overlapped, Ordering::Relaxed);
}

/// Per-present counters for `ms_vs` in the overlay box: `[vs_calls, fallback_calls]`.
static MS_VS_BOX: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
/// Per-5s counters for `ms_vs` in `run.log`: `[vs_calls, fallback_calls]`.
static MS_VS_LOG: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

pub(crate) fn take_ms_vs_box() -> (u64, u64) {
    (
        MS_VS_BOX[0].swap(0, Ordering::Relaxed),
        MS_VS_BOX[1].swap(0, Ordering::Relaxed),
    )
}

pub(crate) fn take_ms_vs_log() -> [u64; 2] {
    [0, 1].map(|i| MS_VS_LOG[i].swap(0, Ordering::Relaxed))
}

fn ms_vs_on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::ms_vs()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_MS_VS").is_some_and(|v| v != "0"))
    }
}

fn async_mesh_on() -> bool {
    if crate::host::timing_active() {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    {
        crate::live::async_mesh()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_ASYNC_MESH").is_some_and(|v| v != "0"))
    }
}

struct AsyncComputeBind {
    heaps: Vec<Option<ID3D12DescriptorHeap>>,
    heaps_key: [usize; 2],
    user_data: Option<(u32, Vec<u32>)>,
    cbvs: Vec<(u32, u64)>,
    srvs: Vec<(u32, u64)>,
    view_addresses: Option<(u32, u64)>,
}

fn ei_merge_mode() -> u32 {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::ei_merge()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static MODE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            std::env::var("VICTORY_EI_MERGE")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .unwrap_or(0)
        })
    }
}

fn ei_flat_mode() -> u32 {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::ei_flat()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static MODE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            std::env::var("VICTORY_EI_FLAT")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .unwrap_or(0)
        })
    }
}

fn ei_flat_sort_mode() -> u32 {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::ei_flat_sort()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static MODE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            std::env::var("VICTORY_EI_FLAT_SORT")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .unwrap_or(0)
        })
    }
}

/// Per-present overlay counters for `ei_flat_sort`: `[runs_before, runs_after]`.
static EI_FLAT_SORT_BOX: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
/// Per-5s log counters for `ei_flat_sort`.
static EI_FLAT_SORT_LOG: [AtomicU64; 20] = [const { AtomicU64::new(0) }; 20];

#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct EiFlatSortLog {
    pub(crate) runs_before: u64,
    pub(crate) runs_after: u64,
    pub(crate) flat_runs: u64,
    pub(crate) flat_recs: u64,
    pub(crate) kept_blend: u64,
    pub(crate) kept_depth: u64,
    pub(crate) kept_depth_le: u64,
    pub(crate) kept_depth_ro_eq: u64,
    pub(crate) kept_stencil: u64,
    pub(crate) kept_uav: u64,
    pub(crate) kept_uav_root: u64,
    pub(crate) kept_uav_heap: u64,
    pub(crate) kept_uav_mem: u64,
    pub(crate) kept_uav_used: u64,
    pub(crate) kept_uav_rov: u64,
    pub(crate) allowed_view_marks: u64,
    pub(crate) kept_query: u64,
    pub(crate) kept_rt: u64,
    pub(crate) kept_notflat: u64,
    pub(crate) recs64_breaks: u64,
}

pub(crate) fn take_ei_flat_sort_box() -> (u64, u64) {
    (
        EI_FLAT_SORT_BOX[0].swap(0, Ordering::Relaxed),
        EI_FLAT_SORT_BOX[1].swap(0, Ordering::Relaxed),
    )
}

pub(crate) fn take_ei_flat_sort_log() -> EiFlatSortLog {
    let take = |i: usize| EI_FLAT_SORT_LOG[i].swap(0, Ordering::Relaxed);
    EiFlatSortLog {
        runs_before: take(0),
        runs_after: take(1),
        flat_runs: take(2),
        flat_recs: take(3),
        kept_blend: take(4),
        kept_depth: take(5),
        kept_depth_le: take(6),
        kept_depth_ro_eq: take(7),
        kept_stencil: take(8),
        kept_uav: take(9),
        kept_query: take(10),
        kept_rt: take(11),
        kept_notflat: take(12),
        recs64_breaks: take(13),
        kept_uav_root: take(14),
        kept_uav_heap: take(15),
        kept_uav_mem: take(16),
        kept_uav_used: take(17),
        kept_uav_rov: take(18),
        allowed_view_marks: take(19),
    }
}

#[derive(Clone, Copy)]
struct SortItemMeta {
    pipeline: usize,
    heaps: [usize; 2],
    flat_ready: bool,
    sort_block: u8,
    uav_reason: u8,
    rt_sig: (u32, i32),
    query_epoch: u64,
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct SortReorderCounts {
    kept_blend: u64,
    kept_depth: u64,
    kept_depth_le: u64,
    kept_depth_ro_eq: u64,
    kept_stencil: u64,
    kept_uav: u64,
    kept_uav_root: u64,
    kept_uav_heap: u64,
    kept_uav_mem: u64,
    kept_uav_used: u64,
    kept_uav_rov: u64,
    allowed_view_marks: u64,
    kept_query: u64,
    kept_rt: u64,
    kept_notflat: u64,
}

/// Computes a provably order-preserving index permutation for `items` under
/// `ei_flat_sort`: contiguous runs of order-independent, flat-ready items
/// sharing the same query epoch and RT signature are stably bucketed by
/// `(pipeline, heaps, state)` in first-seen order, while any order-dependent
/// or non-flat item stays in place as a full ordering fence.
fn reorder_batch_indices<T>(
    items: &[T],
    meta_of: impl Fn(&T) -> SortItemMeta,
    state_eq: impl Fn(&T, &T) -> bool,
    mode: u32,
    per_item_state: bool,
) -> (Vec<usize>, SortReorderCounts) {
    use crate::pipeline::host::{
        SORT_BLOCK_BLEND, SORT_BLOCK_DEPTH, SORT_BLOCK_DEPTH_EQ_RO, SORT_BLOCK_DEPTH_LE,
        SORT_BLOCK_STENCIL, SORT_BLOCK_UAV, UAV_REASON_HEAP, UAV_REASON_MEM, UAV_REASON_ROOT,
        UAV_REASON_ROV, UAV_REASON_USED, UAV_REASON_VIEW_MARKS,
    };
    let active_mask = if mode >= 2 {
        SORT_BLOCK_BLEND | SORT_BLOCK_DEPTH | SORT_BLOCK_STENCIL | SORT_BLOCK_UAV
    } else {
        SORT_BLOCK_BLEND
            | SORT_BLOCK_DEPTH
            | SORT_BLOCK_STENCIL
            | SORT_BLOCK_UAV
            | SORT_BLOCK_DEPTH_LE
            | SORT_BLOCK_DEPTH_EQ_RO
    };
    let metas: Vec<SortItemMeta> = items.iter().map(&meta_of).collect();
    let mut out = Vec::with_capacity(items.len());
    let mut seg: Vec<usize> = Vec::new();
    let mut seg_query = 0u64;
    let mut seg_rt = (0u32, 0i32);
    let mut counts = SortReorderCounts::default();

    let flush_seg = |seg: &mut Vec<usize>, out: &mut Vec<usize>| {
        if seg.len() <= 1 {
            out.append(seg);
            return;
        }
        let mut buckets: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut by_key: std::collections::HashMap<(usize, [usize; 2]), Vec<usize>> =
            std::collections::HashMap::new();
        for &idx in seg.iter() {
            let m = metas[idx];
            let key = (m.pipeline, m.heaps);
            let slot = by_key.entry(key).or_default();
            let found = if per_item_state {
                slot.iter()
                    .copied()
                    .find(|&b| state_eq(&items[buckets[b].0], &items[idx]))
            } else {
                slot.first().copied()
            };
            if let Some(b) = found {
                buckets[b].1.push(idx);
            } else {
                let b = buckets.len();
                buckets.push((idx, vec![idx]));
                slot.push(b);
            }
        }
        for (_, mut idxs) in buckets {
            out.append(&mut idxs);
        }
        seg.clear();
    };

    for (i, &m) in metas.iter().enumerate() {
        if !m.flat_ready {
            flush_seg(&mut seg, &mut out);
            out.push(i);
            counts.kept_notflat += 1;
            continue;
        }
        let blocked = m.sort_block & active_mask;
        if blocked != 0 {
            flush_seg(&mut seg, &mut out);
            out.push(i);
            if blocked & SORT_BLOCK_BLEND != 0 {
                counts.kept_blend += 1;
            } else if blocked & SORT_BLOCK_UAV != 0 {
                counts.kept_uav += 1;
                if m.uav_reason & UAV_REASON_ROOT != 0 {
                    counts.kept_uav_root += 1;
                }
                if m.uav_reason & UAV_REASON_HEAP != 0 {
                    counts.kept_uav_heap += 1;
                }
                if m.uav_reason & UAV_REASON_MEM != 0 {
                    counts.kept_uav_mem += 1;
                }
                if m.uav_reason & UAV_REASON_USED != 0 {
                    counts.kept_uav_used += 1;
                }
                if m.uav_reason & UAV_REASON_ROV != 0 {
                    counts.kept_uav_rov += 1;
                }
            } else if blocked & SORT_BLOCK_STENCIL != 0 {
                counts.kept_stencil += 1;
            } else if blocked & SORT_BLOCK_DEPTH != 0 {
                counts.kept_depth += 1;
            } else if blocked & SORT_BLOCK_DEPTH_LE != 0 {
                counts.kept_depth_le += 1;
            } else if blocked & SORT_BLOCK_DEPTH_EQ_RO != 0 {
                counts.kept_depth_ro_eq += 1;
            }
            continue;
        }
        if m.uav_reason & UAV_REASON_VIEW_MARKS != 0 {
            counts.allowed_view_marks += 1;
        }
        if !seg.is_empty() {
            if m.query_epoch != seg_query {
                flush_seg(&mut seg, &mut out);
                counts.kept_query += 1;
            } else if m.rt_sig != seg_rt {
                flush_seg(&mut seg, &mut out);
                counts.kept_rt += 1;
            }
        }
        if seg.is_empty() {
            seg_query = m.query_epoch;
            seg_rt = m.rt_sig;
        }
        seg.push(i);
    }
    flush_seg(&mut seg, &mut out);
    (out, counts)
}

/// Per-present `ei_flat=1` runtime counters for the overlay box: `[flat_runs, flat_recs, fb_recs]`.
static EI_FLAT_RUN_BOX: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
/// Per-5s `ei_flat=1` runtime counters for `run.log`: `[flat_runs, flat_recs, fb_recs]`.
static EI_FLAT_RUN_LOG: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

pub(crate) fn take_ei_flat_run_box() -> (u64, u64, u64) {
    (
        EI_FLAT_RUN_BOX[0].swap(0, Ordering::Relaxed),
        EI_FLAT_RUN_BOX[1].swap(0, Ordering::Relaxed),
        EI_FLAT_RUN_BOX[2].swap(0, Ordering::Relaxed),
    )
}

pub(crate) fn take_ei_flat_run_log() -> [u64; 3] {
    [0, 1, 2].map(|i| EI_FLAT_RUN_LOG[i].swap(0, Ordering::Relaxed))
}

struct MergeRun {
    pipeline: usize,
    heaps: [usize; 2],
    state: ItemState,
    regions: crate::mesh_indirect::Regions,
    index_bytes: u32,
    total_records: u32,
    direct_groups_sum: u32,
    all_same_roots: bool,
    cs_ud_dwords: u32,
    gfx_ud_dwords: u32,
    draws_off: u32,
    commands_len: u64,
    buf_slots: Vec<(usize, u64)>,
    items: Vec<BatchedMesh>,
    data: Option<crate::host::ScratchRegion>,
    commands: Option<crate::host::ScratchRegion>,
    meta_ptr: usize,
    use_ms_vs: bool,
    use_flat: bool,
}

fn buf_span_fits_u32(buf: &ID3D12Resource, gpu_va: u64, span: u64) -> bool {
    // SAFETY: a live buffer.
    let base = unsafe { buf.GetGPUVirtualAddress() };
    gpu_va
        .checked_sub(base)
        .and_then(|off| off.checked_add(span))
        .is_some_and(|end| end <= u64::from(u32::MAX))
}

fn can_merge_ud_pipeline(
    p: &HostPipeline,
    f: &crate::pipeline::host::MeshFallback,
) -> bool {
    let Some(sigs) = &f.signatures else {
        return false;
    };
    let ms_ok = p
        .stages
        .first()
        .and_then(|s| s.user_data)
        .is_none_or(|(_, d)| d == 0 || sigs.compute_ud.is_some());
    let ps_ok = p
        .stages
        .get(1)
        .and_then(|s| s.user_data)
        .is_none_or(|(_, d)| d == 0 || sigs.draw_ud.is_some());
    ms_ok && ps_ok
}

fn same_non_ud_roots(p: &HostPipeline, a: &[Root], b: &[Root]) -> bool {
    fn at(r: &[Root], slot: u8) -> &Root {
        r.get(usize::from(slot)).unwrap_or(&Root::None)
    }
    for stage in &p.stages {
        for &(slot, _) in &stage.root_cbvs {
            if at(a, slot) != at(b, slot) {
                return false;
            }
        }
        for &(slot, _) in &stage.root_srvs {
            if slot != victory_shader::emit::VIEW_STRIDES && at(a, slot) != at(b, slot) {
                return false;
            }
        }
        for &(slot, _) in &stage.root_uavs {
            if at(a, slot) != at(b, slot) {
                return false;
            }
        }
    }
    true
}

/// (rx580-main-fps) Where non-empty mesh batches were flushed (caller
/// `file:line`), counted since last taken (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) static BATCH_BREAKS: std::sync::Mutex<Option<std::collections::HashMap<String, u64>>> =
    std::sync::Mutex::new(None);

fn mesh_batch_max() -> u32 {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::mesh_batch()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static MAX: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *MAX.get_or_init(|| match std::env::var("VICTORY_MESH_BATCH").as_deref() {
            Ok("1" | "on" | "true") => 8,
            Ok(v) => v.trim().parse::<u32>().ok().filter(|&n| (2..=32).contains(&n)).unwrap_or(0),
            Err(_) => 0,
        })
    }
}

/// Fixed-function state the title set, as it set it.
#[derive(Default)]
struct Fixed {
    viewports: Option<Vec<D3D12_VIEWPORT>>,
    scissors: Option<Vec<RECT>>,
    blend_factor: Option<Option<[f32; 4]>>,
    stencil_ref: Option<u32>,
    /// Render target and depth view handles.
    targets: Option<(Vec<u64>, u64)>,
    topology: bool,
}

impl Drop for State {
    fn drop(&mut self) {
        for &(heap, first, n) in &self.dynamic {
            match (heap, crate::memory::heap()) {
                (MEMORY_HEAP, Some(ours)) => ours.release(first, n),
                _ => crate::descriptor::release_dynamic(heap, first, n),
            }
        }
    }
}

/// The key of our own view heap (`crate::memory::heap`) among the title's.
const MEMORY_HEAP: usize = crate::memory::OURS;

/// Dynamic slots taken at a time for root views.
const ROOT_VIEW_RUN: u32 = 256;

/// Dynamic slots taken for root views ([`State::root_view`]) since the last
/// call.
pub(crate) fn take_root_view_slots() -> u64 {
    ROOT_VIEW_SLOTS.swap(0, Ordering::Relaxed)
}
static ROOT_VIEW_SLOTS: AtomicU64 = AtomicU64::new(0);

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Marks the last traced draw as not run on the host, counts it by why
/// (the reason [`not_run`] gave, if its pipeline has a host one) and notes
/// it in the list (diagnostics).
#[cfg(feature = "diagnostics")]
fn dropped(list: &HostList, pipeline: usize, kind: &str) {
    let why = NOT_RUN.with(|w| w.replace(""));
    if why.is_empty() || crate::pipeline::host_pipeline(pipeline as This).is_none() {
        crate::pipeline::note_drop(pipeline as This);
    } else {
        crate::pipeline::note_why(format!("{kind}: {why} {}", crate::pipeline::shaders_of(pipeline as This)));
    }
    list.note_op(|| format!("DROPPED {kind} ({why}) {}", crate::pipeline::shaders_of(pipeline as This)));
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// Why the draw or dispatch this thread last prepared cannot run.
    static NOT_RUN: std::cell::Cell<&'static str> = const { std::cell::Cell::new("") };
}

/// Notes why the draw or dispatch being prepared cannot run (diagnostics).
fn not_run(why: &'static str) {
    #[cfg(feature = "diagnostics")]
    NOT_RUN.with(|w| w.set(why));
    #[cfg(not(feature = "diagnostics"))]
    let _ = why;
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// Whether draws/dispatches whose shader asks for a root view that was not
/// set (or lies outside title buffers) still run with offset 0 and a null raw
/// view instead of being dropped (`VICTORY_ROOT_VIEW_LENIENT=1`; off).
/// Matches the older rx580-fps fork behaviour.
fn root_view_lenient() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::root_view_lenient()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_ROOT_VIEW_LENIENT").is_some_and(|v| v != "0"))
    }
}

#[cfg(feature = "diagnostics")]
fn mesh_allowed(p: &HostPipeline) -> bool {
    if crate::live::mesh_test_mode() == 0 {
        return true;
    }
    p.stages
        .first()
        .is_none_or(|s| crate::live::mesh_hash_allowed(&s.shader.hash))
}

#[cfg(not(feature = "diagnostics"))]
fn mesh_allowed(_p: &HostPipeline) -> bool {
    true
}

/// Logs the first 64 distinct `(pipeline, slot, root_kind)` cases where a
/// root view offset or descriptor could not be resolved.
fn note_missing_root_view(pipeline: &str, slot: u8, root: Option<&Root>, where_: &'static str) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: Mutex<Option<HashSet<(String, u8, &'static str, &'static str)>>> = Mutex::new(None);
    let kind = match root {
        None | Some(Root::None) => "None",
        Some(Root::Table(_)) => "Table",
        Some(Root::Constants(_)) => "Constants",
        Some(Root::View(0)) => "View(0)",
        Some(Root::View(_)) => "View(outside)",
    };
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let set = seen.get_or_insert_with(HashSet::new);
    if set.len() < 64 && set.insert((pipeline.to_owned(), slot, kind, where_)) {
        let addr = match root {
            Some(&Root::View(a)) | Some(&Root::Table(a)) => a,
            _ => 0,
        };
        tracing::info!(
            pipeline,
            slot,
            root = kind,
            addr = format_args!("{addr:#x}"),
            where_,
            lenient = root_view_lenient(),
            "missing root view"
        );
    }
}

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory. What shaders write through a root UAV goes back
/// to title memory after the submission.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB,
/// other views as 1 MiB (both cut at their buffer's end).
fn root_view(list: &HostList, address: u64, srv: bool, uav: bool) -> Option<u64> {
    let shadow = crate::shadow::find(address, 1)?;
    let len = shadow
        .left(address)
        .min(if srv || uav { 1 << 20 } else { 1 << 16 });
    let gpu = shadow.gpu(address);
    if srv || uav || gpu % 256 == 0 {
        shadow.refresh(list, address, len);
        if uav {
            // A host root descriptor: no heap view, so its writes are not
            // marked.
            shadow.gpu_writes(list, address, len, false);
        }
        return Some(gpu);
    }
    if crate::host::gpu_root_cbv_on()
        && let Some(dst_gpu) = list.gpu_cbv_copy(&shadow, address, len)
    {
        return Some(dst_gpu);
    }
    let (gpu, to) = list.scratch(len)?;
    list.defer_fill(to, address as *const u8, len as usize);
    Some(gpu)
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

impl State {
    pub(crate) fn reset(&mut self, pipeline: This) {
        *self = State::default();
        self.pipeline = pipeline as usize;
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        if self.fixed.topology && self.topology == topology {
            return;
        }
        #[cfg(feature = "diagnostics")]
        let (t_all, batch_len) = (crate::live::diag_timers().then(std::time::Instant::now), self.mesh_batch.len());
        #[cfg(feature = "diagnostics")]
        let t_fl = (t_all.is_some() && batch_len > 0).then(std::time::Instant::now);
        self.flush_mesh_batch(list);
        #[cfg(feature = "diagnostics")]
        let flush_ns = t_fl.map_or(0, |t| t.elapsed().as_nanos() as u64);
        self.set_topology_raw(list, topology);
        #[cfg(feature = "diagnostics")]
        if let Some(t_all) = t_all {
            let total_ns = t_all.elapsed().as_nanos() as u64;
            if flush_ns > 0 {
                crate::copystat::state_sub_ns(crate::copystat::StateSub::FlushMesh, flush_ns);
            }
            crate::copystat::state_sub_ns(
                crate::copystat::StateSub::Topology,
                total_ns.saturating_sub(flush_ns),
            );
            crate::copystat::note_rec_spike("topology", total_ns / 1000, flush_ns / 1000, batch_len);
        }
    }

    fn set_topology_raw(&mut self, list: &HostList, topology: u32) {
        self.topology = topology;
        self.fixed.topology = true;
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "console topology drawn as a triangle list");
                4
            }
            t => t,
        };
        // SAFETY: an open list.
        unsafe {
            list.list
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
    }

    /// Marks a `BeginQuery`/`EndQuery` boundary on this list so `ei_flat_sort`
    /// never reorders mesh-fallback draws across it.
    pub(crate) fn note_query(&mut self) {
        self.query_epoch = self.query_epoch.wrapping_add(1);
    }

    /// Fixed-function state, straight onto the host list (and kept for the
    /// list's next segment).
    pub(crate) fn viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        if self.fixed.viewports.as_deref() == Some(viewports) {
            return;
        }
        #[cfg(feature = "diagnostics")]
        let (t_all, batch_len) = (crate::live::diag_timers().then(std::time::Instant::now), self.mesh_batch.len());
        #[cfg(feature = "diagnostics")]
        let mut flush_ns = 0u64;
        if !batch_state() {
            #[cfg(feature = "diagnostics")]
            let t_fl = (t_all.is_some() && batch_len > 0).then(std::time::Instant::now);
            self.flush_mesh_batch(list);
            #[cfg(feature = "diagnostics")]
            if let Some(t_fl) = t_fl {
                flush_ns = t_fl.elapsed().as_nanos() as u64;
            }
        }
        self.fixed.viewports = Some(viewports.to_vec());
        // SAFETY: an open list.
        unsafe { list.list.RSSetViewports(viewports) };
        #[cfg(feature = "diagnostics")]
        if let Some(t_all) = t_all {
            let total_ns = t_all.elapsed().as_nanos() as u64;
            if flush_ns > 0 {
                crate::copystat::state_sub_ns(crate::copystat::StateSub::FlushMesh, flush_ns);
            }
            crate::copystat::state_sub_ns(
                crate::copystat::StateSub::Viewports,
                total_ns.saturating_sub(flush_ns),
            );
            crate::copystat::note_rec_spike("viewports", total_ns / 1000, flush_ns / 1000, batch_len);
        }
    }

    pub(crate) fn scissors(&mut self, list: &HostList, rects: &[RECT]) {
        if self.fixed.scissors.as_deref() == Some(rects) {
            return;
        }
        #[cfg(feature = "diagnostics")]
        let (t_all, batch_len) = (crate::live::diag_timers().then(std::time::Instant::now), self.mesh_batch.len());
        #[cfg(feature = "diagnostics")]
        let mut flush_ns = 0u64;
        if !batch_state() {
            #[cfg(feature = "diagnostics")]
            let t_fl = (t_all.is_some() && batch_len > 0).then(std::time::Instant::now);
            self.flush_mesh_batch(list);
            #[cfg(feature = "diagnostics")]
            if let Some(t_fl) = t_fl {
                flush_ns = t_fl.elapsed().as_nanos() as u64;
            }
        }
        self.fixed.scissors = Some(rects.to_vec());
        // SAFETY: an open list.
        unsafe { list.list.RSSetScissorRects(rects) };
        #[cfg(feature = "diagnostics")]
        if let Some(t_all) = t_all {
            let total_ns = t_all.elapsed().as_nanos() as u64;
            if flush_ns > 0 {
                crate::copystat::state_sub_ns(crate::copystat::StateSub::FlushMesh, flush_ns);
            }
            crate::copystat::state_sub_ns(
                crate::copystat::StateSub::Scissors,
                total_ns.saturating_sub(flush_ns),
            );
            crate::copystat::note_rec_spike("scissors", total_ns / 1000, flush_ns / 1000, batch_len);
        }
    }

    pub(crate) fn blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        if self.fixed.blend_factor == Some(factor.copied()) {
            return;
        }
        #[cfg(feature = "diagnostics")]
        let (t_all, batch_len) = (crate::live::diag_timers().then(std::time::Instant::now), self.mesh_batch.len());
        #[cfg(feature = "diagnostics")]
        let mut flush_ns = 0u64;
        if !batch_state() {
            #[cfg(feature = "diagnostics")]
            let t_fl = (t_all.is_some() && batch_len > 0).then(std::time::Instant::now);
            self.flush_mesh_batch(list);
            #[cfg(feature = "diagnostics")]
            if let Some(t_fl) = t_fl {
                flush_ns = t_fl.elapsed().as_nanos() as u64;
            }
        }
        self.fixed.blend_factor = Some(factor.copied());
        // SAFETY: an open list.
        unsafe { list.list.OMSetBlendFactor(factor) };
        #[cfg(feature = "diagnostics")]
        if let Some(t_all) = t_all {
            let total_ns = t_all.elapsed().as_nanos() as u64;
            if flush_ns > 0 {
                crate::copystat::state_sub_ns(crate::copystat::StateSub::FlushMesh, flush_ns);
            }
            crate::copystat::state_sub_ns(
                crate::copystat::StateSub::BlendFactor,
                total_ns.saturating_sub(flush_ns),
            );
            crate::copystat::note_rec_spike("blend", total_ns / 1000, flush_ns / 1000, batch_len);
        }
    }

    pub(crate) fn stencil_ref(&mut self, list: &HostList, reference: u32) {
        if self.fixed.stencil_ref == Some(reference) {
            return;
        }
        #[cfg(feature = "diagnostics")]
        let (t_all, batch_len) = (crate::live::diag_timers().then(std::time::Instant::now), self.mesh_batch.len());
        #[cfg(feature = "diagnostics")]
        let mut flush_ns = 0u64;
        if !batch_state() {
            #[cfg(feature = "diagnostics")]
            let t_fl = (t_all.is_some() && batch_len > 0).then(std::time::Instant::now);
            self.flush_mesh_batch(list);
            #[cfg(feature = "diagnostics")]
            if let Some(t_fl) = t_fl {
                flush_ns = t_fl.elapsed().as_nanos() as u64;
            }
        }
        self.fixed.stencil_ref = Some(reference);
        // SAFETY: an open list.
        unsafe { list.list.OMSetStencilRef(reference) };
        #[cfg(feature = "diagnostics")]
        if let Some(t_all) = t_all {
            let total_ns = t_all.elapsed().as_nanos() as u64;
            if flush_ns > 0 {
                crate::copystat::state_sub_ns(crate::copystat::StateSub::FlushMesh, flush_ns);
            }
            crate::copystat::state_sub_ns(
                crate::copystat::StateSub::StencilRef,
                total_ns.saturating_sub(flush_ns),
            );
            crate::copystat::note_rec_spike("stencil", total_ns / 1000, flush_ns / 1000, batch_len);
        }
    }

    /// The title list goes on in a fresh host list (a segment after a wait,
    /// `crate::list`): the state it set is given to `list` again.
    ///
    /// Replayed: topology, viewports, scissors, blend factor, stencil
    /// reference, render targets and depth (set at once); heaps, root
    /// signatures, pipelines, root arguments, vertex and index buffers are
    /// set by the next draw or dispatch from what this state holds (the
    /// host caches are cleared). Made again in the new segment, so their
    /// submission-time work (refreshes, uploads) runs with it: fresh tables,
    /// root views and the title-memory page table. Not replayed, as nothing
    /// of it is on the host list: depth bounds and shading rate (ignored),
    /// queries (resolved with plain values), the 0x4a0 upload memory (the
    /// title list's own), texture states and twins (each segment has its
    /// own, made from the real states at its submission). Clears and copies
    /// are commands, recorded once in the segment they belong to.
    pub(crate) fn cut(&mut self, list: &HostList) {
        self.host_state_lost();
        self.fresh_tables.clear();
        self.root_slots.clear();
        self.readable_seen.clear();
        self.readable_epoch = 0;
        self.window = None;
        self.memory = None;
        let fixed = std::mem::take(&mut self.fixed);
        if fixed.topology {
            self.set_topology(list, self.topology);
        }
        if let Some(v) = &fixed.viewports {
            self.viewports(list, v);
        }
        if let Some(r) = &fixed.scissors {
            self.scissors(list, r);
        }
        if let Some(f) = fixed.blend_factor {
            self.blend_factor(list, f.as_ref());
        }
        if let Some(s) = fixed.stencil_ref {
            self.stencil_ref(list, s);
        }
        if let Some((targets, depth)) = &fixed.targets {
            self.set_targets(list, targets, *depth);
        }
    }

    /// Others recorded into the host list (`crate::external`): its heaps,
    /// root signatures and pipeline are set again before the next draw or
    /// dispatch.
    pub(crate) fn host_state_lost(&mut self) {
        // No title heaps (0) differ from what the host list has, too.
        (self.host_pipeline, self.host_roots, self.host_heaps) = (0, [0; 2], [usize::MAX; 2]);
    }

    /// Re-applies fixed-function state onto `list.list` right after an `async_mesh`
    /// `DIRECT` list split without triggering a recursive `flush_mesh_batch`.
    fn replay_fixed_after_split(&mut self, list: &HostList) {
        self.host_state_lost();
        if self.fixed.topology {
            self.set_topology_raw(list, self.topology);
        }
        // SAFETY: `list.list` is a freshly opened `DIRECT` command list.
        unsafe {
            if let Some(v) = &self.fixed.viewports {
                list.list.RSSetViewports(v);
            }
            if let Some(r) = &self.fixed.scissors {
                list.list.RSSetScissorRects(r);
            }
            if let Some(f) = self.fixed.blend_factor {
                list.list.OMSetBlendFactor(f.as_ref());
            }
            if let Some(s) = self.fixed.stencil_ref {
                list.list.OMSetStencilRef(s);
            }
            if let Some((handles, depth)) = &self.fixed.targets
                && let Some(host) = crate::host::host()
            {
                let mut rtvs = Vec::with_capacity(handles.len());
                for &h in handles {
                    if let Some(record) = crate::descriptor::rtv_record(h)
                        && let Some(texture) = crate::resource::host_resource(record.resource)
                    {
                        rtvs.push(host.rtv(&texture, record.desc().as_ref()));
                    }
                }
                let dsv = crate::descriptor::dsv_record(*depth).and_then(|record| {
                    let texture = crate::resource::host_resource(record.resource)?;
                    Some(host.dsv(&texture, record.depth_desc().as_ref()))
                });
                list.list.OMSetRenderTargets(
                    rtvs.len() as u32,
                    (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                    false,
                    dsv.as_ref().map(std::ptr::from_ref),
                );
            }
        }
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        #[cfg(feature = "diagnostics")]
        let t_all = crate::live::diag_timers().then(std::time::Instant::now);
        self.heaps = [0; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
        #[cfg(feature = "diagnostics")]
        if let Some(t_all) = t_all {
            let total_ns = t_all.elapsed().as_nanos() as u64;
            crate::copystat::state_sub_ns(crate::copystat::StateSub::Heaps, total_ns);
            crate::copystat::note_rec_spike("heaps", total_ns / 1000, 0, 0);
        }
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        set(self.roots(compute), slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        set(self.roots(compute), slot, Root::View(address));
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
            }
            c[offset as usize..end].copy_from_slice(values);
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i) {
                *slot = *v;
            }
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        for slot in self.vertex.iter_mut().skip(start as usize).take(count as usize) {
            *slot = VertexView::default();
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        self.index = view.copied().unwrap_or_default();
    }

    /// Render targets and depth, set on the host list at once.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        if self
            .fixed
            .targets
            .as_ref()
            .is_some_and(|(h, d)| h.as_slice() == handles && *d == depth)
        {
            return;
        }
        self.flush_mesh_batch(list);
        self.fixed.targets = Some((handles.to_vec(), depth));
        let Some(host) = crate::host::host() else {
            return;
        };
        self.targets.clear();
        let mut rtvs = Vec::new();
        for &h in handles {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                continue;
            };
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                continue;
            };
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(list, record.resource);
            rtvs.push(host.rtv(&texture, record.desc().as_ref()));
        }
        self.depth = 0;
        let dsv = crate::descriptor::dsv_record(depth).and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            self.depth = record.resource as usize;
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(list, record.resource);
            Some(host.dsv(&texture, record.depth_desc().as_ref()))
        });
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value, a root
    /// view's address (title memory).
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::View(address)), RootType::Descriptor) if dword < 2 => {
                (address >> (32 * dword)) as u32
            }
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// The host addresses of the bound view heap's title-memory page table
    /// and the list's page bitmap for it, set up on first use (the table
    /// names every host copy at each submission).
    fn memory_map(&mut self, list: &HostList) -> Option<(u64, u64)> {
        let heap = match self.heaps[0] {
            0 => MEMORY_HEAP,
            h => h,
        };
        if let Some((h, map)) = &self.memory
            && *h == heap
        {
            return Some((map.table, map.dirty));
        }
        let map = crate::memory::bind(list, heap)?;
        let out = (map.table, map.dirty);
        self.memory = Some((heap, map));
        Some(out)
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        self.prepare_for(list, indexed, false)
    }

    /// Ends any active clamped indirect argument window on `list`, returning
    /// its argument buffer to `COMMON` so later clamps can write it safely.
    pub(crate) fn end_window(&mut self, list: &HostList) {
        if let Some(w) = self.window.take()
            && w.list_ptr == std::ptr::from_ref(list) as usize
        {
            crate::indirect::done(list, &w.buffer);
        }
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            not_run("another kind of pipeline");
            return false;
        }
        // For mesh fallback Phase 3 (`p.pso` = fallback VS + PS), the fallback
        // vertex shader reads ONLY `t0`-`t2` in `MESH_OUT_SPACE` (bound after
        // `prepare_for`). Stage 0 (the mesh program) already ran in Phase 2 as
        // compute, so skip re-scanning its tables/root views/user data here.
        let stages = if mesh && p.fallback.is_some() {
            &p.stages[1..]
        } else {
            &p.stages[..]
        };
        if !self.bind_as(list, p, &p.pso, stages, false, false) {
            return false;
        }
        let l = &list.list;
        // Vertex buffers the input layout reads.
        let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
        let mut count = 0;
        for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
            if p.slots & 1 << slot == 0 {
                continue;
            }
            count = slot + 1;
            if v.address == 0 || v.size == 0 {
                continue;
            }
            let Some(shadow) = crate::shadow::find(v.address, u64::from(v.size)) else {
                continue;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            *view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size,
                StrideInBytes: v.stride,
            };
        }
        // SAFETY: an open list; the views name live host buffers.
        unsafe {
            if count > 0 {
                l.IASetVertexBuffers(0, Some(&views[..count]));
            }
        }
        if indexed {
            let v = self.index;
            let Some(shadow) = crate::shadow::find(v.address, u64::from(v.size)) else {
                not_run("index buffer outside title buffers");
                return false;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size,
                Format: DXGI_FORMAT(v.format as i32),
            };
            // SAFETY: an open list; the view names a live host buffer.
            unsafe { l.IASetIndexBuffer(Some(&view)) };
        }
        const RENDER_TARGET: u32 = 0x4;
        const DEPTH_WRITE: u32 = 0x10;
        for &t in &self.targets {
            crate::list::ensure_state(list, t as This, RENDER_TARGET);
        }
        if self.depth != 0 {
            crate::list::ensure_state(list, self.depth as This, DEPTH_WRITE);
        }
        // A depth copy of ours (`crate::twin`) ran a compute pipeline.
        if list.take_rebind() {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            (self.host_pipeline, self.host_roots[1]) = (p.pso.as_raw() as usize, 0);
        }
        true
    }

    /// Prepares `list` for drawing a mesh pipeline directly through `direct_vs_pso`
    /// (`ms_vs=1`), binding both Stage 0 (`space 8/9/10`) and Stage 1 (`space 0/1/2`)
    /// onto graphics root parameters of `p.root`.
    fn prepare_ms_vs(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        direct_vs_pso: &ID3D12PipelineState,
    ) -> bool {
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        if !self.bind_as(list, p, direct_vs_pso, &p.stages[..], false, false) {
            return false;
        }
        let l = &list.list;
        if let Some((table_param, bitmap_param)) = p.mesh_marks {
            let heap = match self.heaps[0] {
                0 => crate::memory::heap(),
                h => crate::descriptor::heap(h as This).host(),
            };
            let memory = p.stages.first().is_some_and(|s| s.memory.is_some());
            let (Some(table), Some(bitmap)) =
                (heap.and_then(|h| h.marks()), crate::shadow::view_writes(memory))
            else {
                return false;
            };
            list.keep(table);
            // SAFETY: open list, live mark table and bitmap.
            unsafe {
                l.SetGraphicsRootShaderResourceView(table_param, table.GetGPUVirtualAddress());
                l.SetGraphicsRootUnorderedAccessView(bitmap_param, bitmap);
            }
        }
        const RENDER_TARGET: u32 = 0x4;
        const DEPTH_WRITE: u32 = 0x10;
        for &t in &self.targets {
            crate::list::ensure_state(list, t as This, RENDER_TARGET);
        }
        if self.depth != 0 {
            crate::list::ensure_state(list, self.depth as This, DEPTH_WRITE);
        }
        if list.take_rebind() {
            // SAFETY: open list and live `direct_vs_pso`.
            unsafe { l.SetPipelineState(direct_vs_pso) };
            (self.host_pipeline, self.host_roots[1]) = (direct_vs_pso.as_raw() as usize, 0);
        }
        true
    }

    /// Prepares `list` for drawing a flattened mesh run (`ei_flat=1`) under
    /// `flat.root` + `flat.graphics` (`flat_vertex` + `flat_pixel`).
    fn prepare_flat_draw(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        flat: &crate::pipeline::host::FlatPipeline,
    ) -> bool {
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        let ps_stages = flat.stages.get(1..).unwrap_or(&[]);
        if !self.bind_as_with(
            list,
            &flat.root,
            &p.name,
            flat.marks,
            flat.mesh_marks,
            &flat.graphics,
            ps_stages,
            false,
            false,
        ) {
            return false;
        }
        const RENDER_TARGET: u32 = 0x4;
        const DEPTH_WRITE: u32 = 0x10;
        for &t in &self.targets {
            crate::list::ensure_state(list, t as This, RENDER_TARGET);
        }
        if self.depth != 0 {
            crate::list::ensure_state(list, self.depth as This, DEPTH_WRITE);
        }
        if list.take_rebind() {
            // SAFETY: open list and live `flat.graphics`.
            unsafe { list.list.SetPipelineState(&flat.graphics) };
            (self.host_pipeline, self.host_roots[1]) = (flat.graphics.as_raw() as usize, 0);
        }
        true
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a table it reads could
    /// not be made.
    fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        self.bind_as(list, p, &p.pso, &p.stages, compute, compute)
    }

    /// [`State::bind`] of `stages` with `pso`, reading the title's compute
    /// (`args_compute`) or graphics root arguments and setting them on the host's
    /// compute (`compute`) or graphics bindings: a mesh program run as
    /// compute reads the graphics arguments into the compute bindings.
    fn bind_as(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        pso: &ID3D12PipelineState,
        stages: &[crate::pipeline::host::Stage],
        args_compute: bool,
        compute: bool,
    ) -> bool {
        self.bind_as_with(
            list,
            &p.root,
            &p.name,
            p.marks,
            p.mesh_marks,
            pso,
            stages,
            args_compute,
            compute,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_as_with(
        &mut self,
        list: &HostList,
        root_sig: &ID3D12RootSignature,
        pipe_name: &str,
        p_marks: Option<(u32, u32)>,
        p_mesh_marks: Option<(u32, u32)>,
        pso: &ID3D12PipelineState,
        stages: &[crate::pipeline::host::Stage],
        args_compute: bool,
        compute: bool,
    ) -> bool {
        // What its shaders write is withheld only if the program uses title
        // memory and a list using it misses (`crate::memory::withholding`).
        let _writer = list.writer_uses_memory(stages.iter().any(|s| s.memory.is_some()));
        let l = &list.list;
        // A depth copy of ours (`crate::twin`) since the last one ran a
        // compute pipeline.
        if list.take_rebind() {
            (self.host_pipeline, self.host_roots[1]) = (0, 0);
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them. Title memory's views need a view heap: ours where
        // the title binds none (the BVH builder's dispatches may not).
        let memory_heap = self.heaps[0] == 0
            && stages.iter().any(|s| s.memory.is_some() || has_root_views(&s.translated().host));
        self.bind_heaps(list, memory_heap);
        let root = root_sig.as_raw() as usize;
        if self.host_roots[usize::from(compute)] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(root_sig);
                } else {
                    l.SetGraphicsRootSignature(root_sig);
                }
            }
            self.host_roots[usize::from(compute)] = root;
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != pso.as_raw() as usize {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(pso) };
            self.host_pipeline = pso.as_raw() as usize;
            if !indirect_keep_readable_on() || !list.holds_pipeline(self.host_pipeline) {
                list.used_pipeline(pipe_name);
                // The title may release the pipeline before it submits the list.
                list.keep(pso);
                list.keep(root_sig);
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::capture::binding(pipe_name);
        // The bound view heap's mark table and the bitmap shaders mark
        // their writes through views in (`crate::shadow::copy_back_marks`).
        // (rx580) A mesh program run as compute marks in the moved spaces
        // (`victory_shader::emit::MESH_COMPUTE_SPACES`): its own pair.
        let marks = if compute && !args_compute { p_mesh_marks } else { p_marks };
        if let Some((table_param, bitmap_param)) = marks {
            let heap = match self.heaps[0] {
                0 => crate::memory::heap(),
                h => crate::descriptor::heap(h as This).host(),
            };
            // Shaders using title memory mark in a bitmap of their own, held
            // back while their results are (`crate::memory::withholding`).
            let memory = stages.iter().any(|s| s.memory.is_some());
            let (Some(table), Some(bitmap)) = (heap.and_then(|h| h.marks()), crate::shadow::view_writes(memory)) else {
                once!("a shader marking its writes without a view heap: dropped");
                not_run("write marks without a view heap");
                return false;
            };
            list.keep(table);
            // SAFETY: an open list; the table lives while the list holds it,
            // the bitmap for good.
            unsafe {
                let table = table.GetGPUVirtualAddress();
                if compute {
                    l.SetComputeRootShaderResourceView(table_param, table);
                    l.SetComputeRootUnorderedAccessView(bitmap_param, bitmap);
                } else {
                    l.SetGraphicsRootShaderResourceView(table_param, table);
                    l.SetGraphicsRootUnorderedAccessView(bitmap_param, bitmap);
                }
            }
        }
        // Shaders taking views from the heap itself read (or write) views no
        // table names: everything the bound heap's views reach is brought up
        // to date at submission (`crate::bindless`).
        if stages.iter().any(|s| s.translated().host.heap) {
            let writes = stages.iter().any(|s| s.translated().host.heap_writes);
            if let Some(host) = (self.heaps[0] != 0)
                .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
                .flatten()
            {
                list.defer_heap(&host.viewed);
            }
            crate::bindless::note_draw(writes);
        }
        for stage in stages {
            let t = stage.translated();
            self.table_failed = false;
            let made = self.tables(list, &t.used, args_compute);
            // A depth copy of ours made readable a texture the tables hold
            // (`crate::twin`), with a compute pipeline: this one's again
            // (root arguments are set below).
            if list.take_rebind() {
                // SAFETY: an open list, a live root signature and pipeline.
                unsafe {
                    if compute {
                        l.SetComputeRootSignature(root_sig);
                    }
                    l.SetPipelineState(pso);
                }
                self.host_pipeline = pso.as_raw() as usize;
                self.host_roots[1] = if compute { root } else { 0 };
            }
            if self.table_failed {
                static DROPPED_TABLES: AtomicU64 = AtomicU64::new(0);
                let n = DROPPED_TABLES.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::warn!(
                        dropped = n,
                        "a draw or dispatch dropped: no dynamic slots for its tables"
                    );
                }
                not_run("no dynamic slots for its tables");
                return false;
            }
            // Root views a shader reads as title memory: the copies holding
            // their addresses go into the page table.
            let mut roots = Vec::new();
            if let Some((param, dwords)) = stage.user_data {
                let mut stack_values = [0u32; 64];
                let mut heap_values = Vec::new();
                let values: &mut [u32] = if (dwords as usize) <= stack_values.len() {
                    &mut stack_values[..dwords as usize]
                } else {
                    heap_values.resize(dwords as usize, 0);
                    &mut heap_values
                };
                for u in &t.host.user_data {
                    if u.root == RootType::Descriptor
                        && u.dword == 0
                        && let Some(Root::View(address)) =
                            self.roots_ref(args_compute).get(usize::from(u.slot))
                        && let Some(shadow) = crate::shadow::find(*address, 1)
                    {
                        let uav = t.used.iter().any(|r| {
                            r.slot == u.slot
                                && r.root == RootType::Descriptor
                                && r.kind == ResourceType::Uav
                        });
                        roots.push((*address, uav.then_some(shadow)));
                    }
                    let fresh = made
                        .iter()
                        .find(|m| m.0 == u.slot && u.root == RootType::Table);
                    values[u.index as usize] = match fresh {
                        Some(&(_, offset)) => offset,
                        None if u.dword == victory_shader::emit::ROOT_VIEW_OFFSET => {
                            // Where the root address lies in the copy its view shows.
                            let root = self.roots_ref(args_compute).get(usize::from(u.slot));
                            let offset = match root {
                                Some(&Root::View(address)) => crate::shadow::find(address, 1)
                                    .and_then(|s| u32::try_from(s.offset(address)).ok()),
                                _ => None,
                            };
                            match offset {
                                Some(offset) => offset,
                                None => {
                                    note_missing_root_view(pipe_name, u.slot, root, "offset");
                                    if root_view_lenient() {
                                        0
                                    } else {
                                        not_run("a root view's offset: no root view, or outside title buffers");
                                        return false;
                                    }
                                }
                            }
                        }
                        None if is_root_view(u) => {
                            let uav = u.dword == victory_shader::emit::ROOT_UAV_VIEW;
                            match self.root_view(list, args_compute, u.slot, uav, pipe_name) {
                                Some((slot, _)) => slot,
                                None => return false,
                            }
                        }
                        None => self.user_value(args_compute, u.slot, u.root, u.dword),
                    };
                }
                // SAFETY: an open list; `values` covers the parameter.
                unsafe {
                    if compute {
                        l.SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                    } else {
                        l.SetGraphicsRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                    }
                }
            }
            for (views, kind) in [(&stage.root_cbvs, 0), (&stage.root_srvs, 1), (&stage.root_uavs, 2)] {
                for &(slot, param) in views {
                    if kind == 1 && slot == victory_shader::emit::VIEW_STRIDES {
                        // The bound view heap's stride table; without one
                        // the shader would read an unbound root view.
                        let heap = (self.heaps[0] != 0)
                            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
                            .flatten();
                        let Some(table) = heap.and_then(|h| h.strides()) else {
                            once!("a shader reads view strides without a view heap: dropped");
                            not_run("view strides without a view heap");
                            return false;
                        };
                        list.keep(table);
                        // SAFETY: an open list; the table lives while the list
                        // holds it.
                        unsafe {
                            let gpu = table.GetGPUVirtualAddress();
                            if compute {
                                l.SetComputeRootShaderResourceView(param, gpu);
                            } else {
                                l.SetGraphicsRootShaderResourceView(param, gpu);
                            }
                        }
                        continue;
                    }
                    let Some(Root::View(address)) = self.roots_ref(args_compute).get(usize::from(slot))
                    else {
                        once!(slot, "a shader reads a root view the title did not set");
                        continue;
                    };
                    let Some(gpu) = root_view(list, *address, kind == 1, kind == 2) else {
                        continue;
                    };
                    // SAFETY: an open list; the address is in live memory.
                    unsafe {
                        match (compute, kind) {
                            (false, 0) => l.SetGraphicsRootConstantBufferView(param, gpu),
                            (false, 1) => l.SetGraphicsRootShaderResourceView(param, gpu),
                            (false, _) => l.SetGraphicsRootUnorderedAccessView(param, gpu),
                            (true, 0) => l.SetComputeRootConstantBufferView(param, gpu),
                            (true, 1) => l.SetComputeRootShaderResourceView(param, gpu),
                            (true, _) => l.SetComputeRootUnorderedAccessView(param, gpu),
                        }
                    }
                }
            }
            if let Some(param) = stage.view_addresses {
                let gpu = (self.heaps[0] != 0)
                    .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
                    .flatten()
                    .and_then(|h| h.view_addresses());
                let Some(gpu) = gpu else {
                    once!("a shader reading a view's address dropped: no view heap");
                    not_run("view addresses without a view heap");
                    return false;
                };
                // SAFETY: an open list; the heap's buffer lives with the heap.
                unsafe {
                    if compute {
                        l.SetComputeRootShaderResourceView(param, gpu);
                    } else {
                        l.SetGraphicsRootShaderResourceView(param, gpu);
                    }
                }
            }
            if let Some(param) = stage.memory {
                let Some((table, dirty)) = self.memory_map(list) else {
                    once!("a shader reading title memory dropped: no view heap or page table");
                    not_run("title memory without a view heap or page table");
                    return false;
                };
                crate::memory::note_use(pipe_name);
                // What shaders write through a root UAV goes back by its
                // bytes, as through root views ([`root_view`]).
                for (address, shadow) in &roots {
                    if let (Some(shadow), Some((_, map))) = (shadow, &self.memory) {
                        let len = shadow.left(*address).min(1 << 20);
                        shadow.refresh(list, *address, len);
                        shadow.gpu_writes(list, *address, len, false);
                        map.precise(*address, len);
                    }
                }
                // SAFETY: an open list; list memory alive until it is reset.
                unsafe {
                    if compute {
                        l.SetComputeRootShaderResourceView(param, table);
                    } else {
                        l.SetGraphicsRootShaderResourceView(param, table);
                    }
                    if let Some(param) = stage.memory_dirty {
                        if compute {
                            l.SetComputeRootUnorderedAccessView(param, dirty);
                        } else {
                            l.SetGraphicsRootUnorderedAccessView(param, dirty);
                        }
                    }
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::capture::binding("");
        true
    }

    /// The heap index of a raw view (`uav`: unordered access) of the host
    /// copy holding the root view the title set at root parameter `slot`,
    /// and the root address's byte offset in it: a dynamic slot of the view
    /// heap the shader indexes, made once per list and copy; the range from
    /// the root address brought up to date at submission
    /// (`victory_shader::emit`, "Root SRVs and root UAVs"). None if the
    /// draw must be dropped: no root view set, or no dynamic slot.
    /// The copy is brought up to date from the root address to its end: a
    /// shader reaches wherever data its root view leads to lie (a vertex
    /// fetch's streams sit at offsets in the root view's own header).
    /// shortcut: what shaders write through a root UAV goes back to title
    /// memory for 1 MiB from its address, as before the views.
    fn root_view(&mut self, list: &HostList, compute: bool, slot: u8, uav: bool, pipeline: &str) -> Option<(u32, u32)> {
        let root = self.roots_ref(compute).get(usize::from(slot)).cloned();
        let resolved = match root.as_ref() {
            Some(&Root::View(address)) => match crate::shadow::find(address, 1) {
                Some(shadow) => match u32::try_from(shadow.offset(address)).ok() {
                    Some(offset) => Ok((address, shadow, offset)),
                    None => Err("a root view 4 GiB or more into its copy"),
                },
                None => Err("a root view outside title buffers"),
            },
            _ => Err("a root view the title did not set"),
        };
        let (shadow_opt, offset) = match resolved {
            Ok((address, shadow, offset)) => {
                shadow.refresh(list, address, shadow.left(address));
                if uav {
                    // Writes through the view are marked wherever they land in the
                    // copy; else declared for 1 MiB.
                    let len = if shadow.marked() {
                        shadow.left(address)
                    } else {
                        shadow.left(address).min(1 << 20)
                    };
                    shadow.gpu_writes(list, address, len, true);
                }
                (Some(shadow), offset)
            }
            Err(reason) => {
                note_missing_root_view(pipeline, slot, root.as_ref(), if uav { "uav" } else { "srv" });
                if root_view_lenient() {
                    (None, 0)
                } else {
                    if reason == "a root view the title did not set" {
                        once!(slot, "a shader reads a root view the title did not set: dropped");
                    }
                    not_run(reason);
                    return None;
                }
            }
        };
        let (key, host) = match self.heaps[0] {
            0 => (MEMORY_HEAP, crate::memory::heap()),
            h => (
                std::ptr::from_ref(crate::descriptor::heap(h as This)) as usize,
                crate::descriptor::heap(h as This).host(),
            ),
        };
        let Some(host) = host else {
            not_run("a root view without a host view heap");
            return None;
        };
        let copy = shadow_opt.as_ref().map_or(0, |s| std::sync::Arc::as_ptr(s) as usize);
        if let Some(&index) = self.root_slots.get(&(key, copy, uav)) {
            return Some((index, offset));
        }
        let (run_heap, next, end) = self.root_run;
        if run_heap != key || next >= end {
            let Some(first) = host.dynamic(ROOT_VIEW_RUN) else {
                once!("no dynamic slots for root views: dropped");
                not_run("no dynamic slots for root views");
                return None;
            };
            self.dynamic.push((key, first, ROOT_VIEW_RUN));
            self.root_run = (key, first, first + ROOT_VIEW_RUN);
        }
        let index = self.root_run.1;
        self.root_run.1 += 1;
        ROOT_VIEW_SLOTS.fetch_add(1, Ordering::Relaxed);
        match shadow_opt {
            Some(shadow) => {
                host.raw_view_at(index, Some(&shadow.buffer), 0, shadow.range().1 & !3, uav);
                if uav {
                    host.set_mark(index, shadow.mark_entry(shadow.range().0));
                }
            }
            None => {
                host.raw_view_at(index, None, 0, 0, uav);
                if uav {
                    host.set_mark(index, None);
                }
            }
        }
        self.root_slots.insert((key, copy, uav), index);
        Some((index, offset))
    }

    /// Gives the host list the title's heaps if it has others.
    fn bind_heaps(&mut self, list: &HostList, memory_heap: bool) {
        let want = if memory_heap {
            [MEMORY_HEAP, self.heaps[1]]
        } else {
            self.heaps
        };
        if self.host_heaps != want {
            let mut heaps: Vec<Option<ID3D12DescriptorHeap>> = self
                .heaps
                .iter()
                .filter(|&&h| h != 0)
                .filter_map(|&h| crate::descriptor::heap(h as This).host())
                .map(|h| Some(h.heap.clone()))
                .collect();
            if memory_heap && let Some(h) = crate::memory::heap() {
                heaps.insert(0, Some(h.heap.clone()));
            }
            heaps.iter().flatten().for_each(|h| list.keep(h));
            // SAFETY: an open list and shader-visible heaps.
            unsafe { list.list.SetDescriptorHeaps(&heaps) };
            self.host_heaps = want;
            self.host_roots = [0; 2];
        }
    }

    /// `ClearUnorderedAccessViewUint` or `...Float` (`float`): the view the
    /// title made at `cpu` (its CPU handle; the GPU one names the same view
    /// in the bound heap) cleared to `values` on the host, through a
    /// dynamic slot of the bound view heap that the list holds until reset.
    pub(crate) fn clear_unordered(
        &mut self,
        list: &HostList,
        cpu: u64,
        values: [u32; 4],
        float: bool,
        rects: &[RECT],
    ) {
        self.flush_mesh_batch(list);
        self.end_window(list);
        let Some(view) = crate::descriptor::view(cpu) else {
            once!("an unordered access clear of a slot without a view");
            return;
        };
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This));
        let (Some(heap), Some(host)) = (heap, crate::host::host()) else {
            once!("an unordered access clear without a bound view heap");
            return;
        };
        let Some(visible) = heap.host() else { return };
        let Some(slot) = visible.dynamic(1) else {
            return;
        };
        self.dynamic
            .push((std::ptr::from_ref(heap) as usize, slot, 1));
        visible.make_at(slot, &view);
        let at = host.cpu_view();
        let Some(resource) = crate::descriptor::host::make_view(&view, at) else {
            once!("an unordered access clear of a view the host cannot make");
            return;
        };
        let written = UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        };
        readable(list, &written, &view, false);
        self.bind_heaps(list, false);
        list.keep(&resource);
        list.note_uav_write();
        let gpu = visible.gpu(slot);
        // SAFETY: an open list; both slots view the live resource.
        unsafe {
            if float {
                let values = values.map(f32::from_bits);
                list.list
                    .ClearUnorderedAccessViewFloat(gpu, at, &resource, &values, rects);
            } else {
                list.list
                    .ClearUnorderedAccessViewUint(gpu, at, &resource, &values, rects);
            }
        }
    }

    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32) {
        self.flush_mesh_batch(list);
        self.end_window(list);
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            dropped(list, self.pipeline, "dispatch");
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(list, self.pipeline, "dispatch");
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return;
        }
        if gi_standin_skip() && is_gi_skip_upstream(p) {
            once!("VICTORY_GI_STANDIN_SKIP=1: skipping upstream ScreenProbes ray/filter dispatches");
            return;
        }
        if !self.bind(list, p, true) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(list, self.pipeline, "dispatch");
            return;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        #[cfg(feature = "diagnostics")]
        self.probe_small(list, true);
        // SAFETY: an open list with everything set.
        list.note_uav_write();
        unsafe { list.list.Dispatch(x, y, z) };
        #[cfg(feature = "diagnostics")]
        self.probe_written(list);
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
        if let Some(rgba) = gi_standin() && is_gi_final_gather(p) {
            self.gi_standin_clear(list, p, rgba);
        }
    }

    /// (rx580) `VICTORY_GI_STANDIN`: after a final-gather dispatch, its
    /// diffuse indirect light outputs (u36 and u32, shared with
    /// CS_ApplyProbeIrradiance) cleared to a constant ambient. The host has
    /// no ray tracing, so what the pass gathered is near zero (black
    /// interiors, flat outdoors); the clear goes through the title's own
    /// views ([`Self::clear_unordered`]).
    fn gi_standin_clear(&mut self, list: &HostList, p: &HostPipeline, rgba: [f32; 4]) {
        let Some(stage) = p.stages.first() else { return };
        let mut handles = Vec::new();
        for u in &stage.translated().used {
            if u.kind != ResourceType::Uav || u.root != RootType::Table || u.dwords != 8 || !matches!(u.lower_bound, 32 | 36) {
                continue;
            }
            let Some(&Root::Table(table)) = self.compute.get(usize::from(u.slot)) else {
                continue;
            };
            handles.push((u.lower_bound, table + u64::from(u.table_offset_dwords) * 4));
        }
        if handles.is_empty() {
            once!("VICTORY_GI_STANDIN: the final gather binds no u32/u36 table view");
            return;
        }
        // The pass's own writes first.
        let barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
            },
        };
        // SAFETY: an open list.
        unsafe { list.list.barriers(&[barrier]) };
        for (reg, handle) in handles {
            let Some(view) = crate::descriptor::view(handle) else { continue };
            let format = match &view {
                View::Unordered(r, _, desc) => desc.map(|d| d[0]).filter(|&f| f != 0).or_else(|| {
                    crate::resource::host_resource(*r as This)
                        // SAFETY: a live resource.
                        .map(|t| unsafe { t.GetDesc() }.Format.0 as u32)
                }),
                _ => None,
            };
            let Some(format) = format else { continue };
            // R32_UINT holds packed R9G9B9E5 light; float formats take the
            // colour as it is.
            let (values, float) = match format {
                42 => ([pack_r9g9b9e5(rgba); 4], false),
                2 | 10 | 11 | 24 | 26 | 28 | 87 => (rgba.map(f32::to_bits), true),
                _ => {
                    once!(reg, format, "VICTORY_GI_STANDIN: a final gather output in a format not cleared");
                    continue;
                }
            };
            once!(reg, format, "VICTORY_GI_STANDIN: final gather output cleared to the stand-in ambient");
            self.clear_unordered(list, handle, values, float, &[]);
        }
        let barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
            },
        };
        // SAFETY: an open list.
        unsafe { list.list.barriers(&[barrier]) };
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in t.host.user_data.iter().filter(|u| !is_root_view(u)) {
                let v = self.user_value(compute, u.slot, u.root, u.dword);
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                    // A slot the host never made: what the title's memory
                    // holds there (our record, zeros, or words it wrote itself).
                    if slot == "null" && self.heaps[0] != 0 {
                        let at = crate::descriptor::heap(self.heaps[0] as This).start + u64::from(index) * 32;
                        let mut words = [0u8; 32];
                        if crate::host::read_into(at as *const u8, &mut words) {
                            let w: Vec<u32> =
                                words.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                            let _ = write!(text, " (title words {w:x?}");
                            if let Some(view) = crate::descriptor::view(at) {
                                let _ = write!(text, ": {}", describe(Some(&view)));
                            }
                            let _ = write!(text, ")");
                        }
                    }
                }
            }
            let viewed = t.host.user_data.iter().filter(|u| is_root_view(u)).map(|u| u.slot);
            let slots: std::collections::BTreeSet<u8> =
                stage.root_cbvs.iter().chain(&stage.root_srvs).map(|r| r.0).chain(viewed).collect();
            for slot in slots {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    // Its first dwords (a vertex stream header, say).
                    let mut head = [0u8; 16];
                    let head = crate::host::read_into(*address as *const u8, &mut head)
                        .then(|| head.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<_>>());
                    let _ = write!(text, " root{slot}={address:#x} host {host:x?} head {head:x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        if !compute {
            let mem = |r: usize| crate::resource::texture_memory(r as This).map_or(0, |(p, _)| p as u64);
            let targets: Vec<String> = self.targets.iter().map(|&t| format!("{t:#x} mem {:#x}", mem(t))).collect();
            let _ = write!(text, " targets {targets:?} depth {:#x} mem {:#x}", self.depth, mem(self.depth));
        }
        text
    }

    /// A mesh dispatch of `x` groups with a pipeline drawn without mesh
    /// shaders: its mesh program runs as compute into a buffer of the list,
    /// then the fallback vertex shader draws the triangles it wrote. False
    /// if it cannot run.
    fn dispatch_mesh_fallback(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        f: &crate::pipeline::host::MeshFallback,
        x: u32,
    ) -> bool {
        if x == 0 {
            return true;
        }
        let [vertices, indices, prims] = f.layout.bytes(x);
        let aligned = |n: u64| n.next_multiple_of(256);
        let (at_indices, at_prims) = (aligned(vertices), aligned(vertices) + aligned(indices));
        let Ok(index_bytes) = u32::try_from(indices) else {
            once!(x, "a mesh fallback draw with more than 4 GiB of indices");
            return false;
        };
        // (At least a little past `u2`'s start, so its address is in the
        // region even when the program has no per-primitive outputs.)
        let Some(region) = list.mesh_scratch(at_prims + prims.max(16), ScratchPool::Data) else {
            return false;
        };
        let buffer = &region.buffer;
        list.keep(buffer);
        let l = &list.list;
        let (uav, read) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_INDEX_BUFFER,
        );
        // The chunk's first use in the list: out of COMMON at once, so its
        // state is UNORDERED_ACCESS whatever happens below.
        if region.first {
            // SAFETY: an open list and a live buffer.
            unsafe { l.ResourceBarrier(&[transition(buffer, D3D12_RESOURCE_STATE_COMMON, uav)]) };
        }
        // The mesh stage, with the title's graphics arguments, as compute.
        if !self.bind_as(list, p, &f.compute, &p.stages[..1], false, true) {
            return false;
        }
        // SAFETY: the buffer lives until the list is reset.
        let base = unsafe { buffer.GetGPUVirtualAddress() } + region.offset;
        // SAFETY: an open list with the compute pass bound.
        unsafe {
            for (param, at) in f.outputs.into_iter().zip([0, at_indices, at_prims]) {
                l.SetComputeRootUnorderedAccessView(param, base + at);
            }
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("mesh {x} as compute"), false));
            l.Dispatch(x, 1, 1);
            l.ResourceBarrier(&[transition(buffer, uav, read)]);
        }
        // Then the draw, as any draw (it sets the graphics pipeline again).
        let drawn = self.prepare_for(list, false, true);
        if drawn {
            // SAFETY: an open list with the draw bound.
            unsafe {
                for (param, at) in f.inputs.into_iter().zip([0, at_indices, at_prims]) {
                    l.SetGraphicsRootShaderResourceView(param, base + at);
                }
                l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4)); // triangle list
                #[cfg(feature = "diagnostics")]
                list.note_op(|| self.op_text(format!("mesh {x} drawn"), false));
                let n = 3 * f.layout.max_primitives * x;
                if f.expanded {
                    // Three corners per primitive, read through t1 and t2.
                    l.DrawInstanced(n, 1, 0, 0);
                } else {
                    l.IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW {
                        BufferLocation: base + at_indices,
                        SizeInBytes: index_bytes,
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                    }));
                    l.DrawIndexedInstanced(n, 1, 0, 0, 0);
                }
            }
            // Later draws keep the title's topology.
            self.set_topology(list, self.topology);
        }
        // SAFETY: an open list; the chunk is back in UNORDERED_ACCESS for the
        // list's next draws.
        unsafe { l.ResourceBarrier(&[transition(buffer, read, uav)]) };
        drawn
    }

    /// An indirect mesh dispatch with a pipeline drawn without mesh shaders
    /// ([`crate::mesh_indirect`]): `records` clamped records `stride` bytes
    /// apart at host address `args` (and their count at `count`), both in
    /// UNORDERED_ACCESS. False if it cannot run.
    fn indirect_mesh_fallback(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        f: &crate::pipeline::host::MeshFallback,
        (args, stride, records): (u64, u32, u32),
        count: Option<u64>,
    ) -> bool {
        use crate::mesh_indirect::{COMPUTE_STRIDE, draw_stride};
        let (Some(signatures), Some(convert)) = (&f.signatures, crate::mesh_indirect::convert())
        else {
            once!("indirect mesh dispatches without mesh shaders dropped");
            return false;
        };
        if records == 0 {
            return true;
        }
        let regions = crate::mesh_indirect::regions(&f.layout);
        let draws = (u64::from(records) * u64::from(COMPUTE_STRIDE)).next_multiple_of(256);
        let commands_len = draws + u64::from(records) * u64::from(draw_stride(f.expanded));
        let (Ok(draws32), Ok(index_bytes)) =
            (u32::try_from(draws), u32::try_from(regions.index_bytes))
        else {
            once!(
                records,
                "an indirect mesh dispatch too large for the fallback"
            );
            return false;
        };
        let (Some(data), Some(commands)) = (
            list.mesh_scratch(regions.bytes, ScratchPool::Data),
            list.mesh_scratch(commands_len, ScratchPool::Commands),
        ) else {
            return false;
        };
        list.keep(&data.buffer);
        list.keep(&commands.buffer);
        let l = &list.list;
        // SAFETY: an open list; the buffers live until the list is reset.
        let (base, commands_gpu) = unsafe {
            (
                data.buffer.GetGPUVirtualAddress() + data.offset,
                commands.buffer.GetGPUVirtualAddress() + commands.offset,
            )
        };
        let plan = crate::mesh_indirect::plan(
            (records, stride, count.is_some()),
            &f.layout,
            &regions,
            f.expanded,
            base,
            draws32,
        );
        let read =
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_INDEX_BUFFER;
        let (common, uav, argument) = (
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        );
        // The chunks rest in UNORDERED_ACCESS (out of COMMON on their first
        // use in the list). The pass reads the records the clamp just wrote.
        let (data_buffer, commands_buffer) = (&data.buffer, &commands.buffer);
        let first: Vec<_> = [&data, &commands]
            .into_iter()
            .filter(|r| r.first)
            .map(|r| transition(&r.buffer, common, uav))
            .collect();
        if !first.is_empty() {
            // SAFETY: an open list and live buffers.
            unsafe { l.ResourceBarrier(&first) };
        }
        crate::mesh_indirect::record(l, convert, &plan, args, count, commands_gpu, list.budget());
        // SAFETY: an open list and a live buffer.
        unsafe { l.ResourceBarrier(&[transition(commands_buffer, uav, argument)]) };
        // The pass replaced the compute root signature and pipeline.
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        let mut drawn = false;
        if self.bind_as(list, p, &f.compute, &p.stages[..1], false, true) {
            // SAFETY: an open list with the compute pass bound and the
            // commands in INDIRECT_ARGUMENT.
            unsafe {
                #[cfg(feature = "diagnostics")]
                list.note_op(|| self.op_text(format!("indirect mesh {records} as compute"), false));
                l.ExecuteIndirect(
                    &signatures.compute,
                    records,
                    commands_buffer,
                    commands.offset,
                    None,
                    0,
                );
                l.ResourceBarrier(&[transition(data_buffer, uav, read)]);
            }
            drawn = self.prepare_for(list, false, true);
            if drawn {
                // SAFETY: an open list with the draw bound.
                unsafe {
                    // t0 changes per command; t1 and t2 are the regions'.
                    for (param, at) in f
                        .inputs
                        .into_iter()
                        .zip([0, regions.indices, regions.prims])
                    {
                        l.SetGraphicsRootShaderResourceView(param, base + at);
                    }
                    l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4)); // triangle list
                    if !f.expanded {
                        l.IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW {
                            BufferLocation: base + regions.indices,
                            SizeInBytes: index_bytes,
                            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                        }));
                    }
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("indirect mesh {records} drawn"), false));
                    l.ExecuteIndirect(
                        &signatures.draw,
                        records,
                        commands_buffer,
                        commands.offset + draws,
                        None,
                        0,
                    );
                }
                self.set_topology(list, self.topology);
            }
            // SAFETY: an open list and a live buffer.
            unsafe { l.ResourceBarrier(&[transition(data_buffer, read, uav)]) };
        }
        // Both chunks back in UNORDERED_ACCESS for the list's next draws.
        // SAFETY: an open list and a live buffer.
        unsafe { l.ResourceBarrier(&[transition(commands_buffer, argument, uav)]) };
        drawn
    }

    /// Queues an indirect mesh fallback call into `self.mesh_batch` (`mesh_batch > 0`)
    /// so consecutive calls in the same pass share 3 batched phase barriers instead
    /// of 7 full-GPU barriers per call. Returns `None` if it should fall back to
    /// the unbatched path (e.g. `records > 4` or missing signatures/convert).
    fn enqueue_mesh_fallback(
        &mut self,
        list: &HostList,
        f: &crate::pipeline::host::MeshFallback,
        args_buf: &ID3D12Resource,
        (args_gpu, stride, records): (u64, u32, u32),
        count_buf: Option<&ID3D12Resource>,
        count_gpu: Option<u64>,
        batch_max: u32,
    ) -> Option<bool> {
        use crate::mesh_indirect::{COMPUTE_STRIDE, draw_stride};
        if records == 0 {
            return Some(true);
        }
        if records > 4 || !args_gpu.is_multiple_of(4) || !stride.is_multiple_of(4) {
            return None;
        }
        if f.signatures.is_none() || crate::mesh_indirect::convert().is_none() {
            return None;
        }
        let merge = ei_merge_mode();
        let flat = ei_flat_mode();
        if merge > 0 || flat > 0 {
            // Expanded items stay on the unbatched path; merged runs share one
            // indexed region + `BaseVertexLocation` per run.
            if f.expanded
                || f.signatures
                    .as_ref()
                    .and_then(|s| s.draw_merged.as_ref())
                    .is_none()
                || crate::mesh_indirect::convert_merge().is_none()
                || count_gpu.is_some_and(|c| !c.is_multiple_of(4))
            {
                return None;
            }
            if !buf_span_fits_u32(args_buf, args_gpu, u64::from(records) * u64::from(stride)) {
                return None;
            }
            if let (Some(cb), Some(cg)) = (count_buf, count_gpu)
                && !buf_span_fits_u32(cb, cg, 4)
            {
                return None;
            }
            let regions = crate::mesh_indirect::regions(&f.layout);
            let Ok(index_bytes) = u32::try_from(regions.index_bytes) else {
                return None;
            };
            let mut cap = if async_mesh_on() {
                batch_max.max(64) as usize
            } else if ei_flat_sort_mode() > 0 {
                batch_max.max(512) as usize
            } else {
                batch_max.max(256) as usize
            };
            #[cfg(feature = "diagnostics")]
            {
                let hard_cap = crate::live::mesh_batch_cap();
                if hard_cap > 0 {
                    cap = cap.min(hard_cap as usize);
                }
            }
            if self.mesh_batch.len() >= cap
                || self.mesh_batch.first().is_some_and(|it| it.data.is_some())
            {
                self.flush_mesh_batch(list);
            }
            list.keep(args_buf);
            if let Some(cb) = count_buf {
                list.keep(cb);
            }
            self.mesh_batch.push(BatchedMesh {
                pipeline: self.pipeline,
                heaps: self.heaps,
                graphics: self.graphics.clone(),
                args_gpu,
                args_buf: Some(args_buf.clone()),
                count_gpu,
                count_buf: count_buf.cloned(),
                stride,
                records,
                direct_groups: None,
                regions,
                draws32: 0,
                index_bytes,
                data: None,
                commands: None,
                state: ItemState::of(&self.fixed),
                query_epoch: self.query_epoch,
            });
            return Some(true);
        }
        if self.mesh_batch.first().is_some_and(|it| it.data.is_none()) {
            self.flush_mesh_batch(list);
        }
        // Keep the full `mesh_indirect::regions(&f.layout)` capacity (same as
        // unbatched `indirect_mesh_fallback`) so large character/vehicle meshes
        // are NEVER starved (`mesh_cap_refused`). Batched draws get up to
        // `batch_max * regions.bytes` (capped at 32 MiB, shared across lists via
        // `MESH_SPARE`) without wrapping over earlier items in the same batch.
        let regions = crate::mesh_indirect::regions(&f.layout);
        let batch_data_cap = (u64::from(batch_max) * regions.bytes).min(32 << 20);
        let draws = (u64::from(records) * u64::from(COMPUTE_STRIDE)).next_multiple_of(256);
        let commands_len = draws + u64::from(records) * u64::from(draw_stride(f.expanded));
        let (Ok(draws32), Ok(index_bytes)) =
            (u32::try_from(draws), u32::try_from(regions.index_bytes))
        else {
            return None;
        };
        if self.mesh_batch.len() >= batch_max as usize {
            self.flush_mesh_batch(list);
        }
        #[cfg(feature = "diagnostics")]
        let diag = crate::live::diag_timers();
        #[cfg(feature = "diagnostics")]
        let mut scratch_ns = 0u64;
        let pair = if self.mesh_batch.is_empty() {
            #[cfg(feature = "diagnostics")]
            let t0 = diag.then(std::time::Instant::now);
            let res = list
                .mesh_scratch_batch(regions.bytes, ScratchPool::Data, batch_data_cap, true)
                .and_then(|d| {
                    list.mesh_scratch(commands_len, ScratchPool::Commands)
                        .map(|c| (d, c))
                });
            #[cfg(feature = "diagnostics")]
            if let Some(t0) = t0 {
                scratch_ns += t0.elapsed().as_nanos() as u64;
            }
            res
        } else {
            #[cfg(feature = "diagnostics")]
            let t0 = diag.then(std::time::Instant::now);
            let first_try = list
                .mesh_scratch_batch(regions.bytes, ScratchPool::Data, batch_data_cap, false)
                .and_then(|d| {
                    list.mesh_scratch_no_wrap(commands_len, ScratchPool::Commands)
                        .map(|c| (d, c))
                });
            #[cfg(feature = "diagnostics")]
            if let Some(t0) = t0 {
                scratch_ns += t0.elapsed().as_nanos() as u64;
            }
            match first_try {
                Some(pair) => Some(pair),
                None => {
                    // Pool would wrap over offsets still in use by pending batch: flush first
                    // (timed under batch_p1..p3, NOT mesh_scratch).
                    self.flush_mesh_batch(list);
                    #[cfg(feature = "diagnostics")]
                    let t1 = diag.then(std::time::Instant::now);
                    let res = list
                        .mesh_scratch_batch(regions.bytes, ScratchPool::Data, batch_data_cap, true)
                        .and_then(|d| {
                            list.mesh_scratch(commands_len, ScratchPool::Commands)
                                .map(|c| (d, c))
                        });
                    #[cfg(feature = "diagnostics")]
                    if let Some(t1) = t1 {
                        scratch_ns += t1.elapsed().as_nanos() as u64;
                    }
                    res
                }
            }
        };
        #[cfg(feature = "diagnostics")]
        if diag {
            crate::copystat::indirect_step_add(
                crate::copystat::IndirectStep::MeshScratch,
                1,
                scratch_ns,
            );
        }
        let Some((data, commands)) = pair else {
            return None;
        };
        list.keep(&data.buffer);
        list.keep(&commands.buffer);
        self.mesh_batch.push(BatchedMesh {
            pipeline: self.pipeline,
            heaps: self.heaps,
            graphics: self.graphics.clone(),
            args_gpu,
            args_buf: None,
            count_gpu,
            count_buf: None,
            stride,
            records,
            direct_groups: None,
            regions,
            draws32,
            index_bytes,
            data: Some(data),
            commands: Some(commands),
            state: ItemState::of(&self.fixed),
            query_epoch: self.query_epoch,
        });
        Some(true)
    }

    fn enqueue_direct_mesh_fallback(
        &mut self,
        list: &HostList,
        f: &crate::pipeline::host::MeshFallback,
        x: u32,
        batch_max: u32,
    ) -> Option<bool> {
        if f.expanded
            || f.signatures
                .as_ref()
                .and_then(|s| s.draw_merged.as_ref())
                .is_none()
            || crate::mesh_indirect::convert_merge().is_none()
        {
            return None;
        }
        let regions = crate::mesh_indirect::regions(&f.layout);
        if x > regions.capacity {
            return None;
        }
        let Ok(index_bytes) = u32::try_from(regions.index_bytes) else {
            return None;
        };
        let cap = if async_mesh_on() {
            batch_max.max(64) as usize
        } else if ei_flat_sort_mode() > 0 {
            batch_max.max(512) as usize
        } else {
            batch_max.max(256) as usize
        };
        if self.mesh_batch.len() >= cap
            || self.mesh_batch.first().is_some_and(|it| it.data.is_some())
        {
            self.flush_mesh_batch(list);
        }
        self.mesh_batch.push(BatchedMesh {
            pipeline: self.pipeline,
            heaps: self.heaps,
            graphics: self.graphics.clone(),
            args_gpu: 0,
            args_buf: None,
            count_gpu: None,
            count_buf: None,
            stride: 12,
            records: 1,
            direct_groups: Some(x),
            regions,
            draws32: 0,
            index_bytes,
            data: None,
            commands: None,
            state: ItemState::of(&self.fixed),
            query_epoch: self.query_epoch,
        });
        Some(true)
    }

    /// Flushes all queued indirect mesh fallback calls in 3 batched phases:
    /// 1) combined clamp+convert compute passes (one PSO bind, zero barriers between)
    /// 2) mesh-emulation compute ExecuteIndirects (cached PSO, zero barriers between)
    /// 3) graphics draw ExecuteIndirects (cached PSO, zero barriers between)
    #[track_caller]
    pub(crate) fn flush_mesh_batch(&mut self, list: &HostList) {
        if self.mesh_batch.is_empty() {
            return;
        }
        #[cfg(feature = "diagnostics")]
        {
            // (rx580-main-fps) What ends batches, for the in-game box.
            let at = std::panic::Location::caller();
            let file = at.file().rsplit(['/', '\\']).next().unwrap_or_default();
            *BATCH_BREAKS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_or_insert_with(Default::default)
                .entry(format!("{file}:{}", at.line()))
                .or_default() += 1;
        }
        self.end_window(list);
        #[cfg(feature = "diagnostics")]
        let diag = crate::live::diag_timers();
        #[cfg(feature = "diagnostics")]
        let t_p1 = diag.then(std::time::Instant::now);
        let mut batch = std::mem::take(&mut self.mesh_batch);
        MESH_BATCH_STATS[0].fetch_add(batch.len() as u64, Ordering::Relaxed);
        MESH_BATCH_STATS[1].fetch_add(1, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        record_ei_flat_census(&batch);
        if batch.iter().any(|it| it.data.is_none()) {
            self.flush_mesh_batch_merged(list, batch);
            return;
        }
        let Some(convert) = crate::mesh_indirect::convert() else {
            return;
        };
        let do_clamp = crate::indirect::clamp_enabled();
        let l = &list.list;
        let read =
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_INDEX_BUFFER;
        let (common, uav, argument) = (
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        );
        // Collect unique buffers for phase transitions and first-use COMMON->UAV.
        let mut first_seen: Vec<usize> = Vec::new();
        let mut init_barriers: Vec<D3D12_RESOURCE_BARRIER> = Vec::with_capacity(1 + batch.len());
        // Order any earlier title compute passes that wrote `args` before Phase 1.
        init_barriers.push(D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        });
        let mut cmd_bufs: Vec<usize> = Vec::new();
        let mut cmd_idx: Vec<usize> = Vec::new();
        let mut data_bufs: Vec<usize> = Vec::new();
        let mut data_idx: Vec<usize> = Vec::new();
        for (i, item) in batch.iter().enumerate() {
            let (Some(d), Some(c)) = (&item.data, &item.commands) else {
                continue;
            };
            let dp = d.buffer.as_raw() as usize;
            if d.first && !first_seen.contains(&dp) {
                first_seen.push(dp);
                init_barriers.push(transition(&d.buffer, common, uav));
            }
            if !data_bufs.contains(&dp) {
                data_bufs.push(dp);
                data_idx.push(i);
            }
            let cp = c.buffer.as_raw() as usize;
            if c.first && !first_seen.contains(&cp) {
                first_seen.push(cp);
                init_barriers.push(transition(&c.buffer, common, uav));
            }
            if !cmd_bufs.contains(&cp) {
                cmd_bufs.push(cp);
                cmd_idx.push(i);
            }
        }
        // SAFETY: an open list and live buffers kept on `list`.
        unsafe { l.ResourceBarrier(&init_barriers) };

        // Phase 1: all clamp+convert dispatches back-to-back (one PSO bind).
        let budget = list.budget();
        let mut first_bind = true;
        for item in &batch {
            let Some(p) = crate::pipeline::host_pipeline(item.pipeline as This) else {
                continue;
            };
            let Some(f) = &p.fallback else { continue };
            let (Some(d), Some(c)) = (&item.data, &item.commands) else {
                continue;
            };
            // SAFETY: live scratch buffers.
            let (base, commands_gpu) = unsafe {
                (
                    d.buffer.GetGPUVirtualAddress() + d.offset,
                    c.buffer.GetGPUVirtualAddress() + c.offset,
                )
            };
            let plan = crate::mesh_indirect::plan(
                (item.records, item.stride, item.count_gpu.is_some()),
                &f.layout,
                &item.regions,
                f.expanded,
                base,
                item.draws32,
            );
            crate::mesh_indirect::record_with(
                l,
                convert,
                &plan,
                item.args_gpu,
                item.count_gpu,
                commands_gpu,
                budget,
                first_bind,
                do_clamp,
            );
            first_bind = false;
        }
        // Convert replaced compute root signature and pipeline.
        self.host_pipeline = 0;
        self.host_roots[1] = 0;

        // Barrier A: all unique command buffers UAV -> INDIRECT_ARGUMENT.
        let cmd_to_arg: Vec<_> = cmd_idx
            .iter()
            .filter_map(|&i| batch[i].commands.as_ref().map(|c| transition(&c.buffer, uav, argument)))
            .collect();
        // SAFETY: an open list and live buffers.
        unsafe { l.ResourceBarrier(&cmd_to_arg) };
        #[cfg(feature = "diagnostics")]
        if let Some(t_p1) = t_p1 {
            crate::copystat::indirect_step(crate::copystat::IndirectStep::BatchP1, t_p1);
        }

        // Save caller's current state while replaying batch items.
        let saved_pipeline = self.pipeline;
        let saved_heaps = self.heaps;
        let saved_graphics = std::mem::take(&mut self.graphics);

        // Phase 2: all mesh-emulation compute ExecuteIndirects back-to-back.
        let mut ran = vec![false; batch.len()];
        for (idx, item) in batch.iter_mut().enumerate() {
            let Some(p) = crate::pipeline::host_pipeline(item.pipeline as This) else {
                continue;
            };
            let Some(f) = &p.fallback else { continue };
            let Some(signatures) = &f.signatures else { continue };
            let Some(c) = &item.commands else { continue };
            self.pipeline = item.pipeline;
            self.heaps = item.heaps;
            std::mem::swap(&mut self.graphics, &mut item.graphics);
            #[cfg(feature = "diagnostics")]
            let t_p2b = diag.then(std::time::Instant::now);
            let bound = self.bind_as(list, p, &f.compute, &p.stages[..1], false, true);
            #[cfg(feature = "diagnostics")]
            if let Some(t_p2b) = t_p2b {
                crate::copystat::indirect_step(crate::copystat::IndirectStep::BatchP2Bind, t_p2b);
            }
            if bound {
                #[cfg(feature = "diagnostics")]
                let t_p2e = diag.then(std::time::Instant::now);
                #[cfg(feature = "diagnostics")]
                list.note_op(|| {
                    self.op_text(format!("indirect mesh {} as compute", item.records), false)
                });
                // SAFETY: an open list with compute pass bound and commands in INDIRECT_ARGUMENT.
                unsafe {
                    l.ExecuteIndirect(
                        &signatures.compute,
                        item.records,
                        &c.buffer,
                        c.offset,
                        None,
                        0,
                    );
                }
                #[cfg(feature = "diagnostics")]
                if let Some(t_p2e) = t_p2e {
                    crate::copystat::indirect_step(crate::copystat::IndirectStep::BatchP2Exec, t_p2e);
                }
                ran[idx] = true;
            }
            std::mem::swap(&mut self.graphics, &mut item.graphics);
        }

        // Barrier B: all unique data buffers UAV -> READ.
        let data_to_read: Vec<_> = data_idx
            .iter()
            .filter_map(|&i| batch[i].data.as_ref().map(|d| transition(&d.buffer, uav, read)))
            .collect();
        // SAFETY: an open list and live buffers.
        unsafe { l.ResourceBarrier(&data_to_read) };

        // Phase 3: all graphics draw ExecuteIndirects back-to-back.
        let mut set_topo = false;
        // Each call's own fixed-function state when batches span state changes.
        let per_item_state = batch_state();
        let mut applied: Option<ItemState> = None;
        for (idx, item) in batch.iter_mut().enumerate() {
            if !ran[idx] {
                continue;
            }
            let Some(p) = crate::pipeline::host_pipeline(item.pipeline as This) else {
                continue;
            };
            let Some(f) = &p.fallback else { continue };
            let Some(signatures) = &f.signatures else { continue };
            let (Some(d), Some(c)) = (&item.data, &item.commands) else {
                continue;
            };
            if per_item_state {
                item.state.apply(l, applied.as_ref());
                applied = Some(item.state.clone());
            }
            self.pipeline = item.pipeline;
            self.heaps = item.heaps;
            std::mem::swap(&mut self.graphics, &mut item.graphics);
            #[cfg(feature = "diagnostics")]
            let t_p3p = diag.then(std::time::Instant::now);
            let prepared = self.prepare_for(list, false, true);
            #[cfg(feature = "diagnostics")]
            if let Some(t_p3p) = t_p3p {
                crate::copystat::indirect_step(crate::copystat::IndirectStep::BatchP3Prep, t_p3p);
            }
            if prepared {
                #[cfg(feature = "diagnostics")]
                let t_p3e = diag.then(std::time::Instant::now);
                // SAFETY: live scratch buffer.
                let base = unsafe { d.buffer.GetGPUVirtualAddress() } + d.offset;
                // SAFETY: an open list with the draw bound.
                unsafe {
                    for (param, at) in f
                        .inputs
                        .into_iter()
                        .zip([0, item.regions.indices, item.regions.prims])
                    {
                        l.SetGraphicsRootShaderResourceView(param, base + at);
                    }
                    if !set_topo {
                        l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4)); // triangle list
                        set_topo = true;
                    }
                    if !f.expanded {
                        l.IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW {
                            BufferLocation: base + item.regions.indices,
                            SizeInBytes: item.index_bytes,
                            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                        }));
                    }
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| {
                        self.op_text(format!("indirect mesh {} drawn", item.records), false)
                    });
                    l.ExecuteIndirect(
                        &signatures.draw,
                        item.records,
                        &c.buffer,
                        c.offset + u64::from(item.draws32),
                        None,
                        0,
                    );
                }
                #[cfg(feature = "diagnostics")]
                if let Some(t_p3e) = t_p3e {
                    crate::copystat::indirect_step(crate::copystat::IndirectStep::BatchP3Exec, t_p3e);
                }
            }
            std::mem::swap(&mut self.graphics, &mut item.graphics);
        }

        // The title's current fixed-function state again, after the calls' own.
        if let Some(was) = &applied {
            ItemState::of(&self.fixed).apply(l, Some(was));
        }
        // Restore caller's live state and topology.
        self.pipeline = saved_pipeline;
        self.heaps = saved_heaps;
        self.graphics = saved_graphics;
        if set_topo {
            self.set_topology_raw(list, self.topology);
        }

        // Barrier C: all unique data (READ->UAV) and command (ARGUMENT->UAV) buffers back to UAV.
        let mut restore: Vec<D3D12_RESOURCE_BARRIER> =
            Vec::with_capacity(data_idx.len() + cmd_idx.len());
        for &i in &data_idx {
            if let Some(d) = &batch[i].data {
                restore.push(transition(&d.buffer, read, uav));
            }
        }
        for &i in &cmd_idx {
            if let Some(c) = &batch[i].commands {
                restore.push(transition(&c.buffer, argument, uav));
            }
        }
        // SAFETY: an open list and live buffers.
        unsafe { l.ResourceBarrier(&restore) };
    }

    fn flush_mesh_batch_merged(&mut self, list: &HostList, mut batch: Vec<BatchedMesh>) {
        use crate::mesh_indirect::{
            COMPUTE_STRIDE, DRAW_INDEXED_STRIDE, MAX_MERGE_BUFS, MAX_MERGE_RECORDS,
        };
        if batch.is_empty() {
            return;
        }
        let Some(convert_m) = crate::mesh_indirect::convert_merge() else {
            return;
        };
        let mode = ei_merge_mode().max(1);
        let want_flat = ei_flat_mode() > 0
            && crate::mesh_indirect::convert_flat().is_some()
            && crate::mesh_indirect::flat_signatures().is_some();
        let sort_mode = if want_flat { ei_flat_sort_mode() } else { 0 };
        let per_item_state = batch_state();
        let total_calls = batch.len() as u64;
        let direct_calls = batch.iter().filter(|it| it.direct_groups.is_some()).count() as u64;

        let try_add_bufs = |slots: &[(usize, u64)],
                            ab: Option<&ID3D12Resource>,
                            cb: Option<&ID3D12Resource>|
         -> Option<Vec<(usize, u64)>> {
            let mut out = slots.to_vec();
            for b in [ab, cb].into_iter().flatten() {
                let raw = b.as_raw() as usize;
                if !out.iter().any(|&(r, _)| r == raw) {
                    if out.len() >= MAX_MERGE_BUFS {
                        return None;
                    }
                    // SAFETY: live buffer kept on `list`.
                    out.push((raw, unsafe { b.GetGPUVirtualAddress() }));
                }
            }
            Some(out)
        };

        #[cfg(feature = "diagnostics")]
        let diag = crate::live::diag_timers();
        let mut sort_runs_before = 0u64;
        let mut sort_counts = SortReorderCounts::default();
        if sort_mode > 0 {
            #[cfg(feature = "diagnostics")]
            let t_sort = diag.then(std::time::Instant::now);
            // Count how many runs the unsorted batch would have produced, using
            // the exact same merge criteria as the run builder below.
            let mut last_idx: Option<usize> = None;
            let mut last_recs = 0u32;
            let mut last_dir = 0u32;
            let mut last_slots: Vec<(usize, u64)> = Vec::new();
            for (idx, item) in batch.iter().enumerate() {
                let Some(p) = crate::pipeline::host_pipeline(item.pipeline as This) else {
                    continue;
                };
                let Some(f) = &p.fallback else { continue };
                let flat_ready = !f.expanded && f.flat_pipeline().is_some();
                let merged = if let Some(prev_idx) = last_idx {
                    let prev = &batch[prev_idx];
                    let same_pipe = item.pipeline == prev.pipeline
                        && item.heaps == prev.heaps
                        && (!per_item_state || item.state == prev.state);
                    let fits_rec = (last_recs + item.records) as usize <= MAX_MERGE_RECORDS;
                    let fits_dir =
                        last_dir + item.direct_groups.unwrap_or(0) <= item.regions.capacity;
                    if same_pipe && fits_rec && fits_dir {
                        let same_gfx = item.graphics == prev.graphics;
                        let roots_ok = same_gfx
                            || ((flat_ready || (mode >= 2 && can_merge_ud_pipeline(p, f)))
                                && same_non_ud_roots(p, &prev.graphics, &item.graphics));
                        if roots_ok {
                            try_add_bufs(
                                &last_slots,
                                item.args_buf.as_ref(),
                                item.count_buf.as_ref(),
                            )
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(new_slots) = merged {
                    last_recs += item.records;
                    last_dir += item.direct_groups.unwrap_or(0);
                    last_slots = new_slots;
                    last_idx = Some(idx);
                } else {
                    sort_runs_before += 1;
                    last_recs = item.records;
                    last_dir = item.direct_groups.unwrap_or(0);
                    last_slots = try_add_bufs(
                        &[],
                        item.args_buf.as_ref(),
                        item.count_buf.as_ref(),
                    )
                    .unwrap_or_default();
                    last_idx = Some(idx);
                }
            }

            let (order, counts) = reorder_batch_indices(
                &batch,
                |it| {
                    let Some(p) = crate::pipeline::host_pipeline(it.pipeline as This) else {
                        return SortItemMeta {
                            pipeline: it.pipeline,
                            heaps: it.heaps,
                            flat_ready: false,
                            sort_block: 0,
                            uav_reason: 0,
                            rt_sig: (0, 0),
                            query_epoch: it.query_epoch,
                        };
                    };
                    let flat_ready = p
                        .fallback
                        .as_ref()
                        .is_some_and(|f| !f.expanded && f.flat_pipeline().is_some());
                    SortItemMeta {
                        pipeline: it.pipeline,
                        heaps: it.heaps,
                        flat_ready,
                        sort_block: p.sort_block,
                        uav_reason: p.uav_reason,
                        rt_sig: p.rt_sig,
                        query_epoch: it.query_epoch,
                    }
                },
                |a, b| a.state == b.state,
                sort_mode,
                per_item_state,
            );
            sort_counts = counts;
            let mut slots: Vec<Option<BatchedMesh>> = batch.into_iter().map(Some).collect();
            batch = order
                .into_iter()
                .map(|i| slots[i].take().expect("valid batch permutation"))
                .collect();
            #[cfg(feature = "diagnostics")]
            if let Some(t_sort) = t_sort {
                crate::copystat::flush_mesh_step(crate::copystat::FlushMeshStep::Sort, t_sort);
            }
        }

        // Count consecutive same-(pipeline, heaps, state) runs for diagnostics.
        let mut pipe_runs = 0u64;
        for (i, it) in batch.iter().enumerate() {
            if i == 0
                || it.pipeline != batch[i - 1].pipeline
                || it.heaps != batch[i - 1].heaps
                || (per_item_state && it.state != batch[i - 1].state)
            {
                pipe_runs += 1;
            }
        }

        #[cfg(feature = "diagnostics")]
        let t_build = diag.then(std::time::Instant::now);
        let mut runs: Vec<MergeRun> = Vec::new();
        let mut recs64_breaks = 0u64;
        for item in batch {
            let Some(p) = crate::pipeline::host_pipeline(item.pipeline as This) else {
                continue;
            };
            let Some(f) = &p.fallback else { continue };
            // Trigger lazy background compilation of the flattened PSO pair on first use.
            let flat_ready = want_flat && !f.expanded && f.flat_pipeline().is_some();
            let can_append = if let Some(last) = runs.last() {
                let prev = last.items.last().unwrap();
                let same_pipe = item.pipeline == last.pipeline
                    && item.heaps == last.heaps
                    && (!per_item_state || item.state == last.state);
                let fits_rec = (last.total_records + item.records) as usize <= MAX_MERGE_RECORDS;
                let fits_dir =
                    last.direct_groups_sum + item.direct_groups.unwrap_or(0) <= item.regions.capacity;
                if same_pipe && fits_dir {
                    let same_gfx = item.graphics == prev.graphics;
                    let roots_ok = same_gfx
                        || ((flat_ready || (mode >= 2 && can_merge_ud_pipeline(p, f)))
                            && same_non_ud_roots(p, &prev.graphics, &item.graphics));
                    if roots_ok {
                        let added = try_add_bufs(
                            &last.buf_slots,
                            item.args_buf.as_ref(),
                            item.count_buf.as_ref(),
                        );
                        if fits_rec {
                            added.map(|slots| (same_gfx, slots))
                        } else {
                            if added.is_some() {
                                recs64_breaks += 1;
                            }
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            if let Some((same_gfx, new_slots)) = can_append {
                let last = runs.last_mut().unwrap();
                last.total_records += item.records;
                last.direct_groups_sum += item.direct_groups.unwrap_or(0);
                if !same_gfx {
                    last.all_same_roots = false;
                }
                last.buf_slots = new_slots;
                last.items.push(item);
            } else {
                let slots = try_add_bufs(
                    &[],
                    item.args_buf.as_ref(),
                    item.count_buf.as_ref(),
                )
                .unwrap_or_default();
                runs.push(MergeRun {
                    pipeline: item.pipeline,
                    heaps: item.heaps,
                    state: item.state.clone(),
                    regions: item.regions,
                    index_bytes: item.index_bytes,
                    total_records: item.records,
                    direct_groups_sum: item.direct_groups.unwrap_or(0),
                    all_same_roots: true,
                    cs_ud_dwords: 0,
                    gfx_ud_dwords: 0,
                    draws_off: 0,
                    commands_len: 0,
                    buf_slots: slots,
                    items: vec![item],
                    data: None,
                    commands: None,
                    meta_ptr: 0,
                    use_ms_vs: false,
                    use_flat: false,
                });
            }
        }

        let merged_eis = runs.len() as u64;
        EI_MERGE_BOX[0].fetch_add(total_calls, Ordering::Relaxed);
        EI_MERGE_BOX[1].fetch_add(merged_eis, Ordering::Relaxed);
        EI_MERGE_BOX[2].fetch_add(pipe_runs, Ordering::Relaxed);
        EI_MERGE_LOG[0].fetch_add(total_calls, Ordering::Relaxed);
        EI_MERGE_LOG[1].fetch_add(merged_eis, Ordering::Relaxed);
        EI_MERGE_LOG[2].fetch_add(pipe_runs, Ordering::Relaxed);
        EI_MERGE_LOG[3].fetch_add(direct_calls, Ordering::Relaxed);

        let want_ms_vs = !want_flat && ms_vs_on();
        let mut vs_calls = 0u64;
        let mut fb_calls = 0u64;
        let mut flat_runs = 0u64;
        let mut flat_recs = 0u64;
        let mut flat_fb_recs = 0u64;
        for run in &mut runs {
            if want_flat
                && let Some(p) = crate::pipeline::host_pipeline(run.pipeline as This)
                && let Some(f) = &p.fallback
                && !f.expanded
                && f.flat_ready()
            {
                run.use_flat = true;
                run.cs_ud_dwords = p.stages.first().and_then(|s| s.user_data).map_or(0, |(_, d)| d);
                run.gfx_ud_dwords = p.stages.get(1).and_then(|s| s.user_data).map_or(0, |(_, d)| d);
                run.draws_off = crate::mesh_indirect::FLAT_DRAW_OFF;
                run.commands_len = crate::mesh_indirect::flat_commands_len(
                    run.total_records,
                    run.cs_ud_dwords,
                    run.gfx_ud_dwords,
                );
                flat_runs += 1;
                flat_recs += u64::from(run.total_records);
                continue;
            }
            if want_flat {
                flat_fb_recs += u64::from(run.total_records);
            }
            if !run.all_same_roots
                && let Some(p) = crate::pipeline::host_pipeline(run.pipeline as This)
            {
                run.cs_ud_dwords = p.stages.first().and_then(|s| s.user_data).map_or(0, |(_, d)| d);
                run.gfx_ud_dwords = p.stages.get(1).and_then(|s| s.user_data).map_or(0, |(_, d)| d);
            }
            if want_ms_vs
                && run.all_same_roots
                && run.cs_ud_dwords == 0
                && run.gfx_ud_dwords == 0
                && let Some(p) = crate::pipeline::host_pipeline(run.pipeline as This)
                && let Some(f) = &p.fallback
                && f.ms_vs_psos().is_some()
            {
                run.use_ms_vs = true;
                run.regions = crate::mesh_indirect::regions_indices_only(
                    &f.layout,
                    crate::mesh_indirect::bytes(),
                );
                run.index_bytes = run.regions.index_bytes.min(u64::from(u32::MAX)) as u32;
                vs_calls += run.items.len() as u64;
            } else if want_ms_vs {
                fb_calls += run.items.len() as u64;
            }
            let cs_stride = run.cs_ud_dwords * 4 + COMPUTE_STRIDE;
            let gfx_stride = run.gfx_ud_dwords * 4 + DRAW_INDEXED_STRIDE;
            run.draws_off = (run.total_records * cs_stride).next_multiple_of(256);
            run.commands_len = u64::from(run.draws_off + run.total_records * gfx_stride);
        }
        #[cfg(feature = "diagnostics")]
        if let Some(t_build) = t_build {
            crate::copystat::flush_mesh_step(crate::copystat::FlushMeshStep::BuildRuns, t_build);
            crate::copystat::flush_mesh_aux(0, 1);
            crate::copystat::flush_mesh_aux(1, total_calls);
            crate::copystat::flush_mesh_aux(2, merged_eis);
        }
        if want_flat {
            EI_FLAT_RUN_BOX[0].fetch_add(flat_runs, Ordering::Relaxed);
            EI_FLAT_RUN_BOX[1].fetch_add(flat_recs, Ordering::Relaxed);
            EI_FLAT_RUN_BOX[2].fetch_add(flat_fb_recs, Ordering::Relaxed);
            EI_FLAT_RUN_LOG[0].fetch_add(flat_runs, Ordering::Relaxed);
            EI_FLAT_RUN_LOG[1].fetch_add(flat_recs, Ordering::Relaxed);
            EI_FLAT_RUN_LOG[2].fetch_add(flat_fb_recs, Ordering::Relaxed);
        }
        if sort_mode > 0 {
            EI_FLAT_SORT_BOX[0].fetch_add(sort_runs_before, Ordering::Relaxed);
            EI_FLAT_SORT_BOX[1].fetch_add(merged_eis, Ordering::Relaxed);
            EI_FLAT_SORT_LOG[0].fetch_add(sort_runs_before, Ordering::Relaxed);
            EI_FLAT_SORT_LOG[1].fetch_add(merged_eis, Ordering::Relaxed);
            EI_FLAT_SORT_LOG[2].fetch_add(flat_runs, Ordering::Relaxed);
            EI_FLAT_SORT_LOG[3].fetch_add(flat_recs, Ordering::Relaxed);
            EI_FLAT_SORT_LOG[4].fetch_add(sort_counts.kept_blend, Ordering::Relaxed);
            EI_FLAT_SORT_LOG[5].fetch_add(sort_counts.kept_depth, Ordering::Relaxed);
            EI_FLAT_SORT_LOG[6].fetch_add(sort_counts.kept_depth_le, Ordering::Relaxed);
            EI_FLAT_SORT_LOG[7].fetch_add(sort_counts.kept_depth_ro_eq, Ordering::Relaxed);
            EI_FLAT_SORT_LOG[8].fetch_add(sort_counts.kept_stencil, Ordering::Relaxed);
            EI_FLAT_SORT_LOG[9].fetch_add(sort_counts.kept_uav, Ordering::Relaxed);
            EI_FLAT_SORT_LOG[10].fetch_add(sort_counts.kept_query, Ordering::Relaxed);
            EI_FLAT_SORT_LOG[11].fetch_add(sort_counts.kept_rt, Ordering::Relaxed);
            EI_FLAT_SORT_LOG[12].fetch_add(sort_counts.kept_notflat, Ordering::Relaxed);
            EI_FLAT_SORT_LOG[13].fetch_add(recs64_breaks, Ordering::Relaxed);
            EI_FLAT_SORT_LOG[14].fetch_add(sort_counts.kept_uav_root, Ordering::Relaxed);
            EI_FLAT_SORT_LOG[15].fetch_add(sort_counts.kept_uav_heap, Ordering::Relaxed);
            EI_FLAT_SORT_LOG[16].fetch_add(sort_counts.kept_uav_mem, Ordering::Relaxed);
            EI_FLAT_SORT_LOG[17].fetch_add(sort_counts.kept_uav_used, Ordering::Relaxed);
            EI_FLAT_SORT_LOG[18].fetch_add(sort_counts.kept_uav_rov, Ordering::Relaxed);
            EI_FLAT_SORT_LOG[19].fetch_add(sort_counts.allowed_view_marks, Ordering::Relaxed);
        }
        if want_ms_vs {
            MS_VS_BOX[0].fetch_add(vs_calls, Ordering::Relaxed);
            MS_VS_BOX[1].fetch_add(fb_calls, Ordering::Relaxed);
            MS_VS_LOG[0].fetch_add(vs_calls, Ordering::Relaxed);
            MS_VS_LOG[1].fetch_add(fb_calls, Ordering::Relaxed);
        }

        if !want_flat && async_mesh_on() {
            self.flush_merged_runs_with_async(list, convert_m, runs);
            return;
        }
        self.flush_merged_runs_sync(list, convert_m, runs);
    }

    fn flush_merged_runs_sync(
        &mut self,
        list: &HostList,
        convert_m: &crate::mesh_indirect::Convert,
        runs: Vec<MergeRun>,
    ) {
        // Allocate one Data + one Commands scratch region per MergeRun, flushing
        // earlier runs in a sub-batch if the pool chunk needs to wrap.
        #[cfg(feature = "diagnostics")]
        let diag = crate::live::diag_timers();
        let mut sub_runs: Vec<MergeRun> = Vec::with_capacity(runs.len());
        for mut run in runs {
            let allow_wrap = sub_runs.is_empty();
            #[cfg(feature = "diagnostics")]
            let t0 = diag.then(std::time::Instant::now);
            let first_try = list
                .mesh_scratch_batch(run.regions.bytes, ScratchPool::Data, 32 << 20, allow_wrap)
                .and_then(|d| {
                    let c = if allow_wrap {
                        list.mesh_scratch(run.commands_len, ScratchPool::Commands)
                    } else {
                        list.mesh_scratch_no_wrap(run.commands_len, ScratchPool::Commands)
                    };
                    c.map(|c| (d, c))
                });
            #[cfg(feature = "diagnostics")]
            if let Some(t0) = t0 {
                crate::copystat::indirect_step(crate::copystat::IndirectStep::MeshScratch, t0);
                crate::copystat::flush_mesh_step(crate::copystat::FlushMeshStep::Scratch, t0);
            }

            let pair = match first_try {
                Some(pair) => Some(pair),
                None if !sub_runs.is_empty() => {
                    self.execute_merged_subbatch(list, convert_m, &mut sub_runs);
                    sub_runs.clear();
                    #[cfg(feature = "diagnostics")]
                    let t1 = diag.then(std::time::Instant::now);
                    let retry = list
                        .mesh_scratch_batch(run.regions.bytes, ScratchPool::Data, 32 << 20, true)
                        .and_then(|d| {
                            list.mesh_scratch(run.commands_len, ScratchPool::Commands)
                                .map(|c| (d, c))
                        });
                    #[cfg(feature = "diagnostics")]
                    if let Some(t1) = t1 {
                        crate::copystat::indirect_step(crate::copystat::IndirectStep::MeshScratch, t1);
                        crate::copystat::flush_mesh_step(crate::copystat::FlushMeshStep::Scratch, t1);
                    }
                    retry
                }
                None => None,
            };
            let Some((data, commands)) = pair else {
                continue;
            };
            list.keep(&data.buffer);
            list.keep(&commands.buffer);
            run.data = Some(data);
            run.commands = Some(commands);
            sub_runs.push(run);
        }
        if !sub_runs.is_empty() {
            self.execute_merged_subbatch(list, convert_m, &mut sub_runs);
        }
    }

    /// True if `run`'s Stage-0 mesh program reads only buffers/constants/samplers
    /// (zero textures, zero UAV writes, zero title-memory page table or heap indexing),
    /// making it provably safe to run on `D3D12_COMMAND_LIST_TYPE_COMPUTE` without
    /// graphics-only texture states (`PIXEL_SHADER_RESOURCE`).
    fn run_is_async_eligible(&self, run: &MergeRun) -> bool {
        if !run.all_same_roots || run.cs_ud_dwords > 0 || run.gfx_ud_dwords > 0 || run.heaps[0] == 0
        {
            return false;
        }
        let Some(p) = crate::pipeline::host_pipeline(run.pipeline as This) else {
            return false;
        };
        let Some(f) = &p.fallback else {
            return false;
        };
        if f.expanded
            || p.mesh_marks.is_some()
            || f.signatures
                .as_ref()
                .and_then(|s| s.draw_merged.as_ref())
                .is_none()
        {
            return false;
        }
        let Some(stage0) = p.stages.first() else {
            return false;
        };
        if stage0.memory.is_some()
            || stage0.memory_dirty.is_some()
            || !stage0.root_uavs.is_empty()
        {
            return false;
        }
        let t0 = stage0.translated();
        if t0.host.heap
            || t0.host.heap_writes
            || t0.host.memory
            || t0.host.memory_writes
            || t0.host.view_marks
        {
            return false;
        }
        let roots = &run.items[0].graphics;
        for u in &t0.used {
            if u.kind == ResourceType::Uav {
                return false;
            }
            if u.root == RootType::Table && u.kind != ResourceType::Sampler {
                let Some(&Root::Table(table)) = roots.get(usize::from(u.slot)) else {
                    return false;
                };
                if let Some(view) = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4)
                {
                    if crate::descriptor::host::placed_texture(&view).is_some() {
                        return false;
                    }
                    if matches!(view, View::Unordered(..)) {
                        return false;
                    }
                    if let View::Shader(r, _) = view
                        && crate::resource::host_copy(r as This).is_some()
                    {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn flush_merged_runs_with_async(
        &mut self,
        list: &HostList,
        convert_m: &crate::mesh_indirect::Convert,
        runs: Vec<MergeRun>,
    ) {
        const ASYNC_MAX_CALLS: usize = 64;
        const ASYNC_MAX_DATA: u64 = 32 << 20;
        const INDIRECT_RUN_CAP: u64 = 8 << 20;

        let mut async_sub: Vec<MergeRun> = Vec::new();
        let mut async_calls = 0usize;
        let mut async_data = 0u64;
        let mut sync_sub: Vec<MergeRun> = Vec::new();

        for mut run in runs {
            if self.run_is_async_eligible(&run)
                && let Some(p) = crate::pipeline::host_pipeline(run.pipeline as This)
                && let Some(f) = &p.fallback
            {
                if !sync_sub.is_empty() {
                    self.flush_merged_runs_sync(list, convert_m, std::mem::take(&mut sync_sub));
                }
                let direct_only = run.items.iter().all(|it| it.direct_groups.is_some());
                run.regions = if run.use_ms_vs {
                    let cap_bytes = if direct_only {
                        let per_group = u64::from(f.layout.max_primitives) * 12;
                        u64::from(run.direct_groups_sum.max(1)) * per_group.max(1) + 256
                    } else {
                        (INDIRECT_RUN_CAP / 4).min(crate::mesh_indirect::bytes())
                    };
                    crate::mesh_indirect::regions_indices_only(&f.layout, cap_bytes)
                } else {
                    let cap_bytes = if direct_only {
                        let per_group: u64 = f.layout.bytes(1).iter().sum();
                        u64::from(run.direct_groups_sum.max(1)) * per_group.max(1) + 1024
                    } else {
                        INDIRECT_RUN_CAP.min(crate::mesh_indirect::bytes())
                    };
                    crate::mesh_indirect::regions_capped(&f.layout, cap_bytes)
                };
                run.index_bytes = run.regions.index_bytes.min(u64::from(u32::MAX)) as u32;
                let run_data = run.regions.bytes.max(16).next_multiple_of(256);
                let run_calls = run.items.len();

                if !async_sub.is_empty()
                    && (async_calls + run_calls > ASYNC_MAX_CALLS
                        || async_data + run_data > ASYNC_MAX_DATA)
                {
                    let batch_runs = std::mem::take(&mut async_sub);
                    self.execute_merged_subbatch_async(list, convert_m, batch_runs);
                    async_calls = 0;
                    async_data = 0;
                }
                async_calls += run_calls;
                async_data += run_data;
                async_sub.push(run);
            } else {
                if !async_sub.is_empty() {
                    let batch_runs = std::mem::take(&mut async_sub);
                    self.execute_merged_subbatch_async(list, convert_m, batch_runs);
                    async_calls = 0;
                    async_data = 0;
                }
                sync_sub.push(run);
            }
        }
        if !async_sub.is_empty() {
            self.execute_merged_subbatch_async(list, convert_m, async_sub);
        }
        if !sync_sub.is_empty() {
            self.flush_merged_runs_sync(list, convert_m, sync_sub);
        }
    }

    fn prepare_async_compute_run(
        &mut self,
        list: &HostList,
        run: &mut MergeRun,
    ) -> Option<AsyncComputeBind> {
        let p = crate::pipeline::host_pipeline(run.pipeline as This)?;
        let f = p.fallback.as_ref()?;
        let stage0 = p.stages.first()?;
        let t0 = stage0.translated();

        let saved_pipeline = self.pipeline;
        let saved_heaps = self.heaps;
        self.pipeline = run.pipeline;
        self.heaps = run.heaps;
        std::mem::swap(&mut self.graphics, &mut run.items[0].graphics);

        let result = (|| -> Option<AsyncComputeBind> {
            let heaps: Vec<Option<ID3D12DescriptorHeap>> = self
                .heaps
                .iter()
                .filter(|&&h| h != 0)
                .filter_map(|&h| crate::descriptor::heap(h as This).host())
                .map(|h| Some(h.heap.clone()))
                .collect();
            if heaps.is_empty() {
                return None;
            }
            heaps.iter().flatten().for_each(|h| list.keep(h));
            list.used_pipeline(&p.name);
            if run.use_ms_vs
                && let Some((idx_cs, _)) = f.ms_vs_psos()
            {
                list.keep(idx_cs);
            } else {
                list.keep(&f.compute);
            }
            list.keep(&p.root);

            self.table_failed = false;
            let made = self.tables(list, &t0.used, false);
            if self.table_failed || list.take_rebind() {
                return None;
            }

            let user_data = if let Some((param, dwords)) = stage0.user_data {
                let mut values = vec![0u32; dwords as usize];
                for u in &t0.host.user_data {
                    let fresh = made
                        .iter()
                        .find(|m| m.0 == u.slot && u.root == RootType::Table);
                    values[u.index as usize] = match fresh {
                        Some(&(_, offset)) => offset,
                        None if u.dword == victory_shader::emit::ROOT_VIEW_OFFSET => {
                            let root = self.graphics.get(usize::from(u.slot));
                            let offset = match root {
                                Some(&Root::View(address)) => crate::shadow::find(address, 1)
                                    .and_then(|s| u32::try_from(s.offset(address)).ok()),
                                _ => None,
                            };
                            match offset {
                                Some(offset) => offset,
                                None if root_view_lenient() => 0,
                                None => return None,
                            }
                        }
                        None if is_root_view(u) => {
                            let uav = u.dword == victory_shader::emit::ROOT_UAV_VIEW;
                            match self.root_view(list, false, u.slot, uav, &p.name) {
                                Some((slot, _)) => slot,
                                None => return None,
                            }
                        }
                        None => self.user_value(false, u.slot, u.root, u.dword),
                    };
                }
                Some((param, values))
            } else {
                None
            };

            let mut cbvs = Vec::with_capacity(stage0.root_cbvs.len());
            for &(slot, param) in &stage0.root_cbvs {
                if let Some(Root::View(address)) = self.graphics.get(usize::from(slot))
                    && let Some(gpu) = root_view(list, *address, false, false)
                {
                    cbvs.push((param, gpu));
                }
            }
            let mut srvs = Vec::with_capacity(stage0.root_srvs.len());
            for &(slot, param) in &stage0.root_srvs {
                if slot == victory_shader::emit::VIEW_STRIDES {
                    let heap = (self.heaps[0] != 0)
                        .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
                        .flatten();
                    let table = heap.and_then(|h| h.strides())?;
                    list.keep(table);
                    // SAFETY: live strides buffer kept on `list`.
                    srvs.push((param, unsafe { table.GetGPUVirtualAddress() }));
                } else if let Some(Root::View(address)) = self.graphics.get(usize::from(slot))
                    && let Some(gpu) = root_view(list, *address, true, false)
                {
                    srvs.push((param, gpu));
                }
            }
            let view_addresses = if let Some(param) = stage0.view_addresses {
                let gpu = (self.heaps[0] != 0)
                    .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
                    .flatten()
                    .and_then(|h| h.view_addresses())?;
                Some((param, gpu))
            } else {
                None
            };

            Some(AsyncComputeBind {
                heaps,
                heaps_key: self.heaps,
                user_data,
                cbvs,
                srvs,
                view_addresses,
            })
        })();

        std::mem::swap(&mut self.graphics, &mut run.items[0].graphics);
        self.pipeline = saved_pipeline;
        self.heaps = saved_heaps;
        result
    }

    fn execute_merged_subbatch_async(
        &mut self,
        list: &HostList,
        convert_m: &crate::mesh_indirect::Convert,
        mut runs: Vec<MergeRun>,
    ) {
        if runs.is_empty() {
            return;
        }
        let mut binds: Vec<AsyncComputeBind> = Vec::with_capacity(runs.len());
        let mut total_data = 0u64;
        let mut total_cmd = 0u64;
        let mut prep_ok = true;
        for run in &mut runs {
            match self.prepare_async_compute_run(list, run) {
                Some(b) => {
                    total_data += run.regions.bytes.max(16).next_multiple_of(256);
                    total_cmd += run.commands_len.max(16).next_multiple_of(256);
                    binds.push(b);
                }
                None => {
                    prep_ok = false;
                    break;
                }
            }
        }
        let fallback_sync = |this: &mut Self, mut runs: Vec<MergeRun>| {
            ASYNC_MESH_LOG[2].fetch_add(1, Ordering::Relaxed);
            for run in &mut runs {
                if let Some(p) = crate::pipeline::host_pipeline(run.pipeline as This)
                    && let Some(f) = &p.fallback
                {
                    run.regions = if run.use_ms_vs {
                        crate::mesh_indirect::regions_indices_only(
                            &f.layout,
                            crate::mesh_indirect::bytes(),
                        )
                    } else {
                        crate::mesh_indirect::regions(&f.layout)
                    };
                    run.index_bytes = run.regions.index_bytes as u32;
                }
            }
            this.flush_merged_runs_sync(list, convert_m, runs);
        };
        if !prep_ok {
            fallback_sync(self, runs);
            return;
        }
        let Some((data_buf, data_cap)) = crate::host::take_async_uav_buffer(total_data.max(256))
        else {
            fallback_sync(self, runs);
            return;
        };
        let Some((cmd_buf, cmd_cap)) = crate::host::take_async_uav_buffer(total_cmd.max(256)) else {
            crate::host::give_async_uav_buffers(vec![(data_buf, data_cap)]);
            fallback_sync(self, runs);
            return;
        };
        let Some(((old_d_alloc, old_d_list), had_uav_write, (c_alloc, c_list))) =
            list.split_for_async_mesh()
        else {
            crate::host::give_async_uav_buffers(vec![(data_buf, data_cap), (cmd_buf, cmd_cap)]);
            fallback_sync(self, runs);
            return;
        };

        // Re-apply fixed-function state onto the fresh `DIRECT` list `list.list`.
        self.replay_fixed_after_split(list);
        list.keep(&data_buf);
        list.keep(&cmd_buf);

        let do_clamp = crate::indirect::clamp_enabled();
        let read =
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_INDEX_BUFFER;
        let (common, uav, argument) = (
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        );

        // Assign contiguous regions inside `data_buf` and `cmd_buf`.
        let mut d_off = 0u64;
        let mut c_off = 0u64;
        for run in &mut runs {
            run.data = Some(crate::host::ScratchRegion {
                buffer: data_buf.clone(),
                offset: d_off,
                first: false,
            });
            run.commands = Some(crate::host::ScratchRegion {
                buffer: cmd_buf.clone(),
                offset: c_off,
                first: false,
            });
            d_off += run.regions.bytes.max(16).next_multiple_of(256);
            c_off += run.commands_len.max(16).next_multiple_of(256);
        }

        // Record Phase 1 + Phase 2 onto `c_list` (`D3D12_COMMAND_LIST_TYPE_COMPUTE`).
        // SAFETY: `c_list` is open; `data_buf` and `cmd_buf` start in `COMMON` and
        // transition back to `COMMON` before `c_list.Close()`.
        let cs_closed = unsafe {
            c_list.ResourceBarrier(&[
                transition(&data_buf, common, uav),
                transition(&cmd_buf, common, uav),
            ]);
            let budget = list.async_budget();
            let mut first_bind = true;
            for run in &mut runs {
                let Some(p) = crate::pipeline::host_pipeline(run.pipeline as This) else {
                    continue;
                };
                let Some(f) = &p.fallback else { continue };
                let (Some(d), Some(c)) = (&run.data, &run.commands) else {
                    continue;
                };
                let meta_dwords = (run.total_records * 4) as usize;
                let Some((meta_gpu, meta_raw)) = list.scratch((meta_dwords * 4) as u64) else {
                    continue;
                };
                run.meta_ptr = meta_raw as usize;
                let mut cursor = 0usize;
                for item in &run.items {
                    for rec_idx in 0..item.records {
                        let hdr = if let Some(x) = item.direct_groups {
                            [1u32, x, 0, 1]
                        } else {
                            let ab = item.args_buf.as_ref().unwrap();
                            let a_raw = ab.as_raw() as usize;
                            let a_slot = run
                                .buf_slots
                                .iter()
                                .position(|&(r, _)| r == a_raw)
                                .unwrap_or(0);
                            let a_off = (item.args_gpu - run.buf_slots[a_slot].1) as u32
                                + rec_idx * item.stride;
                            let (counted_bit, c_slot, c_off) = match (&item.count_buf, item.count_gpu)
                            {
                                (Some(cb), Some(cg)) => {
                                    let c_raw = cb.as_raw() as usize;
                                    let s = run
                                        .buf_slots
                                        .iter()
                                        .position(|&(r, _)| r == c_raw)
                                        .unwrap_or(0);
                                    (2u32, s as u32, (cg - run.buf_slots[s].1) as u32)
                                }
                                _ => (0u32, 0u32, 0u32),
                            };
                            let clamp_bits = if do_clamp {
                                4u32 | (u32::from(item.stride >= 8) << 3)
                                    | (u32::from(item.stride >= 12) << 4)
                            } else {
                                0u32
                            };
                            let flags = counted_bit
                                | clamp_bits
                                | ((a_slot as u32) << 8)
                                | (c_slot << 16)
                                | (rec_idx << 24);
                            [flags, a_off, c_off, item.records]
                        };
                        std::ptr::copy_nonoverlapping(
                            hdr.as_ptr(),
                            (meta_raw as *mut u32).add(cursor * 4),
                            4,
                        );
                        cursor += 1;
                    }
                }
                let base = d.buffer.GetGPUVirtualAddress() + d.offset;
                let commands_gpu = c.buffer.GetGPUVirtualAddress() + c.offset;
                let plan = if run.use_ms_vs {
                    crate::mesh_indirect::plan_merge_ms_vs(
                        run.total_records,
                        &f.layout,
                        &run.regions,
                        base,
                        run.draws_off,
                    )
                } else {
                    crate::mesh_indirect::plan_merge(
                        run.total_records,
                        &f.layout,
                        &run.regions,
                        base,
                        run.draws_off,
                        0,
                        0,
                    )
                };
                let buf_gpus: Vec<u64> = run.buf_slots.iter().map(|&(_, g)| g).collect();
                crate::mesh_indirect::record_merge(
                    &c_list,
                    convert_m,
                    &plan,
                    meta_gpu,
                    commands_gpu,
                    budget,
                    &buf_gpus,
                    first_bind,
                );
                first_bind = false;
            }

            c_list.ResourceBarrier(&[transition(&cmd_buf, uav, argument)]);

            let mut cs_heaps = [usize::MAX; 2];
            let mut cs_root = 0usize;
            let mut cs_pso = 0usize;
            let mut ran = vec![false; runs.len()];
            for (idx, (run, bind)) in runs.iter().zip(&binds).enumerate() {
                if run.meta_ptr == 0 {
                    continue;
                }
                let Some(p) = crate::pipeline::host_pipeline(run.pipeline as This) else {
                    continue;
                };
                let Some(f) = &p.fallback else { continue };
                let Some(signatures) = &f.signatures else { continue };
                let Some(c) = &run.commands else { continue };

                if cs_heaps != bind.heaps_key {
                    c_list.SetDescriptorHeaps(&bind.heaps);
                    cs_heaps = bind.heaps_key;
                    cs_root = 0;
                }
                let root_ptr = p.root.as_raw() as usize;
                if cs_root != root_ptr {
                    c_list.SetComputeRootSignature(&p.root);
                    cs_root = root_ptr;
                }
                let cs_pso_ref = if run.use_ms_vs
                    && let Some((idx_cs, _)) = f.ms_vs_psos()
                {
                    idx_cs
                } else {
                    &f.compute
                };
                let pso_ptr = cs_pso_ref.as_raw() as usize;
                if cs_pso != pso_ptr {
                    c_list.SetPipelineState(cs_pso_ref);
                    cs_pso = pso_ptr;
                }
                if let Some((param, vals)) = &bind.user_data {
                    c_list.SetComputeRoot32BitConstants(
                        *param,
                        vals.len() as u32,
                        vals.as_ptr().cast(),
                        0,
                    );
                }
                for &(param, gpu) in &bind.cbvs {
                    c_list.SetComputeRootConstantBufferView(param, gpu);
                }
                for &(param, gpu) in &bind.srvs {
                    c_list.SetComputeRootShaderResourceView(param, gpu);
                }
                if let Some((param, gpu)) = bind.view_addresses {
                    c_list.SetComputeRootShaderResourceView(param, gpu);
                }
                c_list.ExecuteIndirect(
                    &signatures.compute,
                    run.total_records,
                    &c.buffer,
                    c.offset,
                    None,
                    0,
                );
                ran[idx] = true;
            }

            c_list.ResourceBarrier(&[
                transition(&data_buf, uav, common),
                transition(&cmd_buf, argument, common),
            ]);
            c_list.Close().map(|()| ran)
        };

        let ran = match cs_closed {
            Ok(ran) => ran,
            Err(e) => {
                once!(error = %e, "async_mesh compute command list did not close; falling back to sync");
                crate::host::HostList::park_unused_async_compute((c_alloc, c_list));
                // Keep `old_d_list` in sequence with an empty closed compute list, or
                // run this subbatch synchronously on the new `list.list` after pushing a no-op?
                // Even simpler: open a fresh empty compute list so `old_d_list` still runs in order!
                if let Some(host) = crate::host::host()
                    && let Ok(empty_alloc) =
                        unsafe { host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE) }
                    && let Ok(empty_cs) = unsafe {
                        host.device.CreateCommandList::<_, _, ID3D12GraphicsCommandList>(
                            0,
                            D3D12_COMMAND_LIST_TYPE_COMPUTE,
                            &empty_alloc,
                            None,
                        )
                    }
                    && unsafe { empty_cs.Close() }.is_ok()
                {
                    list.push_async_step(crate::host::AsyncStep {
                        direct_before: (old_d_alloc, old_d_list),
                        had_uav_write,
                        compute: (empty_alloc, empty_cs),
                        bufs: vec![(data_buf, data_cap), (cmd_buf, cmd_cap)],
                    });
                }
                fallback_sync(self, runs);
                return;
            }
        };

        // Record Phase 3 onto `list.list` (`DIRECT`, ordered after `c_list` via `c2d_fence`).
        let l = &list.list;
        // SAFETY: `list.list` is open; `data_buf` and `cmd_buf` arrive in `COMMON`.
        unsafe {
            l.ResourceBarrier(&[
                transition(&data_buf, common, read),
                transition(&cmd_buf, common, argument),
            ]);
        }

        let saved_pipeline = self.pipeline;
        let saved_heaps = self.heaps;
        let saved_graphics = std::mem::take(&mut self.graphics);
        let mut set_topo = false;
        let per_item_state = batch_state();
        let mut applied: Option<ItemState> = None;

        for (idx, run) in runs.iter_mut().enumerate() {
            if !ran[idx] {
                continue;
            }
            let Some(p) = crate::pipeline::host_pipeline(run.pipeline as This) else {
                continue;
            };
            let Some(f) = &p.fallback else { continue };
            let Some(signatures) = &f.signatures else { continue };
            let Some(sig) = signatures.draw_merged.as_ref() else {
                continue;
            };
            let (Some(d), Some(c)) = (&run.data, &run.commands) else {
                continue;
            };
            if per_item_state {
                run.state.apply(l, applied.as_ref());
                applied = Some(run.state.clone());
            }
            self.pipeline = run.pipeline;
            self.heaps = run.heaps;
            std::mem::swap(&mut self.graphics, &mut run.items[0].graphics);
            let ms_vs_pso = if run.use_ms_vs {
                f.ms_vs_psos().map(|(_, vs)| vs)
            } else {
                None
            };
            let prepared = match ms_vs_pso {
                Some(vs_pso) => self.prepare_ms_vs(list, p, vs_pso),
                None => self.prepare_for(list, false, true),
            };
            std::mem::swap(&mut self.graphics, &mut run.items[0].graphics);
            if prepared {
                // SAFETY: live scratch buffer and open `DIRECT` list with graphics PSO bound.
                unsafe {
                    let base = d.buffer.GetGPUVirtualAddress() + d.offset;
                    if ms_vs_pso.is_none() {
                        for (param, at) in f
                            .inputs
                            .into_iter()
                            .zip([0, run.regions.indices, run.regions.prims])
                        {
                            l.SetGraphicsRootShaderResourceView(param, base + at);
                        }
                    }
                    if !set_topo {
                        l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
                        set_topo = true;
                    }
                    l.IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW {
                        BufferLocation: base + run.regions.indices,
                        SizeInBytes: run.index_bytes,
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                    }));
                    std::mem::swap(&mut self.graphics, &mut run.items[0].graphics);
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| {
                        self.op_text(
                            format!("async mesh {} drawn", run.total_records),
                            false,
                        )
                    });
                    std::mem::swap(&mut self.graphics, &mut run.items[0].graphics);
                    l.ExecuteIndirect(
                        sig,
                        run.total_records,
                        &c.buffer,
                        c.offset + u64::from(run.draws_off),
                        None,
                        0,
                    );
                }
            }
        }

        if let Some(was) = &applied {
            ItemState::of(&self.fixed).apply(l, Some(was));
        }
        self.pipeline = saved_pipeline;
        self.heaps = saved_heaps;
        self.graphics = saved_graphics;
        if set_topo {
            self.set_topology_raw(list, self.topology);
        }

        // Return `data_buf` and `cmd_buf` to `COMMON` for clean multi-engine reuse.
        // SAFETY: open `DIRECT` list and live buffers.
        unsafe {
            l.ResourceBarrier(&[
                transition(&data_buf, read, common),
                transition(&cmd_buf, argument, common),
            ]);
        }

        list.push_async_step(crate::host::AsyncStep {
            direct_before: (old_d_alloc, old_d_list),
            had_uav_write,
            compute: (c_alloc, c_list),
            bufs: vec![(data_buf, data_cap), (cmd_buf, cmd_cap)],
        });
    }

    fn execute_merged_subbatch(
        &mut self,
        list: &HostList,
        convert_m: &crate::mesh_indirect::Convert,
        runs: &mut [MergeRun],
    ) {
        #[cfg(feature = "diagnostics")]
        let diag = crate::live::diag_timers();
        #[cfg(feature = "diagnostics")]
        let t_p1 = diag.then(std::time::Instant::now);
        let do_clamp = crate::indirect::clamp_enabled();
        let l = &list.list;
        let read =
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_INDEX_BUFFER;
        let (common, uav, argument) = (
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        );
        let mut first_seen: Vec<usize> = Vec::new();
        let mut init_barriers: Vec<D3D12_RESOURCE_BARRIER> = Vec::with_capacity(1 + runs.len() * 2);
        init_barriers.push(D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        });
        let mut cmd_bufs: Vec<usize> = Vec::new();
        let mut cmd_idx: Vec<usize> = Vec::new();
        let mut data_bufs: Vec<usize> = Vec::new();
        let mut data_idx: Vec<usize> = Vec::new();
        for (i, run) in runs.iter().enumerate() {
            let (Some(d), Some(c)) = (&run.data, &run.commands) else {
                continue;
            };
            let dp = d.buffer.as_raw() as usize;
            if d.first && !first_seen.contains(&dp) {
                first_seen.push(dp);
                init_barriers.push(transition(&d.buffer, common, uav));
            }
            if !data_bufs.contains(&dp) {
                data_bufs.push(dp);
                data_idx.push(i);
            }
            let cp = c.buffer.as_raw() as usize;
            if c.first && !first_seen.contains(&cp) {
                first_seen.push(cp);
                init_barriers.push(transition(&c.buffer, common, uav));
            }
            if !cmd_bufs.contains(&cp) {
                cmd_bufs.push(cp);
                cmd_idx.push(i);
            }
        }
        // SAFETY: an open list and live buffers kept on `list`.
        #[cfg(feature = "diagnostics")]
        let t_bar0 = diag.then(std::time::Instant::now);
        unsafe { l.ResourceBarrier(&init_barriers) };
        #[cfg(feature = "diagnostics")]
        if let Some(t_bar0) = t_bar0 {
            crate::copystat::flush_mesh_step(crate::copystat::FlushMeshStep::Barriers, t_bar0);
        }

        // Phase 1: one `ConvertMerge` or `ConvertFlat` dispatch per MergeRun.
        #[cfg(feature = "diagnostics")]
        let t_p1_meta = diag.then(std::time::Instant::now);
        let has_flat = runs.iter().any(|r| r.use_flat);
        let cmd_read_state = if has_flat {
            argument
                | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
        } else {
            argument
        };
        let budget = list.budget();
        let mut last_convert_kind = 0u8;
        for run in runs.iter_mut() {
            let Some(p) = crate::pipeline::host_pipeline(run.pipeline as This) else {
                continue;
            };
            let Some(f) = &p.fallback else { continue };
            let (Some(d), Some(c)) = (&run.data, &run.commands) else {
                continue;
            };
            let meta_dwords =
                (run.total_records * (4 + run.cs_ud_dwords + run.gfx_ud_dwords)) as usize;
            let Some((meta_gpu, meta_raw)) = list.scratch((meta_dwords * 4) as u64) else {
                continue;
            };
            run.meta_ptr = meta_raw as usize;
            // Write the 4-dword per-record headers into mapped upload memory;
            // Phase 2/3 fill `cs_ud`/`gfx_ud` slices (if any) before submission.
            let mut cursor = 0usize;
            for item in &run.items {
                for rec_idx in 0..item.records {
                    let hdr = if let Some(x) = item.direct_groups {
                        [1u32, x, 0, 1]
                    } else {
                        let ab = item.args_buf.as_ref().unwrap();
                        let a_raw = ab.as_raw() as usize;
                        let a_slot = run
                            .buf_slots
                            .iter()
                            .position(|&(r, _)| r == a_raw)
                            .unwrap_or(0);
                        let a_off = (item.args_gpu - run.buf_slots[a_slot].1) as u32
                            + rec_idx * item.stride;
                        let (counted_bit, c_slot, c_off) = match (&item.count_buf, item.count_gpu) {
                            (Some(cb), Some(cg)) => {
                                let c_raw = cb.as_raw() as usize;
                                let s = run
                                    .buf_slots
                                    .iter()
                                    .position(|&(r, _)| r == c_raw)
                                    .unwrap_or(0);
                                (2u32, s as u32, (cg - run.buf_slots[s].1) as u32)
                            }
                            _ => (0u32, 0u32, 0u32),
                        };
                        let clamp_bits = if do_clamp {
                            4u32 | (u32::from(item.stride >= 8) << 3)
                                | (u32::from(item.stride >= 12) << 4)
                        } else {
                            0u32
                        };
                        let flags = counted_bit
                            | clamp_bits
                            | ((a_slot as u32) << 8)
                            | (c_slot << 16)
                            | (rec_idx << 24);
                        [flags, a_off, c_off, item.records]
                    };
                    // SAFETY: `meta_raw` has `meta_dwords` u32s in mapped upload memory.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            hdr.as_ptr(),
                            (meta_raw as *mut u32).add(cursor * 4),
                            4,
                        );
                    }
                    cursor += 1;
                }
            }
            // SAFETY: live scratch buffers.
            let (base, commands_gpu) = unsafe {
                (
                    d.buffer.GetGPUVirtualAddress() + d.offset,
                    c.buffer.GetGPUVirtualAddress() + c.offset,
                )
            };
            let buf_gpus: Vec<u64> = run.buf_slots.iter().map(|&(_, g)| g).collect();
            if run.use_flat {
                let Some(convert_f) = crate::mesh_indirect::convert_flat() else {
                    run.meta_ptr = 0;
                    continue;
                };
                let plan = crate::mesh_indirect::plan_flat(
                    run.total_records,
                    &f.layout,
                    &run.regions,
                    run.cs_ud_dwords,
                    run.gfx_ud_dwords,
                );
                crate::mesh_indirect::record_flat(
                    l,
                    convert_f,
                    &plan,
                    meta_gpu,
                    commands_gpu,
                    budget,
                    &buf_gpus,
                    last_convert_kind != 2,
                );
                last_convert_kind = 2;
            } else {
                let plan = if run.use_ms_vs {
                    crate::mesh_indirect::plan_merge_ms_vs(
                        run.total_records,
                        &f.layout,
                        &run.regions,
                        base,
                        run.draws_off,
                    )
                } else {
                    crate::mesh_indirect::plan_merge(
                        run.total_records,
                        &f.layout,
                        &run.regions,
                        base,
                        run.draws_off,
                        run.cs_ud_dwords,
                        run.gfx_ud_dwords,
                    )
                };
                crate::mesh_indirect::record_merge(
                    l,
                    convert_m,
                    &plan,
                    meta_gpu,
                    commands_gpu,
                    budget,
                    &buf_gpus,
                    last_convert_kind != 1,
                );
                last_convert_kind = 1;
            }
        }
        #[cfg(feature = "diagnostics")]
        if let Some(t_p1_meta) = t_p1_meta {
            crate::copystat::flush_mesh_step(crate::copystat::FlushMeshStep::P1Meta, t_p1_meta);
        }
        self.host_pipeline = 0;
        self.host_roots[1] = 0;

        // Barrier A: unique command buffers UAV -> INDIRECT_ARGUMENT (+ SRV for `t3` when flat).
        #[cfg(feature = "diagnostics")]
        let t_bar_a = diag.then(std::time::Instant::now);
        let cmd_to_arg: Vec<_> = cmd_idx
            .iter()
            .filter_map(|&i| {
                runs[i]
                    .commands
                    .as_ref()
                    .map(|c| transition(&c.buffer, uav, cmd_read_state))
            })
            .collect();
        // SAFETY: an open list and live buffers.
        unsafe { l.ResourceBarrier(&cmd_to_arg) };
        #[cfg(feature = "diagnostics")]
        if let Some(t_bar_a) = t_bar_a {
            crate::copystat::flush_mesh_step(crate::copystat::FlushMeshStep::Barriers, t_bar_a);
        }
        #[cfg(feature = "diagnostics")]
        if let Some(t_p1) = t_p1 {
            crate::copystat::indirect_step(crate::copystat::IndirectStep::BatchP1, t_p1);
        }

        let saved_pipeline = self.pipeline;
        let saved_heaps = self.heaps;
        let saved_graphics = std::mem::take(&mut self.graphics);

        // Phase 2: one compute `ExecuteIndirect` per MergeRun.
        let mut ran = vec![false; runs.len()];
        for (idx, run) in runs.iter_mut().enumerate() {
            if run.meta_ptr == 0 {
                continue;
            }
            let Some(p) = crate::pipeline::host_pipeline(run.pipeline as This) else {
                continue;
            };
            let Some(f) = &p.fallback else { continue };
            let Some(c) = &run.commands else { continue };

            if run.use_flat {
                let (Some(flat), Some(flat_sigs), Some(d)) = (
                    f.flat_pipeline(),
                    crate::mesh_indirect::flat_signatures(),
                    &run.data,
                ) else {
                    continue;
                };
                self.pipeline = run.pipeline;
                self.heaps = run.heaps;
                std::mem::swap(&mut self.graphics, &mut run.items[0].graphics);
                #[cfg(feature = "diagnostics")]
                let t_p2b = diag.then(std::time::Instant::now);
                let bound = self.bind_as_with(
                    list,
                    &flat.root,
                    &p.name,
                    flat.marks,
                    flat.mesh_marks,
                    &flat.compute,
                    &flat.stages[..1],
                    false,
                    true,
                );
                #[cfg(feature = "diagnostics")]
                if let Some(t_p2b) = t_p2b {
                    crate::copystat::flush_mesh_step_ns(
                        crate::copystat::FlushMeshStep::P2Bind,
                        t_p2b.elapsed().as_nanos() as u64,
                    );
                }
                std::mem::swap(&mut self.graphics, &mut run.items[0].graphics);

                let mut rebound = false;
                if bound && run.cs_ud_dwords > 0 {
                    #[cfg(feature = "diagnostics")]
                    let t_ud = diag.then(std::time::Instant::now);
                    let cs_base_words = (run.total_records * 4) as usize;
                    let mut rec_at = 0usize;
                    let mut prev_resolved: Option<Option<Vec<u32>>> = None;
                    for i in 0..run.items.len() {
                        let same_prev =
                            i > 0 && (run.all_same_roots || run.items[i].graphics == run.items[i - 1].graphics);
                        let resolved = if same_prev {
                            #[cfg(feature = "diagnostics")]
                            if diag {
                                crate::copystat::flush_mesh_aux(4, 1);
                            }
                            prev_resolved.clone().flatten()
                        } else {
                            #[cfg(feature = "diagnostics")]
                            if diag {
                                crate::copystat::flush_mesh_aux(3, 1);
                            }
                            std::mem::swap(&mut self.graphics, &mut run.items[i].graphics);
                            let (r, did_rebind) = self.resolve_stage_user_data(
                                list,
                                &flat.root,
                                p,
                                &flat.compute,
                                &p.stages[0],
                                run.cs_ud_dwords,
                                true,
                            );
                            rebound |= did_rebind;
                            std::mem::swap(&mut self.graphics, &mut run.items[i].graphics);
                            prev_resolved = Some(r.clone());
                            r
                        };
                        for _ in 0..run.items[i].records {
                            // SAFETY: mapped upload buffer `run.meta_ptr` sized for `meta_dwords`.
                            unsafe {
                                let dst = (run.meta_ptr as *mut u32)
                                    .add(cs_base_words + rec_at * run.cs_ud_dwords as usize);
                                match &resolved {
                                    Some(vals) => {
                                        std::ptr::copy_nonoverlapping(
                                            vals.as_ptr(),
                                            dst,
                                            run.cs_ud_dwords as usize,
                                        );
                                    }
                                    None => {
                                        std::ptr::write_bytes(dst, 0, run.cs_ud_dwords as usize);
                                        let hdr_flags = (run.meta_ptr as *mut u32).add(rec_at * 4);
                                        *hdr_flags |= 32u32;
                                    }
                                }
                            }
                            rec_at += 1;
                        }
                    }
                    #[cfg(feature = "diagnostics")]
                    if let Some(t_ud) = t_ud {
                        crate::copystat::flush_mesh_step(crate::copystat::FlushMeshStep::P2UserData, t_ud);
                    }
                }
                if bound && rebound {
                    std::mem::swap(&mut self.graphics, &mut run.items[0].graphics);
                    let _ = self.bind_as_with(
                        list,
                        &flat.root,
                        &p.name,
                        flat.marks,
                        flat.mesh_marks,
                        &flat.compute,
                        &flat.stages[..1],
                        false,
                        true,
                    );
                    std::mem::swap(&mut self.graphics, &mut run.items[0].graphics);
                }
                #[cfg(feature = "diagnostics")]
                if let Some(t_p2b) = t_p2b {
                    crate::copystat::indirect_step(crate::copystat::IndirectStep::BatchP2Bind, t_p2b);
                }

                if bound {
                    #[cfg(feature = "diagnostics")]
                    let t_p2e = diag.then(std::time::Instant::now);
                    std::mem::swap(&mut self.graphics, &mut run.items[0].graphics);
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| {
                        self.op_text(
                            format!("flat mesh {} as compute", run.total_records),
                            false,
                        )
                    });
                    std::mem::swap(&mut self.graphics, &mut run.items[0].graphics);
                    // SAFETY: live scratch buffers, `commands` in `INDIRECT_ARGUMENT | SRV`,
                    // `data` in `UAV`, flat compute PSO + root sig bound.
                    unsafe {
                        let base = d.buffer.GetGPUVirtualAddress() + d.offset;
                        let table_gpu = c.buffer.GetGPUVirtualAddress()
                            + c.offset
                            + u64::from(crate::mesh_indirect::FLAT_TABLE_OFF);
                        for (param, at) in flat
                            .outputs
                            .into_iter()
                            .zip([0, run.regions.indices, run.regions.prims])
                        {
                            l.SetComputeRootUnorderedAccessView(param, base + at);
                        }
                        l.SetComputeRootShaderResourceView(flat.table, table_gpu);
                        l.ExecuteIndirect(
                            &flat_sigs.dispatch,
                            1,
                            &c.buffer,
                            c.offset + u64::from(crate::mesh_indirect::FLAT_DISPATCH_OFF),
                            None,
                            0,
                        );
                    }
                    #[cfg(feature = "diagnostics")]
                    if let Some(t_p2e) = t_p2e {
                        crate::copystat::indirect_step(
                            crate::copystat::IndirectStep::BatchP2Exec,
                            t_p2e,
                        );
                        crate::copystat::flush_mesh_step(
                            crate::copystat::FlushMeshStep::P2Exec,
                            t_p2e,
                        );
                    }
                    ran[idx] = true;
                }
                continue;
            }

            let Some(signatures) = &f.signatures else { continue };
            self.pipeline = run.pipeline;
            self.heaps = run.heaps;
            std::mem::swap(&mut self.graphics, &mut run.items[0].graphics);
            #[cfg(feature = "diagnostics")]
            let t_p2b = diag.then(std::time::Instant::now);
            let cs_pso_ref = if run.use_ms_vs
                && let Some((idx_cs, _)) = f.ms_vs_psos()
            {
                idx_cs
            } else {
                &f.compute
            };
            let bound = self.bind_as(list, p, cs_pso_ref, &p.stages[..1], false, true);
            std::mem::swap(&mut self.graphics, &mut run.items[0].graphics);

            if bound && !run.all_same_roots && run.cs_ud_dwords > 0 {
                let cs_base_words = (run.total_records * 4) as usize;
                let mut rec_at = 0usize;
                for item in &mut run.items {
                    std::mem::swap(&mut self.graphics, &mut item.graphics);
                    let (resolved, _) = self.resolve_stage_user_data(
                        list,
                        &p.root,
                        p,
                        &f.compute,
                        &p.stages[0],
                        run.cs_ud_dwords,
                        true,
                    );
                    std::mem::swap(&mut self.graphics, &mut item.graphics);
                    for _ in 0..item.records {
                        // SAFETY: mapped upload buffer `run.meta_ptr` sized for `meta_dwords`.
                        unsafe {
                            let dst = (run.meta_ptr as *mut u32)
                                .add(cs_base_words + rec_at * run.cs_ud_dwords as usize);
                            match &resolved {
                                Some(vals) => {
                                    std::ptr::copy_nonoverlapping(
                                        vals.as_ptr(),
                                        dst,
                                        run.cs_ud_dwords as usize,
                                    );
                                }
                                None => {
                                    std::ptr::write_bytes(dst, 0, run.cs_ud_dwords as usize);
                                    let hdr_flags = (run.meta_ptr as *mut u32).add(rec_at * 4);
                                    *hdr_flags |= 32u32;
                                }
                            }
                        }
                        rec_at += 1;
                    }
                }
            }
            #[cfg(feature = "diagnostics")]
            if let Some(t_p2b) = t_p2b {
                crate::copystat::indirect_step(crate::copystat::IndirectStep::BatchP2Bind, t_p2b);
            }

            if bound {
                let sig = if !run.all_same_roots && run.cs_ud_dwords > 0 {
                    signatures.compute_ud.as_ref().map(|(s, _)| s)
                } else {
                    Some(&signatures.compute)
                };
                if let Some(sig) = sig {
                    #[cfg(feature = "diagnostics")]
                    let t_p2e = diag.then(std::time::Instant::now);
                    std::mem::swap(&mut self.graphics, &mut run.items[0].graphics);
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| {
                        self.op_text(
                            format!("indirect mesh {} as compute", run.total_records),
                            false,
                        )
                    });
                    std::mem::swap(&mut self.graphics, &mut run.items[0].graphics);
                    // SAFETY: an open list with compute pass bound and commands in INDIRECT_ARGUMENT.
                    unsafe {
                        l.ExecuteIndirect(
                            sig,
                            run.total_records,
                            &c.buffer,
                            c.offset,
                            None,
                            0,
                        );
                    }
                    #[cfg(feature = "diagnostics")]
                    if let Some(t_p2e) = t_p2e {
                        crate::copystat::indirect_step(
                            crate::copystat::IndirectStep::BatchP2Exec,
                            t_p2e,
                        );
                        crate::copystat::flush_mesh_step(
                            crate::copystat::FlushMeshStep::P2Exec,
                            t_p2e,
                        );
                    }
                    ran[idx] = true;
                }
            }
        }

        // Barrier B: unique data buffers UAV -> READ.
        #[cfg(feature = "diagnostics")]
        let t_bar_mid = diag.then(std::time::Instant::now);
        let data_to_read: Vec<_> = data_idx
            .iter()
            .filter_map(|&i| runs[i].data.as_ref().map(|d| transition(&d.buffer, uav, read)))
            .collect();
        // SAFETY: an open list and live buffers.
        unsafe { l.ResourceBarrier(&data_to_read) };
        #[cfg(feature = "diagnostics")]
        if let Some(t_bar_mid) = t_bar_mid {
            crate::copystat::flush_mesh_step(crate::copystat::FlushMeshStep::Barriers, t_bar_mid);
        }

        // Phase 3: one graphics draw `ExecuteIndirect` per MergeRun, with `t0`-`t2`
        // and `IASetIndexBuffer` bound once for the run (`BaseVertexLocation` shifts `t0`).
        let mut set_topo = false;
        let per_item_state = batch_state();
        let mut applied: Option<ItemState> = None;
        for (idx, run) in runs.iter_mut().enumerate() {
            if !ran[idx] {
                continue;
            }
            let Some(p) = crate::pipeline::host_pipeline(run.pipeline as This) else {
                continue;
            };
            let Some(f) = &p.fallback else { continue };
            let (Some(d), Some(c)) = (&run.data, &run.commands) else {
                continue;
            };
            if per_item_state {
                run.state.apply(l, applied.as_ref());
                applied = Some(run.state.clone());
            }

            if run.use_flat {
                let (Some(flat), Some(flat_sigs)) =
                    (f.flat_pipeline(), crate::mesh_indirect::flat_signatures())
                else {
                    continue;
                };
                self.pipeline = run.pipeline;
                self.heaps = run.heaps;
                std::mem::swap(&mut self.graphics, &mut run.items[0].graphics);
                #[cfg(feature = "diagnostics")]
                let t_p3p = diag.then(std::time::Instant::now);
                let prepared = self.prepare_flat_draw(list, p, flat);
                #[cfg(feature = "diagnostics")]
                if let Some(t_p3p) = t_p3p {
                    crate::copystat::flush_mesh_step(crate::copystat::FlushMeshStep::P3Prep, t_p3p);
                }
                std::mem::swap(&mut self.graphics, &mut run.items[0].graphics);

                if prepared && run.gfx_ud_dwords > 0 && p.stages.len() > 1 {
                    #[cfg(feature = "diagnostics")]
                    let t_ud3 = diag.then(std::time::Instant::now);
                    let gfx_base_words = (run.total_records * (4 + run.cs_ud_dwords)) as usize;
                    let mut rec_at = 0usize;
                    let mut prev_resolved: Option<Option<Vec<u32>>> = None;
                    for i in 0..run.items.len() {
                        let same_prev =
                            i > 0 && (run.all_same_roots || run.items[i].graphics == run.items[i - 1].graphics);
                        let resolved = if same_prev {
                            #[cfg(feature = "diagnostics")]
                            if diag {
                                crate::copystat::flush_mesh_aux(4, 1);
                            }
                            prev_resolved.clone().flatten()
                        } else {
                            #[cfg(feature = "diagnostics")]
                            if diag {
                                crate::copystat::flush_mesh_aux(3, 1);
                            }
                            std::mem::swap(&mut self.graphics, &mut run.items[i].graphics);
                            let (r, _) = self.resolve_stage_user_data(
                                list,
                                &flat.root,
                                p,
                                &flat.graphics,
                                &p.stages[1],
                                run.gfx_ud_dwords,
                                false,
                            );
                            std::mem::swap(&mut self.graphics, &mut run.items[i].graphics);
                            prev_resolved = Some(r.clone());
                            r
                        };
                        for _ in 0..run.items[i].records {
                            // SAFETY: mapped upload buffer `run.meta_ptr` sized for `meta_dwords`.
                            unsafe {
                                let dst = (run.meta_ptr as *mut u32)
                                    .add(gfx_base_words + rec_at * run.gfx_ud_dwords as usize);
                                match &resolved {
                                    Some(vals) => {
                                        std::ptr::copy_nonoverlapping(
                                            vals.as_ptr(),
                                            dst,
                                            run.gfx_ud_dwords as usize,
                                        );
                                    }
                                    None => {
                                        std::ptr::write_bytes(dst, 0, run.gfx_ud_dwords as usize);
                                        let hdr_flags = (run.meta_ptr as *mut u32).add(rec_at * 4);
                                        *hdr_flags |= 32u32;
                                    }
                                }
                            }
                            rec_at += 1;
                        }
                    }
                    #[cfg(feature = "diagnostics")]
                    if let Some(t_ud3) = t_ud3 {
                        crate::copystat::flush_mesh_step(crate::copystat::FlushMeshStep::P3UserData, t_ud3);
                    }
                }
                #[cfg(feature = "diagnostics")]
                if let Some(t_p3p) = t_p3p {
                    crate::copystat::indirect_step(crate::copystat::IndirectStep::BatchP3Prep, t_p3p);
                }

                if prepared {
                    #[cfg(feature = "diagnostics")]
                    let t_p3e = diag.then(std::time::Instant::now);
                    // SAFETY: live scratch buffers, `flat.graphics` + `flat.root` bound.
                    unsafe {
                        let base = d.buffer.GetGPUVirtualAddress() + d.offset;
                        let table_gpu = c.buffer.GetGPUVirtualAddress()
                            + c.offset
                            + u64::from(crate::mesh_indirect::FLAT_TABLE_OFF);
                        for (param, at) in flat
                            .inputs
                            .into_iter()
                            .zip([0, run.regions.indices, run.regions.prims])
                        {
                            l.SetGraphicsRootShaderResourceView(param, base + at);
                        }
                        l.SetGraphicsRootShaderResourceView(flat.table, table_gpu);
                        if !set_topo {
                            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
                            set_topo = true;
                        }
                        l.IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW {
                            BufferLocation: base + run.regions.indices,
                            SizeInBytes: run.index_bytes,
                            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                        }));
                        std::mem::swap(&mut self.graphics, &mut run.items[0].graphics);
                        #[cfg(feature = "diagnostics")]
                        list.note_op(|| {
                            self.op_text(format!("flat mesh {} drawn", run.total_records), false)
                        });
                        std::mem::swap(&mut self.graphics, &mut run.items[0].graphics);
                        l.ExecuteIndirect(
                            &flat_sigs.draw_indexed,
                            1,
                            &c.buffer,
                            c.offset + u64::from(crate::mesh_indirect::FLAT_DRAW_OFF),
                            None,
                            0,
                        );
                    }
                    #[cfg(feature = "diagnostics")]
                    if let Some(t_p3e) = t_p3e {
                        crate::copystat::indirect_step(
                            crate::copystat::IndirectStep::BatchP3Exec,
                            t_p3e,
                        );
                        crate::copystat::flush_mesh_step(
                            crate::copystat::FlushMeshStep::P3Exec,
                            t_p3e,
                        );
                    }
                }
                continue;
            }

            let Some(signatures) = &f.signatures else { continue };
            self.pipeline = run.pipeline;
            self.heaps = run.heaps;
            std::mem::swap(&mut self.graphics, &mut run.items[0].graphics);
            #[cfg(feature = "diagnostics")]
            let t_p3p = diag.then(std::time::Instant::now);
            let ms_vs_pso = if run.use_ms_vs {
                f.ms_vs_psos().map(|(_, vs)| vs)
            } else {
                None
            };
            let prepared = match ms_vs_pso {
                Some(vs_pso) => self.prepare_ms_vs(list, p, vs_pso),
                None => self.prepare_for(list, false, true),
            };
            std::mem::swap(&mut self.graphics, &mut run.items[0].graphics);

            if prepared && !run.all_same_roots && run.gfx_ud_dwords > 0 && p.stages.len() > 1 {
                let gfx_base_words = (run.total_records * (4 + run.cs_ud_dwords)) as usize;
                let mut rec_at = 0usize;
                for item in &mut run.items {
                    std::mem::swap(&mut self.graphics, &mut item.graphics);
                    let (resolved, _) = self.resolve_stage_user_data(
                        list,
                        &p.root,
                        p,
                        &p.pso,
                        &p.stages[1],
                        run.gfx_ud_dwords,
                        false,
                    );
                    std::mem::swap(&mut self.graphics, &mut item.graphics);
                    for _ in 0..item.records {
                        // SAFETY: mapped upload buffer `run.meta_ptr` sized for `meta_dwords`.
                        unsafe {
                            let dst = (run.meta_ptr as *mut u32)
                                .add(gfx_base_words + rec_at * run.gfx_ud_dwords as usize);
                            match &resolved {
                                Some(vals) => {
                                    std::ptr::copy_nonoverlapping(
                                        vals.as_ptr(),
                                        dst,
                                        run.gfx_ud_dwords as usize,
                                    );
                                }
                                None => {
                                    std::ptr::write_bytes(dst, 0, run.gfx_ud_dwords as usize);
                                    let hdr_flags = (run.meta_ptr as *mut u32).add(rec_at * 4);
                                    *hdr_flags |= 32u32;
                                }
                            }
                        }
                        rec_at += 1;
                    }
                }
            }
            #[cfg(feature = "diagnostics")]
            if let Some(t_p3p) = t_p3p {
                crate::copystat::indirect_step(crate::copystat::IndirectStep::BatchP3Prep, t_p3p);
            }

            if prepared {
                let sig = if !run.all_same_roots && run.gfx_ud_dwords > 0 {
                    signatures.draw_ud.as_ref().map(|(s, _)| s)
                } else {
                    signatures.draw_merged.as_ref()
                };
                if let Some(sig) = sig {
                    #[cfg(feature = "diagnostics")]
                    let t_p3e = diag.then(std::time::Instant::now);
                    // SAFETY: live scratch buffer.
                    let base = unsafe { d.buffer.GetGPUVirtualAddress() } + d.offset;
                    // SAFETY: an open list with the draw bound.
                    unsafe {
                        if ms_vs_pso.is_none() {
                            for (param, at) in f
                                .inputs
                                .into_iter()
                                .zip([0, run.regions.indices, run.regions.prims])
                            {
                                l.SetGraphicsRootShaderResourceView(param, base + at);
                            }
                        }
                        if !set_topo {
                            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
                            set_topo = true;
                        }
                        l.IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW {
                            BufferLocation: base + run.regions.indices,
                            SizeInBytes: run.index_bytes,
                            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                        }));
                        std::mem::swap(&mut self.graphics, &mut run.items[0].graphics);
                        #[cfg(feature = "diagnostics")]
                        list.note_op(|| {
                            self.op_text(format!("indirect mesh {} drawn", run.total_records), false)
                        });
                        std::mem::swap(&mut self.graphics, &mut run.items[0].graphics);
                        l.ExecuteIndirect(
                            sig,
                            run.total_records,
                            &c.buffer,
                            c.offset + u64::from(run.draws_off),
                            None,
                            0,
                        );
                    }
                    #[cfg(feature = "diagnostics")]
                    if let Some(t_p3e) = t_p3e {
                        crate::copystat::indirect_step(
                            crate::copystat::IndirectStep::BatchP3Exec,
                            t_p3e,
                        );
                        crate::copystat::flush_mesh_step(
                            crate::copystat::FlushMeshStep::P3Exec,
                            t_p3e,
                        );
                    }
                }
            }
        }

        if let Some(was) = &applied {
            ItemState::of(&self.fixed).apply(l, Some(was));
        }
        self.pipeline = saved_pipeline;
        self.heaps = saved_heaps;
        self.graphics = saved_graphics;
        if set_topo {
            self.set_topology_raw(list, self.topology);
        }

        // Barrier C: restore unique data (READ->UAV) and command (cmd_read_state->UAV) buffers.
        let mut restore: Vec<D3D12_RESOURCE_BARRIER> =
            Vec::with_capacity(data_idx.len() + cmd_idx.len());
        for &i in &data_idx {
            if let Some(d) = &runs[i].data {
                restore.push(transition(&d.buffer, read, uav));
            }
        }
        for &i in &cmd_idx {
            if let Some(c) = &runs[i].commands {
                restore.push(transition(&c.buffer, cmd_read_state, uav));
            }
        }
        // SAFETY: an open list and live buffers.
        unsafe { l.ResourceBarrier(&restore) };
    }

    /// Resolves `stage`'s `tables()` + `user_data` dwords for `self.graphics`
    /// without rebinding the PSO/root signature (unless a depth-twin copy ran).
    /// Returns `(values, rebound)`.
    #[allow(clippy::too_many_arguments)]
    fn resolve_stage_user_data(
        &mut self,
        list: &HostList,
        root_sig: &ID3D12RootSignature,
        p: &HostPipeline,
        pso: &ID3D12PipelineState,
        stage: &crate::pipeline::host::Stage,
        dwords: u32,
        compute: bool,
    ) -> (Option<Vec<u32>>, bool) {
        let _writer = list.writer_uses_memory(stage.memory.is_some());
        let t = stage.translated();
        self.table_failed = false;
        let made = self.tables(list, &t.used, false);
        let rebound = list.take_rebind();
        if rebound {
            let root = root_sig.as_raw() as usize;
            // SAFETY: an open list, live root signature and PSO.
            unsafe {
                if compute {
                    list.list.SetComputeRootSignature(root_sig);
                }
                list.list.SetPipelineState(pso);
            }
            self.host_pipeline = pso.as_raw() as usize;
            self.host_roots[1] = if compute { root } else { 0 };
        }
        if self.table_failed {
            return (None, rebound);
        }
        let mut values = vec![0u32; dwords as usize];
        let mut roots = Vec::new();
        for u in &t.host.user_data {
            if u.root == RootType::Descriptor
                && u.dword == 0
                && let Some(Root::View(address)) = self.graphics.get(usize::from(u.slot))
                && let Some(shadow) = crate::shadow::find(*address, 1)
            {
                let uav = t.used.iter().any(|r| {
                    r.slot == u.slot
                        && r.root == RootType::Descriptor
                        && r.kind == ResourceType::Uav
                });
                roots.push((*address, uav.then_some(shadow)));
            }
            let fresh = made
                .iter()
                .find(|m| m.0 == u.slot && u.root == RootType::Table);
            values[u.index as usize] = match fresh {
                Some(&(_, offset)) => offset,
                None if u.dword == victory_shader::emit::ROOT_VIEW_OFFSET => {
                    let root = self.graphics.get(usize::from(u.slot));
                    let offset = match root {
                        Some(&Root::View(address)) => crate::shadow::find(address, 1)
                            .and_then(|s| u32::try_from(s.offset(address)).ok()),
                        _ => None,
                    };
                    match offset {
                        Some(offset) => offset,
                        None => {
                            note_missing_root_view(&p.name, u.slot, root, "offset");
                            if root_view_lenient() {
                                0
                            } else {
                                return (None, rebound);
                            }
                        }
                    }
                }
                None if is_root_view(u) => {
                    let uav = u.dword == victory_shader::emit::ROOT_UAV_VIEW;
                    match self.root_view(list, false, u.slot, uav, &p.name) {
                        Some((slot, _)) => slot,
                        None => return (None, rebound),
                    }
                }
                None => self.user_value(false, u.slot, u.root, u.dword),
            };
        }
        if stage.memory.is_some() {
            for (address, shadow) in &roots {
                if let (Some(shadow), Some((_, map))) = (shadow, &self.memory) {
                    let len = shadow.left(*address).min(1 << 20);
                    shadow.refresh(list, *address, len);
                    shadow.gpu_writes(list, *address, len, false);
                    map.precise(*address, len);
                }
            }
        }
        (Some(values), rebound)
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        if (ei_merge_mode() > 0 || ei_flat_mode() > 0)
            && let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This)
        {
            if !mesh_allowed(p) {
                return;
            }
            if let Some(f) = &p.fallback {
                if x == 0 {
                    DRAWN.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                let batch_max = mesh_batch_max();
                if batch_max > 0
                    && let Some(ran) = self.enqueue_direct_mesh_fallback(list, f, x, batch_max)
                {
                    if ran {
                        DRAWN.fetch_add(1, Ordering::Relaxed);
                    }
                    return;
                }
            }
        }
        self.flush_mesh_batch(list);
        self.end_window(list);
        if let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This)
            && !mesh_allowed(p)
        {
            return;
        }
        if let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This)
            && let Some(f) = &p.fallback
        {
            if self.dispatch_mesh_fallback(list, p, f, x) {
                DRAWN.fetch_add(1, Ordering::Relaxed);
            } else {
                DROPPED.fetch_add(1, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                dropped(list, self.pipeline, "mesh");
            }
            return;
        }
        let ran = self.prepare_for(list, false, true)
            && match list.list.cast::<ID3D12GraphicsCommandList6>() {
                Ok(l6) => {
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("mesh {x}"), false));
                    // SAFETY: an open list with everything set.
                    unsafe { l6.DispatchMesh(x, 1, 1) };
                    DRAWN.fetch_add(1, Ordering::Relaxed);
                    true
                }
                Err(_) => false,
            };
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(list, self.pipeline, "mesh");
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    fn table_entry_resolved(
        &mut self,
        list: &HostList,
        u: &UsedResource,
        host: &crate::descriptor::host::HostHeap,
        index: u32,
        handle: u64,
    ) {
        let kind_bits: u8 = match u.kind {
            ResourceType::Cbv => 0,
            ResourceType::Srv => 1,
            ResourceType::Uav => 2,
            ResourceType::Sampler => 3,
            ResourceType::Other(_) => 4,
        };
        let kind_tag = kind_bits | (u8::from(list.is_memory_writer()) << 4);
        if let Some(key) = host.mirror_fast_key(index, handle) {
            let epoch = list.state_epoch();
            if self.readable_epoch == epoch && self.readable_seen.contains(&(key, kind_tag)) {
                #[cfg(feature = "diagnostics")]
                if crate::live::diag_timers() {
                    FAST_STATS[0].fetch_add(1, Ordering::Relaxed);
                    crate::copystat::indirect_step_add(crate::copystat::IndirectStep::TablesFast, 1, 0);
                }
                #[cfg(not(feature = "diagnostics"))]
                FAST_STATS[0].fetch_add(1, Ordering::Relaxed);
                return;
            }
            #[cfg(feature = "diagnostics")]
            let t0 = crate::live::diag_timers().then(std::time::Instant::now);
            if let Some(view) = crate::descriptor::view_at_key(key) {
                let cacheable = readable(list, u, &view, true);
                if cacheable {
                    let after = list.state_epoch();
                    if self.readable_epoch != after {
                        self.readable_seen.clear();
                        self.readable_epoch = after;
                    }
                    self.readable_seen.insert((key, kind_tag));
                }
            }
            #[cfg(feature = "diagnostics")]
            if let Some(t0) = t0 {
                crate::copystat::indirect_step(crate::copystat::IndirectStep::ReadableSlow, t0);
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        let dt = crate::live::diag_timers();
        #[cfg(feature = "diagnostics")]
        let t0 = dt.then(std::time::Instant::now);
        if let Some((view, prepared, fast_key)) = host.mirror_for_draw(index, handle) {
            if fast_key != 0
                && crate::descriptor::host::list_views_on()
                && self.readable_epoch == list.state_epoch()
                && self.readable_seen.contains(&(fast_key, kind_tag))
            {
                crate::descriptor::host::note_list_views_readable_skip();
            } else {
                #[cfg(feature = "diagnostics")]
                let tr = dt.then(std::time::Instant::now);
                let cacheable = readable_prepared(list, u, &view, &prepared, true);
                #[cfg(feature = "diagnostics")]
                if let Some(tr) = tr {
                    crate::descriptor::host::add_mirror_readable_ns(tr.elapsed().as_nanos() as u64);
                }
                if fast_key != 0 && cacheable {
                    let after = list.state_epoch();
                    if self.readable_epoch != after {
                        self.readable_seen.clear();
                        self.readable_epoch = after;
                    }
                    self.readable_seen.insert((fast_key, kind_tag));
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        if let Some(t0) = t0 {
            crate::copystat::indirect_step(crate::copystat::IndirectStep::MirrorSlow, t0);
        }
    }

    /// The descriptors a shader reads through tables, made from the
    /// title's slots. Constant buffers there are raw views of their data
    /// (translated shaders read them so: the host wants constant buffer
    /// views 256-byte aligned, the console only 16), brought up to date at
    /// submission like other buffer views. Returns the byte offsets of
    /// tables made afresh in dynamic slots, by root parameter.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once.
    fn tables(&mut self, list: &HostList, used: &[UsedResource], compute: bool) -> Vec<(u8, u32)> {
        let tables = |u: &&UsedResource| u.root == RootType::Table;
        let mut fresh: Vec<u8> = Vec::new();
        // Single pass in the common case (on AMD every slot fits in the host
        // heap so `fresh` stays empty and each entry resolves `heap_of` once).
        for u in used.iter().filter(tables) {
            if fresh.contains(&u.slot) {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                continue;
            };
            let handle = table + u64::from(u.table_offset_dwords) * 4;
            let Some(heap) = self.heap_of(handle) else {
                continue;
            };
            let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
                continue;
            };
            if index >= host.count() {
                fresh.push(u.slot);
                continue;
            }
            self.table_entry_resolved(list, u, host, index, handle);
        }
        if fresh.is_empty() {
            return Vec::new();
        }
        fresh.sort_unstable();
        fresh.dedup();
        let mut made = Vec::new();
        for slot in fresh {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let entries: Vec<&UsedResource> = used
                .iter()
                .filter(tables)
                .filter(|u| u.slot == slot)
                .collect();
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            let Some(host) = heap.host() else {
                continue;
            };
            let n = entries
                .iter()
                .map(|u| u.table_offset_dwords / 8 + 1)
                .max()
                .unwrap_or(1);
            // The table and what its entries hold (record words).
            let key = {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                for k in 0..n {
                    let at = table + u64::from(k) * 32;
                    // SAFETY: a descriptor slot in title memory.
                    unsafe { (at as *const [u32; 3]).read_unaligned() }.hash(&mut h);
                }
                (table, h.finish())
            };
            if let Some(&first) = self.fresh_tables.get(&key) {
                for u in entries.iter().filter(|u| u.kind != ResourceType::Cbv) {
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    if let Some(view) = crate::descriptor::view(handle) {
                        readable(list, u, &view, true);
                    }
                }
                made.push((slot, first * 32));
                continue;
            }
            let Some(first) = host.dynamic(n) else {
                // Without its fresh table the shader would read the title's
                // slots, which for constant buffer tables hold no constant
                // view: a texture or null descriptor read as a buffer gives
                // a wild address on AMD and the device is removed (#59).
                // The draw or dispatch is dropped instead.
                self.table_failed = true;
                continue;
            };
            self.fresh_tables.insert(key, first);
            self.dynamic
                .push((std::ptr::from_ref(heap) as usize, first, n));
            // The whole range: a shader may index past the entries its
            // used-resource list names (descriptor arrays).
            for k in 0..n {
                let index = first + k;
                let used = entries.iter().find(|u| u.table_offset_dwords / 8 == k);
                match crate::descriptor::view(table + u64::from(k) * 32) {
                    Some(view) => {
                        host.make_at(index, &view);
                        if let Some(u) = used {
                            readable(list, u, &view, true);
                        }
                    }
                    None => {
                        host.make_null(index);
                        if used.is_some() {
                            once!(slot, "a table entry without a view");
                        }
                    }
                }
            }
            made.push((slot, first * 32));
        }
        made
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_resource(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// In a listed frame: each small buffer (64 bytes at most) the draw's
    /// tables name, as title memory now and as its host copy when the list
    /// is submitted (before the GPU runs it) and after it has run.
    #[cfg(feature = "diagnostics")]
    fn probe_small(&self, list: &HostList, compute: bool) {
        if !crate::capture::listed(crate::queue::presented() + 1) {
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else { return };
        for stage in &p.stages {
            for u in &stage.translated().used {
                let (RootType::Table, Some(Root::Table(table))) =
                    (u.root, self.roots_ref(compute).get(usize::from(u.slot)))
                else {
                    continue;
                };
                let Some(view) = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) else {
                    continue;
                };
                let range = match view {
                    View::Constant(address, size) => Some((address, u64::from(size))),
                    ref v => crate::descriptor::host::buffer_range(v),
                };
                let Some((at, len)) = range.filter(|r| r.1 <= 64) else {
                    continue;
                };
                let Some(shadow) = crate::shadow::find(at, len) else { continue };
                let who = format!("{} {:?} s{}+{} {at:#x}+{len}", stage.shader.hash, u.kind, u.slot, u.table_offset_dwords);
                let (s, w) = (shadow.clone(), who.clone());
                list.defer_host(move || tracing::info!(target: "victory_gpu::trace", "small {w} at submission: {}", s.peek(at, len)));
                list.defer_after(move || tracing::info!(target: "victory_gpu::trace", "small {who} after the list: {}", shadow.peek(at, len)));
            }
        }
    }

    /// In a listed frame, right after a dispatch: each 1D or 3D texture it
    /// writes through a table, read back in the list itself (what the
    /// dispatch left there, before anything later in the frame).
    #[cfg(feature = "diagnostics")]
    fn probe_written(&self, list: &HostList) {
        if !crate::capture::listed(crate::queue::presented() + 1) {
            return;
        }
        let (Some(p), Some(host)) = (crate::pipeline::host_pipeline(self.pipeline as This), crate::host::host()) else {
            return;
        };
        for stage in &p.stages {
            for u in stage.translated().used.iter().filter(|u| u.kind == ResourceType::Uav) {
                let (RootType::Table, Some(Root::Table(table))) = (u.root, self.compute.get(usize::from(u.slot))) else {
                    continue;
                };
                let Some(View::Unordered(r, ..)) = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) else {
                    continue;
                };
                let Some(t) = crate::resource::host_resource(r as This) else { continue };
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE1D && d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                    continue;
                }
                const COPY_SOURCE: u32 = 0x800;
                const UNORDERED: u32 = 0x8;
                // All UAV writes done before the copy.
                let all = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
                    },
                };
                // SAFETY: an open list.
                unsafe { list.list.ResourceBarrier(&[all]) };
                crate::list::ensure_state(list, r as This, COPY_SOURCE);
                let read = crate::capture::read_back(&host.device, &list.list, &t);
                crate::list::ensure_state(list, r as This, UNORDERED);
                let Some((buffer, f)) = read else { continue };
                list.keep(&buffer);
                struct Readback(ID3D12Resource);
                // SAFETY: D3D12 objects are free-threaded.
                unsafe impl Send for Readback {}
                // SAFETY: as above.
                unsafe impl Sync for Readback {}
                let buffer = Readback(buffer);
                let who = format!("{} s{}+{} {r:#x} {}x{}x{} f{}", stage.shader.hash, u.slot, u.table_offset_dwords, d.Width, d.Height, d.DepthOrArraySize, d.Format.0);
                list.defer_after(move || {
                    let mut data = std::ptr::null_mut();
                    // SAFETY: the list has run; the mapping spans the first slice.
                    unsafe {
                        if buffer.0.Map(0, None, Some(&mut data)).is_err() {
                            return;
                        }
                        let n = (f.Footprint.RowPitch * f.Footprint.Height) as usize / 4;
                        let w = std::slice::from_raw_parts(data.cast::<u32>(), n);
                        let set = w.iter().filter(|&&x| x != 0).count();
                        let first: Vec<f32> = w.iter().take(8).map(|&x| f32::from_bits(x)).collect();
                        tracing::info!(target: "victory_gpu::trace", "written {who} right after the dispatch: {set} of {n} dwords set, first {first:?}");
                        buffer.0.Unmap(0, None);
                    }
                });
            }
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        let view = crate::descriptor::view(handle);
                        let mut text = describe(view.as_ref());
                        // The title's view words, and whether the host slot
                        // the shader reads was made from a view.
                        if let Some(View::Shader(_, Some(w)) | View::Unordered(_, _, Some(w))) = &view {
                            text.push_str(&format!(" words {w:?}"));
                        }
                        let slot = (self.heaps[0] != 0)
                            .then(|| crate::descriptor::heap(self.heaps[0] as This))
                            .and_then(|h| {
                                let i = handle.checked_sub(h.start)? / 32;
                                h.host()?.describe_slot(u32::try_from(i).ok()?)
                            });
                        let current: String = view.as_ref().map(|v| format!("{v:?}")).unwrap_or_default().chars().take(120).collect();
                        text.push_str(match slot.as_deref() {
                            Some("null") => " slot null",
                            Some(s) if s.starts_with(&current) => " slot made",
                            Some(_) => " slot stale",
                            None => " slot unknown",
                        });
                        text
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        self.flush_mesh_batch(list);
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        // Rectangles: completed by the pipeline's geometry shader, else
        // expanded into vertex buffers of their own.
        let rects = self.topology == RECTANGLES && !self.completes_rectangles();
        let ran = self.prepare(list, false)
            && (!rects || self.rectangles(list, vertices, first) || {
                not_run("rectangle vertices outside their buffer");
                false
            });
        if ran {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            #[cfg(feature = "diagnostics")]
            self.probe_small(list, false);
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(list, self.pipeline, "draw");
        }
    }

    /// Whether the bound pipeline's geometry shader completes rectangles.
    fn completes_rectangles(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_some_and(|p| p.rectangles)
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host(move || {
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        std::slice::from_raw_parts(from as *const u8, n * 3 * stride),
                        std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        #[cfg(feature = "diagnostics")]
        let (t_all, batch_len) = (crate::live::diag_timers().then(std::time::Instant::now), self.mesh_batch.len());
        #[cfg(feature = "diagnostics")]
        let t_fl = (t_all.is_some() && batch_len > 0).then(std::time::Instant::now);
        self.flush_mesh_batch(list);
        #[cfg(feature = "diagnostics")]
        let flush_ns = t_fl.map_or(0, |t| t.elapsed().as_nanos() as u64);
        #[cfg(feature = "diagnostics")]
        if flush_ns > 0 {
            crate::copystat::di_sub_ns(crate::copystat::DiSub::FlushMesh, flush_ns);
        }
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        let rects = self.topology == RECTANGLES && !self.completes_rectangles();
        if rects {
            once!("indexed rectangles not drawn");
            not_run("indexed rectangles");
        }
        #[cfg(feature = "diagnostics")]
        let t_prep = t_all.is_some().then(std::time::Instant::now);
        let ran = !rects && self.prepare(list, true);
        #[cfg(feature = "diagnostics")]
        if let Some(t_prep) = t_prep {
            crate::copystat::di_sub_ns(
                crate::copystat::DiSub::Prepare,
                t_prep.elapsed().as_nanos() as u64,
            );
        }
        if ran {
            #[cfg(feature = "diagnostics")]
            let t_d3d = t_all.is_some().then(std::time::Instant::now);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawIndexedInstanced(indices, instances, first, base, first_instance)
            };
            #[cfg(feature = "diagnostics")]
            if let Some(t_d3d) = t_d3d {
                crate::copystat::di_sub_ns(
                    crate::copystat::DiSub::D3dDraw,
                    t_d3d.elapsed().as_nanos() as u64,
                );
            }
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(list, self.pipeline, "indexed");
        }
        #[cfg(feature = "diagnostics")]
        if let Some(t_all) = t_all {
            crate::copystat::note_rec_spike(
                "draw_indexed",
                t_all.elapsed().as_micros() as u64,
                flush_ns / 1000,
                batch_len,
            );
        }
    }
}

impl State {
    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        #[cfg(feature = "diagnostics")]
        let diag = crate::live::diag_timers();
        #[cfg(feature = "diagnostics")]
        let t_setup = diag.then(std::time::Instant::now);
        // Skip before the argument clamp can mutate the indirect buffer.
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            crate::pipeline::note_drop(self.pipeline as This);
            list.note_op(|| format!("DROPPED indirect kind {kind} (skipped) {}", crate::pipeline::shaders_of(self.pipeline as This)));
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        #[cfg(feature = "diagnostics")]
        let pipeline = self.pipeline as This;
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| {
            crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
            list.note_op(|| format!("DROPPED indirect kind {kind} max {max} ({what}) {}", crate::pipeline::shaders_of(pipeline)));
        };
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        // A call with no host pipeline cannot run, and that is the common
        // case while the world builds its pipelines: #400 measures 1 400-1 750
        // indirect calls a frame dropped this way. Drop it here, before the
        // argument refresh and the clamp dispatch, which would otherwise copy
        // the arguments and dispatch a compute shader for records nothing
        // reads. Same order as the `is_skipped` check above, for the same
        // reason.
        let Some(host_p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            why("no host pipeline");
            return false;
        };
        if kind == DISPATCH && gi_standin_skip() && is_gi_skip_upstream(host_p) {
            once!("VICTORY_GI_STANDIN_SKIP=1: skipping upstream ScreenProbes ray/filter dispatches");
            return true;
        }
        if kind == MESH && !mesh_allowed(host_p) {
            return true;
        }
        let len = u64::from(stride) * u64::from(max.max(1));
        let Some(args) = crate::shadow::find(arguments, len) else {
            why("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match crate::shadow::find(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        args.refresh(list, arguments, len);
        if let Some((s, at)) = &counter {
            s.refresh(list, *at, 4);
        }
        #[cfg(feature = "diagnostics")]
        if let Some(t_setup) = t_setup {
            crate::copystat::indirect_step(crate::copystat::IndirectStep::Setup, t_setup);
        }
        // Batched indirect mesh fallback (`mesh_batch > 0`): skips separate
        // `indirect::bound` + `done` barriers and combines clamp+convert into
        // the batched 3-phase flush.
        let batch_max = mesh_batch_max();
        if batch_max > 0
            && kind == MESH
            && let Some(f) = &host_p.fallback
        {
            let count_gpu = counter.as_ref().map(|(s, at)| s.gpu(*at));
            let count_buf = counter.as_ref().map(|(s, _)| &s.buffer);
            if let Some(ran) = self.enqueue_mesh_fallback(
                list,
                f,
                &args.buffer,
                (args.gpu(arguments), stride, max),
                count_buf,
                count_gpu,
                batch_max,
            ) {
                if ran {
                    DRAWN.fetch_add(1, Ordering::Relaxed);
                }
                return ran;
            }
        }
        self.flush_mesh_batch(list);
        let do_clamp = crate::indirect::clamp_enabled();
        let offset = args.offset(arguments);
        let count_offset = counter.as_ref().map(|(s, at)| s.offset(*at));
        // A mesh pipeline drawn without mesh shaders: its own pass and two
        // executions instead (does not use `host_signature`).
        if kind == MESH
            && let Some(f) = &host_p.fallback
        {
            self.end_window(list);
            let count_gpu = counter.as_ref().map(|(s, at)| s.gpu(*at));
            let records_gpu = if !do_clamp {
                if crate::indirect::validate_layout((kind, stride, max), offset, count_offset).is_none() {
                    why("direct mesh arguments invalid or misaligned");
                    return false;
                }
                #[cfg(feature = "diagnostics")]
                let t_c = diag.then(std::time::Instant::now);
                crate::indirect::wait_direct(list);
                #[cfg(feature = "diagnostics")]
                if let Some(t_c) = t_c {
                    crate::copystat::indirect_step(crate::copystat::IndirectStep::Clamp, t_c);
                }
                args.gpu(arguments)
            } else {
                #[cfg(feature = "diagnostics")]
                let t_c = diag.then(std::time::Instant::now);
                let Some(clamped) = crate::indirect::bound(list, args.gpu(arguments), (kind, stride, max)) else {
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return false;
                };
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                crate::indirect::done(list, &clamped);
                #[cfg(feature = "diagnostics")]
                if let Some(t_c) = t_c {
                    crate::copystat::indirect_step(crate::copystat::IndirectStep::Clamp, t_c);
                }
                // SAFETY: a live buffer.
                unsafe { clamped.GetGPUVirtualAddress() }
            };
            let ran = self.indirect_mesh_fallback(list, host_p, f, (records_gpu, stride, max), count_gpu);
            if ran {
                DRAWN.fetch_add(1, Ordering::Relaxed);
            } else {
                why("mesh fallback could not run");
            }
            return ran;
        }
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return false;
        };
        let (exec_buf, exec_off, need_done) = if !do_clamp {
            self.end_window(list);
            if crate::indirect::validate_layout((kind, stride, max), offset, count_offset).is_none() {
                why("direct arguments invalid or misaligned");
                return false;
            }
            #[cfg(feature = "diagnostics")]
            let t_c = diag.then(std::time::Instant::now);
            crate::indirect::wait_direct(list);
            #[cfg(feature = "diagnostics")]
            if let Some(t_c) = t_c {
                crate::copystat::indirect_step(crate::copystat::IndirectStep::Clamp, t_c);
            }
            (args.buffer.clone(), offset, false)
        } else {
            let list_ptr = std::ptr::from_ref(list) as usize;
            let copy_ptr = std::sync::Arc::as_ptr(&args) as usize;
            let has_uav = host_p.stages.iter().any(|s| {
                s.translated()
                    .used
                    .iter()
                    .any(|u| u.kind == ResourceType::Uav)
            });
            let windowed = indirect_window_on()
                && kind != DISPATCH
                && max == 1
                && count.is_none()
                && !has_uav;
            if !windowed {
                self.end_window(list);
                let keep = indirect_keep_readable_on();
                #[cfg(feature = "diagnostics")]
                let t_c = diag.then(std::time::Instant::now);
                let Some(clamped) = crate::indirect::bound_ex(list, args.gpu(arguments), (kind, stride, max), keep) else {
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return false;
                };
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                #[cfg(feature = "diagnostics")]
                if let Some(t_c) = t_c {
                    crate::copystat::indirect_step(crate::copystat::IndirectStep::Clamp, t_c);
                }
                if keep {
                    INDIRECT_BARRIERS_SAVED.fetch_add(1, Ordering::Relaxed);
                }
                (clamped, 0u64, !keep)
            } else {
                let hit = self
                    .window
                    .as_ref()
                    .filter(|w| {
                        w.list_ptr == list_ptr
                            && w.copy == copy_ptr
                            && w.kind == kind
                            && w.stride == stride
                            && offset >= w.base
                            && (offset - w.base).is_multiple_of(u64::from(w.step))
                            && (offset - w.base) / u64::from(w.step) < u64::from(w.records)
                    })
                    .map(|w| (w.buffer.clone(), offset - w.base));
                if let Some((buf, off)) = hit {
                    FAST_STATS[1].fetch_add(1, Ordering::Relaxed);
                    (buf, off, false)
                } else {
                    let (step, records) = match &self.window {
                        Some(w)
                            if w.list_ptr == list_ptr
                                && w.copy == copy_ptr
                                && w.kind == kind
                                && w.stride == stride =>
                        {
                            let last = w.base + u64::from(w.records - 1) * u64::from(w.step);
                            let step = offset.saturating_sub(last);
                            let walks = step >= u64::from(stride)
                                && step <= 256
                                && step.is_multiple_of(4)
                                && (w.records == 1 || step == u64::from(w.step));
                            if walks {
                                let fit = (args.left(arguments) / step).min(u64::from(WINDOW_MOST)) as u32;
                                (
                                    step as u32,
                                    (if w.records == 1 { 16 } else { w.records * 2 })
                                        .min(fit)
                                        .max(1),
                                )
                            } else {
                                (stride, 1)
                            }
                        }
                        _ => (stride, 1),
                    };
                    self.end_window(list);
                    if records > 1 {
                        args.refresh(list, arguments, u64::from(step) * u64::from(records));
                    }
                    #[cfg(feature = "diagnostics")]
                    let t_c = diag.then(std::time::Instant::now);
                    let Some(clamped) = crate::indirect::bound(list, args.gpu(arguments), (kind, step, records)) else {
                        why("not bounded (no clamp, or arguments not 4-byte aligned)");
                        return false;
                    };
                    self.host_pipeline = 0;
                    self.host_roots[1] = 0;
                    #[cfg(feature = "diagnostics")]
                    if let Some(t_c) = t_c {
                        crate::copystat::indirect_step(crate::copystat::IndirectStep::Clamp, t_c);
                    }
                    FAST_STATS[2].fetch_add(1, Ordering::Relaxed);
                    self.window = Some(IndirectWindow {
                        list_ptr,
                        copy: copy_ptr,
                        kind,
                        stride,
                        step,
                        base: offset,
                        records,
                        buffer: clamped.clone(),
                    });
                    (clamped, 0u64, false)
                }
            }
        };
        #[cfg(feature = "diagnostics")]
        let t_ob = diag.then(std::time::Instant::now);
        let ran = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || self.completes_rectangles() || {
                    not_run("rectangles");
                    false
                }) && self.prepare(list, kind == INDEXED)
            }
            MESH => self.prepare_for(list, false, true),
            DISPATCH => {
                if host_p.compute {
                    self.bind(list, host_p, true)
                } else {
                    false
                }
            }
            _ => false,
        };
        #[cfg(feature = "diagnostics")]
        if let Some(t_ob) = t_ob {
            crate::copystat::indirect_step(crate::copystat::IndirectStep::OtherBind, t_ob);
        }
        if !ran {
            if need_done {
                crate::indirect::done(list, &exec_buf);
            }
            #[cfg(feature = "diagnostics")]
            why(&format!(
                "prepare failed (compute {}, mesh {}): {}",
                host_p.compute,
                host_p.mesh,
                NOT_RUN.with(|w| w.replace(""))
            ));
            return false;
        }
        #[cfg(feature = "diagnostics")]
        let t_oe = diag.then(std::time::Instant::now);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), kind == DISPATCH)
        });
        // SAFETY: an open list with everything set; the buffers are host
        // copies the list keeps alive (refresh), the signature is cached.
        if kind == DISPATCH {
            list.note_uav_write();
        }
        unsafe {
            list.list.ExecuteIndirect(
                signature,
                max,
                &exec_buf,
                exec_off,
                counter.as_ref().map(|(s, _)| &s.buffer),
                counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
            )
        };
        // A listed frame, or any frame for a traced shader: what the records
        // held (after the clamp).
        #[cfg(feature = "diagnostics")]
        {
            let always = !crate::host::traced_shaders().is_empty()
                && crate::host::is_traced(&crate::pipeline::shaders_of(pipeline));
            if always || crate::capture::dump_on() {
                let count = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                let name = crate::pipeline::shaders_of(pipeline);
                crate::capture::read_indirect(list, (&exec_buf, exec_off), count, (kind, stride, max), name, always);
            }
        }
        if need_done {
            crate::indirect::done(list, &exec_buf);
        }
        #[cfg(feature = "diagnostics")]
        if let Some(t_oe) = t_oe {
            crate::copystat::indirect_step(crate::copystat::IndirectStep::OtherExec, t_oe);
        }
        if kind == DISPATCH && let Some(rgba) = gi_standin() && is_gi_final_gather(host_p) {
            self.gi_standin_clear(list, host_p, rgba);
        }
        if kind == DISPATCH {
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
        } else {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}

static INDIRECT_BARRIERS_SAVED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn take_indirect_barriers_saved() -> u64 {
    INDIRECT_BARRIERS_SAVED.swap(0, Ordering::Relaxed)
}

fn indirect_keep_readable_on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::indirect_keep_readable()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var_os("VICTORY_INDIRECT_KEEP_READABLE").is_some_and(|v| v == "1")
        })
    }
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once and kept for good (Marvisak PR #3307: TLS 1-entry cache avoids
/// lock and COM refcount contention across recording threads).
fn host_signature(kind: u32, stride: u32) -> Option<&'static ID3D12CommandSignature> {
    type Made = ((u32, u32), &'static ID3D12CommandSignature);
    thread_local! {
        static LAST: std::cell::Cell<Option<Made>> = const { std::cell::Cell::new(None) };
    }
    if let Some((_, s)) = LAST.get().filter(|(k, _)| *k == (kind, stride)) {
        return Some(s);
    }
    static MADE: std::sync::Mutex<Vec<Made>> = std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&m) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        LAST.set(Some(m));
        return Some(m.1);
    }
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature refused");
        return None;
    }
    let m = ((kind, stride), &*Box::leak(Box::new(signature?)));
    made.push(m);
    LAST.set(Some(m));
    Some(m.1)
}

/// Fast path of [`readable`] reusing the [`Prepared`] buffer/texture handle
/// already resolved by `HostHeap::mirror_for_draw` (avoids redundant
/// `placed_texture` / `view_copy` / `shadow::for_view` / `host_copy` lookups).
fn readable_prepared(
    list: &HostList,
    u: &UsedResource,
    view: &View,
    prepared: &crate::descriptor::host::Prepared,
    marked: bool,
) -> bool {
    const SHADER_RESOURCE: u32 = 0x40 | 0x80;
    const UNORDERED_ACCESS: u32 = 0x8;
    match prepared {
        crate::descriptor::host::Prepared::Buffer(shadow, _, address, len) => {
            let mut cacheable = true;
            if *len > 0 {
                shadow.refresh(list, *address, *len);
                if u.kind == ResourceType::Uav {
                    shadow.gpu_writes(list, *address, *len, marked);
                    if !declare_once_on() {
                        cacheable = false;
                    }
                }
            }
            cacheable
        }
        crate::descriptor::host::Prepared::Texture(resource, copy) => {
            let mut cacheable = true;
            if matches!(view, View::Placed(false, ..))
                && let Some(a) = crate::resource::alias_source(*resource as This)
            {
                crate::texture::alias_copy(list, a, *resource as This);
                cacheable = false;
            }
            match u.kind {
                ResourceType::Srv => {
                    if copy.title_written() {
                        crate::texture::upload_copy(list, *resource as This, copy);
                    }
                    if !list.ensure_state_copy(copy, SHADER_RESOURCE) {
                        cacheable = false;
                    }
                    #[cfg(feature = "diagnostics")]
                    if tracing::enabled!(tracing::Level::DEBUG) && copy.title_written() {
                        // SAFETY: a live resource.
                        let d = unsafe { copy.texture.GetDesc() };
                        tracing::debug!(
                            resource = format_args!("{resource:#x}"),
                            ?d,
                            "a shader reads a texture the title fills"
                        );
                    }
                }
                ResourceType::Uav => {
                    #[cfg(feature = "diagnostics")]
                    crate::capture::note_target(list, *resource as This);
                    if !list.ensure_state_copy(copy, UNORDERED_ACCESS) {
                        cacheable = false;
                    }
                }
                _ => {}
            }
            cacheable
        }
        crate::descriptor::host::Prepared::None => readable(list, u, view, marked),
    }
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need. `marked`: a shader's
/// writes through the view mark their pages (every translated shader's do);
/// the host's own (clears) do not. Returns `true` if safe to cache in
/// `State::readable_seen` until `list.state_epoch()` advances.
fn readable(list: &HostList, u: &UsedResource, view: &View, marked: bool) -> bool {
    const SHADER_RESOURCE: u32 = 0x40 | 0x80;
    const UNORDERED_ACCESS: u32 = 0x8;
    let mut cacheable = true;
    let placed = crate::descriptor::host::placed_texture(view);
    // A placed view of memory the GPU writes through another title texture
    // reads that one's host copy.
    if let Some(View::Shader(b, _)) = &placed
        && let Some(a) = crate::resource::alias_source(*b as This)
    {
        crate::texture::alias_copy(list, a, *b as This);
        cacheable = false;
    }
    let view = placed.as_ref().unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    // Constant buffers (raw views) to their copy's end at most; others in
    // the copy their host view reads.
    let range = match *view {
        View::Constant(address, size) => crate::shadow::find(address, 1).and_then(|s| {
            let len = u64::from(size).min(s.left(address));
            crate::shadow::find(address, len).map(|s| (s, address, len))
        }),
        _ => crate::descriptor::host::view_copy(view),
    };
    if let Some((shadow, address, len)) = range
        && len > 0
    {
        shadow.refresh(list, address, len);
        if u.kind == ResourceType::Uav {
            shadow.gpu_writes(list, address, len, marked);
            if !declare_once_on() {
                cacheable = false;
            }
        }
    }
    match (view, u.kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            if let Some(copy) = crate::resource::host_copy(*resource as This) {
                if copy.title_written() {
                    crate::texture::upload_copy(list, *resource as This, &copy);
                }
                if !list.ensure_state_copy(&copy, SHADER_RESOURCE) {
                    cacheable = false;
                }
                #[cfg(feature = "diagnostics")]
                if tracing::enabled!(tracing::Level::DEBUG) && copy.title_written() {
                    // SAFETY: a live resource.
                    let d = unsafe { copy.texture.GetDesc() };
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(list, *resource as This);
            if let Some(copy) = crate::resource::host_copy(*resource as This)
                && !list.ensure_state_copy(&copy, UNORDERED_ACCESS)
            {
                cacheable = false;
            }
        }
        _ => {}
    }
    cacheable
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_resource(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            // Its console memory: another view of it (a placed one) is
            // another host texture.
            let at = crate::resource::texture_memory(r).map_or(0, |(p, _)| p as u64);
            format!("{}x{} f{} flags {:#x} mem {at:#x}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    // Small buffers (exposure, counters): their title memory now, as floats.
    let small = |range: Option<(u64, u64)>| match range {
        Some((at, len)) if len <= 64 && crate::texture::committed(at as *const u8, len as usize) => {
            // SAFETY: `len` committed bytes of title memory.
            let b = unsafe { std::slice::from_raw_parts(at as *const u8, len as usize) };
            let f: Vec<f32> = b.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
            format!(" = {f:?}")
        }
        _ => String::new(),
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This).unwrap_or_else(|| {
            let range = crate::descriptor::host::buffer_range(v);
            format!("buffer {range:?}{}", small(range))
        }),
        // A buffer has no host texture: its title range, as for a shader view.
        Some(v @ View::Unordered(r, ..)) => texture(*r as This).map_or_else(
            || {
                let range = crate::descriptor::host::buffer_range(v);
                format!("uav buffer {range:?}{}", small(range))
            },
            |t| format!("uav {t}"),
        ),
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are, read
        // through the kernel (asking `VirtualQuery` first cost milliseconds
        // per draw in the title's pools, with every draw noted).
        Some(View::Constant(address, size)) if *size >= 16 => {
            let mut bytes = [0u8; 16];
            if crate::host::read_into(*address as *const u8, &mut bytes) {
                let v: [f32; 4] = std::array::from_fn(|i| f32::from_le_bytes([0, 1, 2, 3].map(|k| bytes[4 * i + k])));
                format!("Constant({address:#x}, {size}) {v:?}")
            } else {
                format!("Constant({address:#x}, {size})")
            }
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// A user-data entry that takes the heap index of a root view's view.
fn is_root_view(u: &victory_shader::emit::UserData) -> bool {
    u.root == RootType::Descriptor && u.dword >= victory_shader::emit::ROOT_SRV_VIEW
}

/// Whether a shader reads root views through views the host makes.
fn has_root_views(t: &victory_shader::emit::HostShader) -> bool {
    t.user_data.iter().any(is_root_view)
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{HRESULT, S_OK};
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::core::s;

    /// Reads 16 dwords 64 bytes apart from `offset` past the root view
    /// (heap index in the table) as the translated shaders do: the root
    /// address's offset in the view plus their own.
    const SOURCE: &str = r#"
#define RS "DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0)), RootConstants(num32BitConstants=2, b0)"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
cbuffer c : register(b0) { uint root; uint offset; }
[RootSignature(RS)]
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    dst.Store(id.x * 4, src.Load(root + offset + id.x * 64));
}
"#;

    fn compile() -> (ID3D12RootSignature, ID3D12PipelineState) {
        compile_cs(SOURCE)
    }

    /// A compute shader with its root signature inside (`RS`).
    fn compile_cs(source: &str) -> (ID3D12RootSignature, ID3D12PipelineState) {
        let host = crate::host::host().unwrap();
        let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
        // SAFETY: the source and names outlive the call.
        unsafe {
            D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                s!("root"),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            )
            .unwrap();
        }
        let code = code.unwrap();
        // SAFETY: the blob's own bytes.
        let bytes = unsafe {
            std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize())
        };
        // SAFETY: a compiled shader with its root signature inside.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, bytes).unwrap();
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            };
            let pso = host.device.CreateComputePipelineState(&desc).unwrap();
            (root, pso)
        }
    }

    /// Which pixels of a 64x64 host D32S8 `texture` (title texture `depth`)
    /// pass an EQUAL depth test against a square (two triangles, as the
    /// title's rectangles become) drawn over pixel `k - 1` (row by row) with
    /// z = k times the title's 1/65535 (`0x37800080`), the depth
    /// `VS_TiledLighting` gives draw k: entry `k - 1`.
    fn equal_test_passes(depth: This, texture: &ID3D12Resource) -> Vec<bool> {
        use windows::Win32::Graphics::Dxgi::Common::*;
        const SOURCE: &str = r#"
#define RS "RootFlags(0)"
static const float2 CORNERS[6] = { float2(0, 0), float2(1, 0), float2(0, 1), float2(1, 0), float2(1, 1), float2(0, 1) };
[RootSignature(RS)]
float4 vs(uint v : SV_VertexID) : SV_Position {
    uint i = v / 6;
    float2 p = float2(i % 64, i / 64) + CORNERS[v % 6];
    return float4(p.x / 32.0 - 1.0, 1.0 - p.y / 32.0, (float)(i + 1) * asfloat(0x37800080), 1.0);
}
uint ps() : SV_Target { return 1; }
"#;
        let host = crate::host::host().unwrap();
        let blob = |entry: windows::core::PCSTR, target: windows::core::PCSTR| {
            let mut code: Option<ID3DBlob> = None;
            // SAFETY: the source and names outlive the call.
            unsafe { D3DCompile(SOURCE.as_ptr().cast(), SOURCE.len(), s!("equal"), None, None, entry, target, 0, 0, &mut code, None) }.unwrap();
            code.unwrap()
        };
        let (vs, ps) = (blob(s!("vs"), s!("vs_5_1")), blob(s!("ps"), s!("ps_5_1")));
        // SAFETY: the blobs' own bytes.
        let bytes = |b: &ID3DBlob| unsafe { D3D12_SHADER_BYTECODE { pShaderBytecode: b.GetBufferPointer(), BytecodeLength: b.GetBufferSize() } };
        // SAFETY: a compiled shader with its root signature inside.
        let root: ID3D12RootSignature = unsafe {
            host.device.CreateRootSignature(0, std::slice::from_raw_parts(vs.GetBufferPointer().cast::<u8>(), vs.GetBufferSize()))
        }
        .unwrap();
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: borrowed for the call.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: bytes(&vs),
            PS: bytes(&ps),
            SampleMask: u32::MAX,
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            DSVFormat: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        desc.RTVFormats[0] = DXGI_FORMAT_R32_UINT;
        desc.BlendState.RenderTarget[0].RenderTargetWriteMask = 0xf;
        desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        desc.RasterizerState.DepthClipEnable = true.into();
        desc.DepthStencilState.DepthEnable = true.into();
        desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        desc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_EQUAL;
        // SAFETY: a complete description.
        let pso: ID3D12PipelineState = unsafe { host.device.CreateGraphicsPipelineState(&desc) }.unwrap();
        let target_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R32_UINT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut target: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &target_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None, &mut target)
        }
        .unwrap();
        let target = target.unwrap();
        let mut f = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0;
        // SAFETY: outputs for one subresource.
        unsafe { host.device.GetCopyableFootprints(&target_desc, 0, 1, 0, Some(&mut f), None, None, Some(&mut total)) };
        let (raw, data) = host.shared_buffer(total).unwrap();
        let list = host.new_list().unwrap();
        crate::list::ensure_state(&list, depth, 0x10);
        let dsv = D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        let (rtv, dsv) = (host.rtv(&target, None), host.dsv(texture, Some(&dsv)));
        // SAFETY: an open list; the target in the render target state, the
        // depth texture in the depth write state; copies into our buffer.
        unsafe {
            let l = &list.list;
            l.ClearRenderTargetView(rtv, &[0.0; 4], None);
            l.OMSetRenderTargets(1, Some(&rtv), false, Some(&dsv));
            l.RSSetViewports(&[D3D12_VIEWPORT { Width: 64.0, Height: 64.0, MaxDepth: 1.0, ..Default::default() }]);
            l.RSSetScissorRects(&[windows::Win32::Foundation::RECT { right: 64, bottom: 64, ..Default::default() }]);
            l.SetGraphicsRootSignature(&root);
            l.SetPipelineState(&pso);
            l.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            l.DrawInstanced(64 * 64 * 6, 1, 0, 0);
            l.ResourceBarrier(&[crate::host::transition(&target, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&raw),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: f },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&target),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        list.close();
        host.execute(&[&list]);
        (0..64 * 64)
            .map(|i| {
                // SAFETY: inside the mapped buffer, by the footprint.
                unsafe { (data.add(f.Offset as usize + (i / 64) * f.Footprint.RowPitch as usize + (i % 64) * 4) as *const u32).read() == 1 }
            })
            .collect()
    }

    /// A title buffer of `bytes` in memory of its own.
    fn buffer(bytes: u64) -> This {
        let desc: [u32; 14] = [1, 0, 0, 0, bytes as u32, (bytes >> 32) as u32, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
        let properties = [1u32, 0, 0, 0, 0];
        let mut out = std::ptr::null();
        let iid = crate::object::guid(0x696442be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad]);
        let made: HRESULT = crate::resource::create_committed(
            std::ptr::null(),
            properties.as_ptr().cast(),
            0,
            desc.as_ptr().cast(),
            0,
            std::ptr::null(),
            &iid,
            &mut out,
        );
        assert_eq!(made, S_OK);
        out
    }

    /// Root views (`victory_shader::emit`, "Root SRVs and root UAVs") through
    /// our device: a raw view of the host copy holding the root address,
    /// brought up to date from there to the copy's end, so data 1.5 MiB past
    /// the root address (past the 1 MiB the old root views brought up to
    /// date) reads right; reads past the copy's end read 0 (a host root
    /// descriptor read whatever lay there). Two root addresses in one copy
    /// share its view.
    #[test]
    fn root_views_reach_their_copy_and_read_zeros_past_it() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        const MIB: u64 = 1 << 20;
        let (src, dst) = (buffer(4 * MIB), buffer(256));
        let (src_bytes, _) = crate::resource::buffer_bytes(src).unwrap();
        let (dst_bytes, _) = crate::resource::buffer_bytes(dst).unwrap();
        let null = std::ptr::null();
        let heap_desc: [u32; 8] = [0, 8, 1, 0, 0, 0, 0, 0];
        let mut heap = null;
        let iid = crate::object::guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
        assert_eq!(crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut heap), S_OK);
        let title_heap = crate::descriptor::heap(heap);
        let uav: [u32; 10] = [39, 1, 0, 0, 64, 0, 0, 0, 1, 0];
        crate::descriptor::create_uav(null, dst, null, &uav, title_heap.start + 32);
        let heap_host = title_heap.host().expect("a host view heap");
        let (root, pso) = compile();
        let list = host.new_list().unwrap();
        let out = crate::shadow::find(dst_bytes as u64, 256).expect("the output's host copy");
        let src = src_bytes as u64;
        let cases = [
            // Data 1.5 MiB past the root address.
            (src + 0x100, 0x18_0000u32, (0..16).map(|k| 0x5000 + k).collect::<Vec<u32>>()),
            // The copy's last 256 bytes: four lanes inside, the rest past it.
            (src + 4 * MIB - 256, 0, (0..16).map(|k| if k < 4 { 0x7000 + k } else { 0 }).collect()),
        ];
        for (round, (address, offset, want)) in cases.into_iter().enumerate() {
            if round > 0 {
                list.reset();
            }
            // The title writes after recording, before submitting.
            let mut state = State::default();
            state.set_heaps(&[heap]);
            state.set_view(true, 0, address);
            let (index, at) = state.root_view(&list, true, 0, false, "test").expect("a root view");
            assert_eq!(u64::from(at), address - src, "the root address's offset in the copy");
            state.set_view(true, 1, address - 0x40);
            let other = state.root_view(&list, true, 1, false, "test").expect("a root view");
            assert_eq!(other, (index, at - 0x40), "one view per copy");
            let constants = [at, offset];
            // SAFETY: an open list, live objects of ours.
            unsafe {
                list.list.SetDescriptorHeaps(&[Some(heap_host.heap.clone())]);
                list.list.SetComputeRootSignature(&root);
                list.list.SetComputeRootDescriptorTable(0, heap_host.gpu(index));
                list.list.SetComputeRootDescriptorTable(1, heap_host.gpu(1));
                list.list.SetComputeRoot32BitConstants(2, 2, constants.as_ptr().cast(), 0);
                list.list.SetPipelineState(&pso);
                list.list.Dispatch(1, 1, 1);
            }
            list.close();
            for k in 0..16u64 {
                let at = address + u64::from(offset) + 64 * k;
                if at + 4 <= src + 4 * MIB {
                    let value = if round == 0 { 0x5000 + k as u32 } else { 0x7000 + k as u32 };
                    // SAFETY: inside the title buffer.
                    unsafe { (at as *mut u32).write(value) };
                }
            }
            host.execute(&[&list]);
            assert_eq!(out.read_host(dst_bytes as u64, 16), want, "round {round}");
        }
    }

    /// Title memory of `bytes` (64 KiB aligned) for textures at an address.
    fn title_memory(bytes: usize) -> u64 {
        let layout = std::alloc::Layout::from_size_align(bytes, 1 << 16).unwrap();
        // SAFETY: a non-zero size; leaked, as title memory outlives a test.
        unsafe { std::alloc::alloc_zeroed(layout) as u64 }
    }

    /// A 2D resource description as words: size, format, layout, flags.
    fn texture_words(width: u32, height: u32, format: u32, layout: u32, flags: u32) -> [u32; 14] {
        [3, 0, 0, 0, width, 0, height, 1 | 1 << 16, format, 1, 0, layout, flags, 0]
    }

    /// A title texture (resource object) at `address`.
    fn texture_at_address(address: u64, words: &[u32; 14]) -> This {
        let iid = crate::object::guid(0x696442be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad]);
        let mut out = std::ptr::null();
        let made = crate::resource::create_at_address(std::ptr::null(), address, words.as_ptr().cast(), 0, std::ptr::null(), &iid, &mut out);
        assert_eq!(made, S_OK);
        out
    }

    /// A placed shader view (device 0x230) of a 2D texture at `address`.
    fn placed_view(address: u64, words: [u32; 14]) -> View {
        let mut desc = [0u32; 16];
        desc[..6].copy_from_slice(&[words[8], 4, 0x1688, 0, 0, 1]);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        View::Placed(false, words, desc)
    }

    fn used(kind: ResourceType) -> UsedResource {
        UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        }
    }

    /// Slots of a shader-visible view heap of ours.
    struct Slots(ID3D12DescriptorHeap, u32);

    impl Slots {
        fn new(n: u32) -> Self {
            let host = crate::host::host().unwrap();
            let desc = D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: n,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            };
            // SAFETY: plain creation.
            let heap = unsafe { host.device.CreateDescriptorHeap(&desc) }.unwrap();
            // SAFETY: a plain query.
            let step = unsafe { host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
            Slots(heap, step)
        }

        fn make(&self, i: u32, view: &View) {
            // SAFETY: a live heap.
            let mut at = unsafe { self.0.GetCPUDescriptorHandleForHeapStart() };
            at.ptr += (i * self.1) as usize;
            assert!(crate::descriptor::host::make_view(view, at).is_some(), "slot {i} made");
        }

        fn gpu(&self, i: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
            // SAFETY: a live shader-visible heap.
            let mut at = unsafe { self.0.GetGPUDescriptorHandleForHeapStart() };
            at.ptr += u64::from(i * self.1);
            at
        }
    }

    /// Records a dispatch of `pso` over `groups` with the table at slot
    /// `table` as parameter 0 and, if given, root UAV `out` as parameter 1.
    fn run(
        list: &HostList,
        slots: &Slots,
        (root, pso): &(ID3D12RootSignature, ID3D12PipelineState),
        table: u32,
        out: Option<&ID3D12Resource>,
        groups: (u32, u32),
    ) {
        // SAFETY: an open list and live objects.
        unsafe {
            list.list.SetDescriptorHeaps(&[Some(slots.0.clone())]);
            list.list.SetComputeRootSignature(root);
            list.list.SetPipelineState(pso);
            list.list.SetComputeRootDescriptorTable(0, slots.gpu(table));
            if let Some(out) = out {
                list.list.SetComputeRootUnorderedAccessView(1, out.GetGPUVirtualAddress());
            }
            list.list.Dispatch(groups.0, groups.1, 1);
        }
    }

    const READ: &str = r#"
#define RS "DescriptorTable(SRV(t0)), UAV(u1)"
Texture2D<float4> t : register(t0);
RWByteAddressBuffer o : register(u1);
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    o.Store4((id.y * 64 + id.x) * 16, asuint(t.Load(int3(id.xy, 0))));
}
"#;

    /// One texture memory written through an unordered view of a resource
    /// object in one format and read through a placed view in another: a
    /// castable pair shares one host texture (no copy), a pair of other
    /// shapes over the same bytes (block-compressed against plain) is two,
    /// bridged by a copy at the read.
    #[test]
    fn a_texture_written_in_one_format_reads_in_another_through_a_placed_view() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let slots = Slots::new(4);
        let read = compile_cs(READ);
        let (out, data) = host.shared_buffer(64 * 64 * 16).unwrap();
        // Format written and size, what the shader writes, format read and
        // size, the texel expected, whether one host texture.
        type Case = (u32, u32, &'static str, u32, u32, [f32; 4], bool);
        let cases: [Case; 2] = [
            // R32_UINT holding R9G9B9E5 (1, 0.5, 0.25): the sky's tables.
            (
                42,
                64,
                "RWTexture2D<uint> o : register(u0); void put(uint2 p) { o[p] = 256u | 128u << 9 | 64u << 18 | 16u << 27; }",
                67,
                64,
                [1.0, 0.5, 0.25, 1.0],
                true,
            ),
            // R32G32_UINT blocks read as BC1: solid red blocks.
            (
                17,
                16,
                "RWTexture2D<uint2> o : register(u0); void put(uint2 p) { o[p] = uint2(0xF800, 0); }",
                71,
                64,
                [1.0, 0.0, 0.0, 1.0],
                false,
            ),
        ];
        for (round, (written, size, put, format, read_size, want, shared)) in cases.into_iter().enumerate() {
            let address = title_memory(1 << 20);
            let object = texture_at_address(address, &texture_words(size, size, written, 0x105, 4));
            let view = placed_view(address, texture_words(read_size, read_size, format, 0x105, 0));
            let Some(View::Shader(placed, _)) = crate::descriptor::host::placed_texture(&view) else {
                panic!("round {round}: a placed texture");
            };
            let a = crate::resource::host_copy(object).unwrap();
            let b = crate::resource::host_copy(placed as This).unwrap();
            assert_eq!(std::sync::Arc::ptr_eq(&a, &b), shared, "round {round}: one host texture");
            let unordered = View::Unordered(object as usize, 0, Some([written, 4, 0, 0, 0, 0, 0, 0, 0, 0]));
            slots.make(0, &unordered);
            slots.make(1, &view);
            let write = compile_cs(&format!(
                "#define RS \"DescriptorTable(UAV(u0))\"\n{put}\n[RootSignature(RS)]\n[numthreads(8, 8, 1)]\nvoid main(uint3 id : SV_DispatchThreadID) {{ put(id.xy); }}"
            ));
            let list = host.new_list().unwrap();
            let copies = crate::texture::ALIAS_COPIES.load(Ordering::Relaxed);
            readable(&list, &used(ResourceType::Uav), &unordered, false);
            run(&list, &slots, &write, 0, None, (size / 8, size / 8));
            readable(&list, &used(ResourceType::Srv), &view, false);
            run(&list, &slots, &read, 1, Some(&out), (read_size / 8, read_size / 8));
            list.close();
            host.execute(&[&list]);
            let copied = crate::texture::ALIAS_COPIES.load(Ordering::Relaxed) > copies;
            assert_eq!(copied, !shared, "round {round}: a copy only where not shared");
            let n = read_size as usize;
            for i in [0usize, 7, n * 9 + 33, n * n - 1] {
                let (x, y) = (i % n, i / n);
                // SAFETY: inside the mapped output.
                let got = unsafe { (data.add((y * 64 + x) * 16) as *const [f32; 4]).read() };
                assert_eq!(got, want, "round {round} texel {x},{y}");
            }
        }
    }

    /// A texture the title wrote, read through tables by two lists of one
    /// submission, is uploaded once; the next submission uploads it again
    /// only after the title writes it (run perf7 uploaded the same textures
    /// up to 24 times a frame).
    #[test]
    fn a_texture_is_uploaded_once_per_submission_and_only_when_written() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let slots = Slots::new(2);
        let read = compile_cs(READ);
        let (out, data) = host.shared_buffer(64 * 64 * 16).unwrap();
        // Runtime memory the change journal follows; RGBA8 64x64, linear.
        let address = crate::watch::tests::pool(1) as u64;
        let object = texture_at_address(address, &texture_words(64, 64, 28, 0x100, 0));
        let mut desc = [0u32; 10];
        desc[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
        let view = View::Shader(object as usize, Some(desc));
        slots.make(0, &view);
        let submit = |byte: Option<u8>| {
            if let Some(byte) = byte {
                // SAFETY: the texture's memory, 256-byte rows of 64 texels.
                unsafe { std::ptr::write_bytes(address as *mut u8, byte, 64 * 64 * 4) };
            }
            let lists = [host.new_list().unwrap(), host.new_list().unwrap()];
            for list in &lists {
                readable(list, &used(ResourceType::Srv), &view, false);
                run(list, &slots, &read, 0, Some(&out), (8, 8));
                list.close();
            }
            let before = crate::texture::uploads(object);
            host.execute(&[&lists[0], &lists[1]]);
            // SAFETY: inside the mapped output.
            let texel = unsafe { (data as *const [f32; 4]).read() };
            (crate::texture::uploads(object) - before, texel[0])
        };
        let (n, x) = submit(Some(0x40));
        assert_eq!(n, 1, "one upload for two lists");
        assert!((x - 64.0 / 255.0).abs() < 1e-6);
        assert_eq!(submit(None).0, 0, "not written: not uploaded");
        let (n, x) = submit(Some(0x80));
        assert_eq!(n, 1, "written: uploaded again");
        assert!((x - 128.0 / 255.0).abs() < 1e-6);
        assert_eq!(submit(Some(0x80)).0, 0, "the same bytes in a shared page: not uploaded");
    }

    /// A list recorded before another whose host copy writes a texture it
    /// reads, but run after it, reads the host's texels: whether its upload
    /// from title memory is still due is decided when its submission is
    /// made, after the writing list's (`texture::host_writes`), not when it
    /// was recorded.
    #[test]
    fn a_list_run_after_a_host_write_keeps_the_host_texels() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let slots = Slots::new(2);
        let read = compile_cs(READ);
        let (out, data) = host.shared_buffer(64 * 64 * 16).unwrap();
        // Runtime memory the change journal follows; RGBA8 64x64, linear.
        let address = crate::watch::tests::pool(1) as u64;
        let object = texture_at_address(address, &texture_words(64, 64, 28, 0x100, 0));
        let mut desc = [0u32; 10];
        desc[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
        let view = View::Shader(object as usize, Some(desc));
        slots.make(0, &view);
        let reading = || {
            let list = host.new_list().unwrap();
            readable(&list, &used(ResourceType::Srv), &view, false);
            run(&list, &slots, &read, 0, Some(&out), (8, 8));
            list.close();
            list
        };
        // SAFETY: inside the mapped output.
        let texel = || unsafe { (data as *const [f32; 4]).read() }[0];
        // SAFETY: the texture's memory, 256-byte rows of 64 texels.
        let write = |byte: u8| unsafe { std::ptr::write_bytes(address as *mut u8, byte, 64 * 64 * 4) };
        write(0x40);
        host.execute(&[&reading()]);
        assert!((texel() - 64.0 / 255.0).abs() < 1e-6, "uploaded: {}", texel());
        // The title writes the memory again and a list reading the texture
        // is recorded: its upload is due.
        write(0x80);
        let late = reading();
        // A list recorded after it, holding a host copy into the texture
        // (its mark; what it copies is the host's business), runs first.
        let copying = host.new_list().unwrap();
        crate::texture::host_writes(&copying, object);
        copying.close();
        host.execute(&[&copying]);
        host.execute(&[&late]);
        assert!(
            (texel() - 64.0 / 255.0).abs() < 1e-6,
            "the host's texels kept, not title memory uploaded over them: {}",
            texel()
        );
    }

    /// A texture fed from title memory given up (`resource::evict`) while a
    /// recorded list names it: the list still reads it, and the next use
    /// makes it again with its bytes from title memory.
    #[test]
    fn a_texture_given_up_is_made_again_with_its_bytes_and_recorded_lists_keep_it() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let slots = Slots::new(2);
        let read = compile_cs(READ);
        let (out, data) = host.shared_buffer(64 * 64 * 16).unwrap();
        let address = crate::watch::tests::pool(1) as u64;
        let object = texture_at_address(address, &texture_words(64, 64, 28, 0x100, 0));
        // SAFETY: the texture's memory, 256-byte rows of 64 texels.
        unsafe { std::ptr::write_bytes(address as *mut u8, 0x40, 64 * 64 * 4) };
        let mut desc = [0u32; 10];
        desc[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
        let view = View::Shader(object as usize, Some(desc));
        let record = || {
            slots.make(0, &view);
            let list = host.new_list().unwrap();
            readable(&list, &used(ResourceType::Srv), &view, false);
            run(&list, &slots, &read, 0, Some(&out), (8, 8));
            list.close();
            list
        };
        // SAFETY: inside the mapped output.
        let texel = || unsafe { (data as *const [f32; 4]).read() }[0];
        let list = record();
        assert!(crate::resource::give_up_now(object), "fed from title memory");
        assert!(crate::resource::made_copy(object).is_none(), "its title texture let go");
        host.execute(&[&list]);
        assert!((texel() - 64.0 / 255.0).abs() < 1e-6, "the recorded list read it");
        // SAFETY: inside the mapped output.
        unsafe { std::ptr::write_bytes(data, 0, 16) };
        let list = record();
        host.execute(&[&list]);
        assert!((texel() - 64.0 / 255.0).abs() < 1e-6, "made again with its bytes");
        assert_eq!(crate::texture::uploads(object), 1, "uploaded into the new one");
    }

    /// Textures brought up in one submission share staging space (parts
    /// of one upload buffer): each reads its own bytes.
    #[test]
    fn textures_uploaded_together_each_read_their_own_bytes() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let slots = Slots::new(2);
        let read = compile_cs(READ);
        let outs: Vec<_> = (0..2).map(|_| host.shared_buffer(64 * 64 * 16).unwrap()).collect();
        let pool = crate::watch::tests::pool(2);
        let views: Vec<View> = (0..2usize)
            .map(|k| {
                let address = (pool + k * crate::watch::PAGE) as u64;
                // SAFETY: the texture's memory in our pool, 256-byte rows of 64 texels.
                unsafe { std::ptr::write_bytes(address as *mut u8, 0x40 * (k as u8 + 1), 64 * 64 * 4) };
                let object = texture_at_address(address, &texture_words(64, 64, 28, 0x100, 0));
                let mut desc = [0u32; 10];
                desc[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
                View::Shader(object as usize, Some(desc))
            })
            .collect();
        let lists: Vec<_> = (0..2usize)
            .map(|k| {
                slots.make(k as u32, &views[k]);
                let list = host.new_list().unwrap();
                readable(&list, &used(ResourceType::Srv), &views[k], false);
                run(&list, &slots, &read, k as u32, Some(&outs[k].0), (8, 8));
                list.close();
                list
            })
            .collect();
        host.execute(&[&lists[0], &lists[1]]);
        for (k, (_, data)) in outs.iter().enumerate() {
            // SAFETY: inside the mapped output.
            let texel = unsafe { (*data as *const [f32; 4]).read() };
            assert!((texel[0] - (0x40 * (k + 1)) as f32 / 255.0).abs() < 1e-6, "texture {k}: {}", texel[0]);
        }
    }

    /// A texture written in a page that holds only its own bytes is uploaded
    /// without hashing them (a movie frame rewritten every frame), so even
    /// the same bytes again are uploaded.
    #[test]
    fn a_texture_owning_its_pages_is_uploaded_on_any_write() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let slots = Slots::new(2);
        let read = compile_cs(READ);
        let (out, data) = host.shared_buffer(64 * 64 * 16).unwrap();
        // RGBA8 128x128, linear: one whole 64 KiB page.
        let address = crate::watch::tests::pool(1) as u64;
        let object = texture_at_address(address, &texture_words(128, 128, 28, 0x100, 0));
        let mut desc = [0u32; 10];
        desc[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
        let view = View::Shader(object as usize, Some(desc));
        slots.make(0, &view);
        let submit = |byte: u8| {
            // SAFETY: the texture's memory, one page.
            unsafe { std::ptr::write_bytes(address as *mut u8, byte, crate::watch::PAGE) };
            let list = host.new_list().unwrap();
            readable(&list, &used(ResourceType::Srv), &view, false);
            run(&list, &slots, &read, 0, Some(&out), (8, 8));
            list.close();
            let before = crate::texture::uploads(object);
            host.execute(&[&list]);
            // SAFETY: inside the mapped output.
            let texel = unsafe { (data as *const [f32; 4]).read() };
            (crate::texture::uploads(object) - before, texel[0])
        };
        assert_eq!(submit(0x40).0, 1);
        assert_eq!(submit(0x40).0, 1, "its own page written: uploaded");
        let (n, x) = submit(0x80);
        assert_eq!(n, 1);
        assert!((x - 128.0 / 255.0).abs() < 1e-6, "a reused staging buffer carries the new bytes: {x}");
    }

    /// A title write into one mip of a texture uploads that mip alone (the
    /// pages of the others did not change), and the others keep their
    /// contents.
    #[test]
    fn a_write_into_one_mip_uploads_that_mip_alone() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let slots = Slots::new(2);
        let read = compile_cs(READ);
        let (out, data) = host.shared_buffer(64 * 64 * 16).unwrap();
        // RGBA8 512x512 with two mips, linear, in memory the journal follows.
        let address = crate::watch::tests::pool(32) as u64;
        let mut words = texture_words(512, 512, 28, 0x100, 0);
        words[7] = 1 | 2 << 16;
        let object = texture_at_address(address, &words);
        let (_, desc) = crate::resource::texture_memory(object).unwrap();
        let layout = crate::resource::texture_layout(&desc).unwrap().planes[0].layout.clone();
        let mip1 = layout.mips[1].offset as usize;
        // SAFETY: the texture's memory (its layout's size).
        unsafe { std::ptr::write_bytes(address as *mut u8, 0x40, layout.size as usize) };
        let mut view = [0u32; 10];
        view[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 2]);
        let view = View::Shader(object as usize, Some(view));
        slots.make(0, &view);
        let submit = || {
            let list = host.new_list().unwrap();
            readable(&list, &used(ResourceType::Srv), &view, false);
            run(&list, &slots, &read, 0, Some(&out), (8, 8));
            list.close();
            let before = crate::texture::copied(object);
            host.execute(&[&list]);
            // SAFETY: inside the mapped output.
            let texel = unsafe { (data as *const [f32; 4]).read() };
            (crate::texture::copied(object) - before, texel[0])
        };
        assert_eq!(submit().0, 2, "both mips at first");
        // SAFETY: mip 1's bytes (256x256 texels of 4 bytes).
        unsafe { std::ptr::write_bytes((address as usize + mip1) as *mut u8, 0x80, 256 * 256 * 4) };
        let (n, x) = submit();
        assert_eq!(n, 1, "mip 1 alone");
        assert!((x - 64.0 / 255.0).abs() < 1e-6, "mip 0 kept: {x}");
    }

    /// A depth texture with stencil (the console's 16-bit depth, the
    /// host's 32-bit float) written through unordered views of its planes,
    /// then read as depth and stencil: the 16-bit depth arrives as the
    /// float the title's shaders compute for it, the stencil as written,
    /// and a draw at that depth passes an EQUAL test. Rendered as depth (a
    /// clear), then used through the unordered view: back in 16 bits.
    #[test]
    fn a_depth_texture_written_through_unordered_views_reads_as_depth() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let slots = Slots::new(4);
        let address = title_memory(1 << 22);
        let depth = texture_at_address(address, &texture_words(64, 64, 118, 0, 2));
        let copy = crate::resource::host_copy(depth).expect("a host depth texture");
        let planes = [
            View::Unordered(depth as usize, 0, Some([56, 4, 0, 0, 0, 0, 0, 0, 0, 0])),
            View::Unordered(depth as usize, 0, Some([62, 4, 0, 1, 0, 0, 0, 0, 0, 0])),
        ];
        slots.make(0, &planes[0]);
        slots.make(1, &planes[1]);
        let reads = [
            View::Shader(depth as usize, Some([119, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0])),
            View::Shader(depth as usize, Some([120, 4, 0x1688, 0, 0, 1, 1, 0, 0, 0])),
        ];
        slots.make(2, &reads[0]);
        slots.make(3, &reads[1]);
        let write = compile_cs(
            r#"
#define RS "DescriptorTable(UAV(u0, numDescriptors=2))"
RWTexture2D<float> d : register(u0);
RWTexture2D<uint> s : register(u1);
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    d[id.xy] = (1 + id.x + 64 * id.y) * (1.0 / 65535.0);
    s[id.xy] = (id.x ^ id.y) & 0xff;
}
"#,
        );
        let read = compile_cs(
            r#"
#define RS "DescriptorTable(SRV(t0, numDescriptors=2)), UAV(u1)"
Texture2D<float> d : register(t0);
Texture2D<uint2> s : register(t1);
RWByteAddressBuffer o : register(u1);
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    o.Store2((id.y * 64 + id.x) * 8, uint2(asuint(d.Load(int3(id.xy, 0))), s.Load(int3(id.xy, 0)).g));
}
"#,
        );
        let (out, data) = host.shared_buffer(64 * 64 * 8).unwrap();
        // The depth texture's planes as bytes, read back after.
        // SAFETY: a live resource.
        let dd = unsafe { copy.texture.GetDesc() };
        let mut f = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 2];
        let mut total = 0;
        // SAFETY: outputs for two subresources.
        unsafe { host.device.GetCopyableFootprints(&dd, 0, 2, 0, Some(f.as_mut_ptr()), None, None, Some(&mut total)) };
        let (raw, raw_data) = host.shared_buffer(total).unwrap();
        let list = host.new_list().unwrap();
        for v in &planes {
            readable(&list, &used(ResourceType::Uav), v, false);
        }
        run(&list, &slots, &write, 0, None, (8, 8));
        for v in &reads {
            readable(&list, &used(ResourceType::Srv), v, false);
        }
        assert!(list.take_rebind(), "the conversion ran in the list");
        run(&list, &slots, &read, 2, Some(&out), (8, 8));
        crate::list::ensure_state(&list, depth, 0x800);
        let at = |r: &ID3D12Resource, sub: u32| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the copy does not release.
            pResource: unsafe { std::mem::transmute_copy(r) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
        };
        let to = |fp: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(&raw) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
        };
        // SAFETY: an open list, the texture in the copy source state.
        unsafe {
            list.list.CopyTextureRegion(&to(f[0]), 0, 0, 0, &at(&copy.texture, 0), None);
            list.list.CopyTextureRegion(&to(f[1]), 0, 0, 0, &at(&copy.texture, 1), None);
        }
        list.close();
        host.execute(&[&list]);
        // The title's float for 16-bit value u (its 1/65535 is 0x37800080).
        let float = |u: u32| (u as f32 * f32::from_bits(0x3780_0080)).to_bits();
        for (x, y) in [(0usize, 0usize), (5, 0), (63, 2), (17, 40), (63, 63)] {
            let k = (1 + x + 64 * y) as u32;
            // SAFETY: inside the mapped buffers.
            let [depth_bits, stencil] = unsafe { (data.add((y * 64 + x) * 8) as *const [u32; 2]).read() };
            let got = f32::from_bits(depth_bits);
            assert!((got - k as f32 / 65535.0).abs() < 1e-7, "depth at {x},{y}: {got}");
            assert_eq!(stencil, ((x ^ y) & 0xff) as u32, "stencil at {x},{y}");
            // SAFETY: inside the mapped buffer, by the footprints.
            let (word, byte) = unsafe {
                (
                    (raw_data.add(f[0].Offset as usize + y * f[0].Footprint.RowPitch as usize + x * 4) as *const u32).read(),
                    raw_data.add(f[1].Offset as usize + y * f[1].Footprint.RowPitch as usize + x).read(),
                )
            };
            assert_eq!(word, float(k), "depth at {x},{y}");
            assert_eq!(u32::from(byte), ((x ^ y) & 0xff) as u32);
        }
        // Tested EQUAL against a point at the depth the title's tiled
        // lighting gives value k (k times its 1/65535), as the console's
        // 16-bit depth passes it for every k. In 24-bit depth on the RX 6700
        // XT only k = 258 of 1..=4096 passed.
        let passed = equal_test_passes(depth, &copy.texture);
        let failed: Vec<u32> = (1..=4096).filter(|&k| !passed[k as usize - 1]).collect();
        assert!(failed.is_empty(), "EQUAL fails at {failed:?}");
        // Rendered as depth (a clear of both planes), then used through
        // the unordered view: copied to the twin, converted back.
        list.reset();
        crate::list::ensure_state(&list, depth, 0x10);
        let dsv = D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        let handle = host.dsv(&copy.texture, Some(&dsv));
        // SAFETY: an open list, the texture in the depth write state.
        unsafe {
            list.list.ClearDepthStencilView(handle, D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, 0.5, 0x11, None)
        };
        readable(&list, &used(ResourceType::Uav), &planes[0], false);
        let twin = copy.twin.get().and_then(Option::as_ref).expect("a twin");
        let mut g = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 2];
        for (p, plane) in twin.planes.iter().enumerate() {
            // SAFETY: a live resource.
            let pd = unsafe { plane.texture.GetDesc() };
            // SAFETY: an output for one subresource.
            unsafe { host.device.GetCopyableFootprints(&pd, 0, 1, f[p].Offset, Some(&mut g[p]), None, None, None) };
            if let Some(b) = list.move_texture(plane, 0x800) {
                // SAFETY: an open list.
                unsafe { list.list.ResourceBarrier(&[b]) };
            }
        }
        // SAFETY: an open list, the twin's planes in the copy source state.
        unsafe {
            list.list.CopyTextureRegion(&to(g[0]), 0, 0, 0, &at(&twin.planes[0].texture, 0), None);
            list.list.CopyTextureRegion(&to(g[1]), 0, 0, 0, &at(&twin.planes[1].texture, 0), None);
        }
        list.close();
        host.execute(&[&list]);
        for (x, y) in [(0usize, 0usize), (63, 63)] {
            // SAFETY: inside the mapped buffer, by the footprints.
            let (half, byte) = unsafe {
                (
                    (raw_data.add(g[0].Offset as usize + y * g[0].Footprint.RowPitch as usize + x * 2) as *const u16).read(),
                    raw_data.add(g[1].Offset as usize + y * g[1].Footprint.RowPitch as usize + x).read(),
                )
            };
            assert_eq!(half, 32768, "16-bit depth at {x},{y}");
            assert_eq!(byte, 0x11, "stencil at {x},{y}");
        }
    }


    /// Unordered-access-only 1D and 3D title textures (the colour grading
    /// bakes: a 4096 R32_FLOAT curve, a 64^3 RGBA16F table) keep what a
    /// dispatch writes through their unordered views, whole (a 3D view of
    /// every depth slice, -1), and a shader view reads it.
    #[test]
    fn unordered_1d_and_3d_textures_keep_their_writes() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let slots = Slots::new(2);
        let (out, data) = host.shared_buffer(64 * 64 * 16).unwrap();
        // Description words (dimension, width, height, depth | mips << 16,
        // format), the unordered view's and shader view's words, the
        // shaders' bodies, groups, a texel to check and its value.
        type Case = ([u32; 5], [u32; 10], [u32; 10], &'static str, &'static str, (u32, u32), [f32; 4]);
        let cases: [Case; 2] = [
            (
                [2, 4096, 1, 1 | 1 << 16, 41],
                [41, 2, 0, 0, 0, 0, 0, 0, 0, 0],
                [41, 2, 0x1688, 0, 0, 1, 0, 0, 0, 0],
                "RWTexture1D<float> o : register(u0); void put(uint3 p) { if (p.y == 0 && p.z == 0) o[p.x] = p.x * 0.25; }",
                "Texture1D<float4> t : register(t0); float4 get(uint3 p) { return t.Load(int2(p.y * 64 + p.x, 0)); }",
                (512, 1),
                [(2 * 64 + 7) as f32 * 0.25, 0.0, 0.0, 1.0],
            ),
            (
                [4, 64, 64, 64 | 1 << 16, 10],
                [10, 8, 0, 0, u32::MAX, 0, 0, 0, 0, 0],
                [10, 8, 0x1688, 0, 0, 1, 0, 0, 0, 0],
                "RWTexture3D<float4> o : register(u0); void put(uint3 p) { o[p] = float4(p, 1) / 64; }",
                "Texture3D<float4> t : register(t0); float4 get(uint3 p) { return t.Load(int4(p.x, p.y, 40, 0)); }",
                (8, 8),
                [7.0 / 64.0, 2.0 / 64.0, 40.0 / 64.0, 1.0 / 64.0],
            ),
        ];
        for (round, (d, uav, srv, put, get, groups, want)) in cases.into_iter().enumerate() {
            let address = title_memory(1 << 22);
            let words = [d[0], 0, 0, 0, d[1], 0, d[2], d[3], d[4], 1, 0, 0, 4, 0];
            let texture = texture_at_address(address, &words);
            let unordered = View::Unordered(texture as usize, 0, Some(uav));
            let shader = View::Shader(texture as usize, Some(srv));
            slots.make(0, &unordered);
            slots.make(1, &shader);
            let write = compile_cs(&format!(
                "#define RS \"DescriptorTable(UAV(u0))\"\n{put}\n[RootSignature(RS)]\n[numthreads(8, 8, 1)]\nvoid main(uint3 id : SV_DispatchThreadID) {{ for (uint z = 0; z < 64; z++) put(uint3(id.xy, z)); }}"
            ));
            let read = compile_cs(&format!(
                "#define RS \"DescriptorTable(SRV(t0)), UAV(u1)\"\n{get}\nRWByteAddressBuffer o : register(u1);\n[RootSignature(RS)]\n[numthreads(8, 8, 1)]\nvoid main(uint3 id : SV_DispatchThreadID) {{ o.Store4((id.y * 64 + id.x) * 16, asuint(get(id))); }}"
            ));
            let list = host.new_list().unwrap();
            readable(&list, &used(ResourceType::Uav), &unordered, false);
            run(&list, &slots, &write, 0, None, groups);
            readable(&list, &used(ResourceType::Srv), &shader, false);
            run(&list, &slots, &read, 1, Some(&out), (8, 8));
            list.close();
            host.execute(&[&list]);
            // SAFETY: inside the mapped output: texel (7, 2) of the read.
            let got = unsafe { (data.add((2 * 64 + 7) * 16) as *const [f32; 4]).read() };
            assert_eq!(got, want, "round {round}");
        }
    }

    /// A structured view the title places off its buffer's elements (the
    /// culling constants at a ring position) is made over a copy of its own
    /// bytes; one on an element views the buffer's copy.
    #[test]
    fn structured_views_off_their_buffers_elements_get_their_own_copy() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let src = buffer(1 << 16);
        let (bytes, _) = crate::resource::buffer_bytes(src).unwrap();
        let start = bytes as u64;
        // SAFETY: a plain CPU-side heap of one view.
        let cpu: ID3D12DescriptorHeap = unsafe {
            host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                ..Default::default()
            })
        }
        .unwrap();
        // SAFETY: a live heap.
        let at = unsafe { cpu.GetCPUDescriptorHandleForHeapStart() };
        // Four 456-byte elements placed at `address` (resource and view
        // descriptions as the title passes them to device 0x230).
        let view = |address: u64| {
            let resource: [u32; 14] = [1, 0, 0, 0, 4 * 456, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
            let mut desc = [0u32; 16];
            desc[..10].copy_from_slice(&[0, 1, 5768, 0, 0, 0, 4, 456, 0, 0]);
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, resource, desc)
        };
        let width = |address: u64| {
            let made = crate::descriptor::host::make_view(&view(address), at).expect("a view");
            // SAFETY: a live buffer.
            unsafe { made.GetDesc() }.Width
        };
        assert_eq!(width(start + 456), 1 << 16, "on an element: the buffer's copy");
        assert_ne!(width(start + 100), 1 << 16, "off: a copy of its own bytes (in a shared buffer)");
        let (copy, address, len) = crate::descriptor::host::view_copy(&view(start + 100)).unwrap();
        assert_eq!((copy.range(), address, len), ((start + 100, 4 * 456), start + 100, 4 * 456));
        drop(copy);
        // A slot made from the view holds its copy: after more than a
        // thousand other views' copies, draws still find (and refresh) the
        // copy the slot shows; rewritten, the slot lets it go.
        let null = std::ptr::null();
        let heap_desc: [u32; 8] = [0, 8, 1, 0, 0, 0, 0, 0];
        let mut heap = null;
        let iid = crate::object::guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
        assert_eq!(crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut heap), S_OK);
        let slots = crate::descriptor::heap(heap).host().expect("a host view heap");
        slots.make_at(0, &view(start + 100));
        let shown = std::sync::Arc::downgrade(&crate::descriptor::host::view_copy(&view(start + 100)).unwrap().0);
        for k in 1..1200 {
            if (100 + 4 * k) % 456 != 0 {
                crate::descriptor::host::view_copy(&view(start + 100 + 4 * k)).unwrap();
            }
        }
        let found = crate::descriptor::host::view_copy(&view(start + 100)).unwrap().0;
        assert!(shown.upgrade().is_some_and(|s| std::sync::Arc::ptr_eq(&s, &found)), "the slot's copy");
        drop(found);
        slots.make_null(0);
        assert!(shown.upgrade().is_none(), "released with the slot");
    }
}

/// (rx580) All 16 final-gather compute shader variants of
/// `indirect_diffuse_lighting` (CS_FinalGather_*).
const GI_FINAL_GATHER_SHADERS: [&str; 16] = [
    "280ca1bc1c661b09",
    "4ffbe3ba14ce55f2",
    "6f2179fb967ad15a",
    "6a6ba6d64dfab671",
    "50d8d611c254e5ed",
    "d0e2a82c01b3fdf1",
    "2dc364df5d3278b8",
    "d19c3febe49c9d35",
    "fbfcd5cf080a1ed0",
    "dcfecfae48dceed5",
    "6f6258015564a908",
    "743d27046a4314fb",
    "1990de5f0da40d2e",
    "c940b98b5601d7a8",
    "940c2635dc1312f4",
    "20b29129b7ef19a1",
];

/// (rx580) Upstream ScreenProbes ray/trace/temporal/filter passes skipped only
/// when `VICTORY_GI_STANDIN_SKIP=1` (ported from rx580-fps). Counter-clear
/// passes stay active so indirect-arg buffers remain initialized.
const GI_SKIP_UPSTREAM_SHADERS: [&str; 10] = [
    "39f0e9aeb156a61c", // CS_ScreenProbes_ActivateRays
    "cb6adcc6da2613ff", // CS_ScreenProbes_EvaluateRayRequests_RayBinning
    "66d8f8f6a74feddb", // CS_ScreenProbes_GenerateRayBins
    "f22a76fcb967ee59", // CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_WithFar
    "ffdb43445541c981", // CS_ScreenProbes_GenerateShaderBins
    "b48d48f8304e5bd3", // CS_ScreenProbe_RayMiss
    "6bb493a39685ddcc", // CS_ScreenProbes_Inject
    "34fb51b8a0312e82", // CS_ScreenProbes_TemporalResolve_ReflectiveCaustics
    "8cb27ccf2d50c606", // CS_ScreenProbes_RadianceSpatialFilter
    "17e736204a05a105", // CS_ScreenProbes_PrefilterRadianceMips
];

fn is_gi_final_gather(p: &HostPipeline) -> bool {
    p.compute
        && p.stages
            .first()
            .is_some_and(|s| GI_FINAL_GATHER_SHADERS.contains(&s.shader.hash.as_str()))
}

fn is_gi_skip_upstream(p: &HostPipeline) -> bool {
    p.compute
        && p.stages
            .first()
            .is_some_and(|s| GI_SKIP_UPSTREAM_SHADERS.contains(&s.shader.hash.as_str()))
}

fn gi_standin_skip() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::gi_standin_skip()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static SKIP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *SKIP.get_or_init(|| {
            gi_standin().is_some()
                && std::env::var("VICTORY_GI_STANDIN_SKIP")
                    .is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true"))
        })
    }
}

/// (rx580) `VICTORY_GI_STANDIN`: unset/0/off none; 1/on a dim sky-tinted
/// ambient; `v` or `r,g,b` (linear HDR) that colour.
fn gi_standin() -> Option<[f32; 4]> {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::gi_standin()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static COLOR: std::sync::OnceLock<Option<[f32; 4]>> = std::sync::OnceLock::new();
        *COLOR.get_or_init(|| {
            let raw = std::env::var("VICTORY_GI_STANDIN").ok()?;
            let s = raw.trim();
            let color = match s {
                "" | "0" | "off" | "false" => None,
                "1" | "on" | "true" => Some([0.04, 0.05, 0.07, 1.0]),
                _ => {
                    let v: Vec<f32> = s.split(',').filter_map(|p| p.trim().parse().ok()).collect();
                    match v.as_slice() {
                        &[x] => Some([x, x, x, 1.0]),
                        &[r, g, b] => Some([r, g, b, 1.0]),
                        _ => None,
                    }
                }
            };
            if let Some(rgba) = color {
                tracing::info!(?rgba, "VICTORY_GI_STANDIN active: final gather diffuse light outputs cleared to it");
            }
            color
        })
    }
}

/// Non-negative linear RGB as R9G9B9E5 bits (9-bit mantissas, shared 5-bit
/// exponent, bias 15).
fn pack_r9g9b9e5(rgba: [f32; 4]) -> u32 {
    const MAX: f32 = 65408.0; // (511/512) * 2^16
    let [r, g, b] = [rgba[0], rgba[1], rgba[2]].map(|c| if c.is_finite() { c.clamp(0.0, MAX) } else { 0.0 });
    let max = r.max(g).max(b);
    if max <= 0.0 {
        return 0;
    }
    let mut exp = (max.log2().floor() as i32).max(-16) + 1 + 15;
    let mut scale = 2f32.powi(exp - 15 - 9);
    if (max / scale + 0.5).floor() as i32 == 512 {
        exp += 1;
        scale *= 2.0;
    }
    let q = |c: f32| ((c / scale + 0.5).floor() as u32).min(511);
    q(r) | q(g) << 9 | q(b) << 18 | (exp.clamp(0, 31) as u32) << 27
}

#[cfg(test)]
mod gi_standin_tests {
    #[test]
    fn r9g9b9e5_packs_one_and_zero() {
        assert_eq!(super::pack_r9g9b9e5([0.0; 4]), 0);
        let one = super::pack_r9g9b9e5([1.0, 1.0, 1.0, 1.0]);
        let exp = (one >> 27) as i32;
        let m = one & 511;
        assert!(((m as f32) * 2f32.powi(exp - 15 - 9) - 1.0).abs() < 1e-3, "{one:#x}");
    }
}

#[cfg(all(test, feature = "diagnostics"))]
mod ei_flat_census_tests {
    use super::*;
    use victory_shader::emit::UserData;

    fn make_item<'a>(
        pipeline: usize,
        state: &'a ItemState,
        graphics: &'a [Root],
        records: u32,
        cs_ud: &'a [UserData],
        gfx_ud: &'a [UserData],
    ) -> CensusItem<'a> {
        CensusItem {
            pipeline,
            heaps: [1, 2],
            state,
            graphics,
            records,
            direct_groups: None,
            capacity: 1024,
            args_buf: Some(0x1000),
            count_buf: None,
            cs_ud,
            cs_ud_dwords: if cs_ud.is_empty() { 0 } else { 4 },
            cs_cbvs: &[],
            cs_srvs: &[],
            cs_uavs: &[],
            gfx_ud,
            gfx_ud_dwords: if gfx_ud.is_empty() { 0 } else { 4 },
            gfx_cbvs: &[],
            gfx_srvs: &[],
            gfx_uavs: &[],
            expanded: false,
        }
    }

    #[test]
    fn counts_distinct_ud_subruns_state_and_interleaving() {
        let cs_ud = [
            UserData { index: 0, slot: 0, root: RootType::Constants, dword: 0 },
            UserData { index: 1, slot: 2, root: RootType::Descriptor, dword: 0 },
        ];
        let gfx_ud = [UserData { index: 0, slot: 1, root: RootType::Table, dword: 0 }];
        let st_a = ItemState::default();
        let st_b = ItemState { stencil_ref: Some(7), ..Default::default() };

        // Run 1 (pipe 10): 3 calls, cs_ud changes every call, gfx_ud is [T1, T1, T2], state is [A, A, A]
        let g0 = [Root::Constants(vec![1]), Root::Table(0x100), Root::View(0x5000)];
        let g1 = [Root::Constants(vec![2]), Root::Table(0x100), Root::View(0x5000)];
        let g2 = [Root::Constants(vec![3]), Root::Table(0x200), Root::View(0x6000)];
        // Run 2 (pipe 20): 2 calls, identical cs_ud & gfx_ud, state changes A -> B
        let g3 = [Root::Constants(vec![9]), Root::Table(0x300), Root::View(0x7000)];
        // Run 3 (pipe 10 again -> interleaved): 1 call, 2 records, no gfx_ud
        let g4 = [Root::Constants(vec![4]), Root::Table(0x100), Root::View(0x5000)];

        let items = [
            make_item(10, &st_a, &g0, 1, &cs_ud, &gfx_ud),
            make_item(10, &st_a, &g1, 1, &cs_ud, &gfx_ud),
            make_item(10, &st_a, &g2, 1, &cs_ud, &gfx_ud),
            make_item(20, &st_a, &g3, 1, &cs_ud, &gfx_ud),
            make_item(20, &st_b, &g3, 1, &cs_ud, &gfx_ud),
            make_item(10, &st_a, &g4, 2, &cs_ud, &[]),
        ];

        let c = analyze_ei_flat_census(&items);
        assert_eq!(c.runs, 3);
        assert_eq!(c.calls, 6);
        assert_eq!(c.records, 7);
        assert_eq!(c.multi_rec_calls, 1);
        assert_eq!(c.gfx_ud_zero_recs, 2);
        // Run 1: 3 cs, 2 gfx, 1 st | Run 2: 1 cs, 1 gfx, 2 st | Run 3: 1 cs, 1 gfx, 1 st
        assert_eq!(c.distinct_cs_ud, 5);
        assert_eq!(c.distinct_gfx_ud, 4);
        assert_eq!(c.distinct_state, 4);
        // Subruns: cs = 3 + 1 + 1 = 5; gfx+state = 2 + 2 + 1 = 5
        assert_eq!(c.cs_subruns, 5);
        assert_eq!(c.gfx_subruns, 5);
        // Const runs: cs = Run 2 (2 recs) + Run 3 (2 recs); gfx+st = Run 3 (2 recs) only (Run 2 state changed)
        assert_eq!(c.const_cs_runs, 2);
        assert_eq!(c.const_cs_recs, 4);
        assert_eq!(c.const_gfx_runs, 1);
        assert_eq!(c.const_gfx_recs, 2);
        // Diff kinds: cs const changed twice (g0->g1, g1->g2), desc once (g1->g2); gfx table once (g1->g2)
        assert_eq!((c.cs_diff_const, c.cs_diff_table, c.cs_diff_desc), (2, 0, 1));
        assert_eq!((c.gfx_diff_const, c.gfx_diff_table, c.gfx_diff_desc), (0, 1, 0));
        // Pipe interleaving: 3 pipe runs (10, 20, 10) vs 2 unique pipes (10, 20)
        assert_eq!(c.batch_pipe_runs, 3);
        assert_eq!(c.batch_unique_pipes, 2);
        assert_eq!((c.cs_ud_max_dw, c.gfx_ud_max_dw), (4, 4));
    }
}

#[cfg(test)]
mod ei_flat_sort_tests {
    use super::*;
    use crate::pipeline::host::{
        SORT_BLOCK_BLEND, SORT_BLOCK_DEPTH_EQ_RO, SORT_BLOCK_DEPTH_LE, SORT_BLOCK_UAV,
        UAV_REASON_HEAP, UAV_REASON_USED, UAV_REASON_VIEW_MARKS,
    };

    #[derive(Clone, Copy)]
    struct TestItem {
        meta: SortItemMeta,
        state: u32,
    }

    fn item_uav(
        pipe: usize,
        block: u8,
        uav_reason: u8,
        q: u64,
        rt: (u32, i32),
        flat: bool,
        st: u32,
    ) -> TestItem {
        TestItem {
            meta: SortItemMeta {
                pipeline: pipe,
                heaps: [1, 2],
                flat_ready: flat,
                sort_block: block,
                uav_reason,
                rt_sig: rt,
                query_epoch: q,
            },
            state: st,
        }
    }

    fn item(pipe: usize, block: u8, q: u64, rt: (u32, i32), flat: bool, st: u32) -> TestItem {
        item_uav(pipe, block, 0, q, rt, flat, st)
    }

    #[test]
    fn reorder_merges_interleaved_and_respects_fences() {
        let rt0 = (3, 40);
        let rt1 = (1, 40);

        // 1. Pure interleaved opaque [A0, B1, A2, B3] -> [A0, A2, B1, B3],
        //    including shaders with `UAV_REASON_VIEW_MARKS` only (`mark_view_read`).
        let items = [
            item_uav(10, 0, UAV_REASON_VIEW_MARKS, 0, rt0, true, 0),
            item_uav(20, 0, UAV_REASON_VIEW_MARKS, 0, rt0, true, 0),
            item_uav(10, 0, UAV_REASON_VIEW_MARKS, 0, rt0, true, 0),
            item(20, 0, 0, rt0, true, 0),
        ];
        let (ord, c) = reorder_batch_indices(&items, |x| x.meta, |a, b| a.state == b.state, 1, true);
        assert_eq!(ord, vec![0, 2, 1, 3]);
        assert_eq!(c.allowed_view_marks, 3);
        assert_eq!(c.kept_uav, 0);

        // 2. Blend and real UAV stay in place as full ordering fences and report UAV reason split.
        let items = [
            item(10, 0, 0, rt0, true, 0),
            item(20, 0, 0, rt0, true, 0),
            item(10, 0, 0, rt0, true, 0),
            item(30, SORT_BLOCK_BLEND, 0, rt0, true, 0),
            item(20, 0, 0, rt0, true, 0),
            item_uav(10, SORT_BLOCK_UAV, UAV_REASON_HEAP | UAV_REASON_USED, 0, rt0, true, 0),
            item(20, 0, 0, rt0, true, 0),
        ];
        let (ord, c) = reorder_batch_indices(&items, |x| x.meta, |a, b| a.state == b.state, 1, true);
        assert_eq!(ord, vec![0, 2, 1, 3, 4, 5, 6]);
        assert_eq!(
            (c.kept_blend, c.kept_uav, c.kept_uav_heap, c.kept_uav_used, c.kept_uav_root),
            (1, 1, 1, 1, 0)
        );

        // 3. Query epoch and RT signature act as segment fences; notflat stays in place.
        let items = [
            item(10, 0, 0, rt0, false, 0),
            item(10, 0, 0, rt0, true, 0),
            item(20, 0, 0, rt0, true, 0),
            item(10, 0, 1, rt0, true, 0),
            item(20, 0, 1, rt1, true, 0),
            item(10, 0, 1, rt1, true, 0),
            item(20, 0, 1, rt1, true, 0),
        ];
        let (ord, c) = reorder_batch_indices(&items, |x| x.meta, |a, b| a.state == b.state, 1, true);
        assert_eq!(ord, vec![0, 1, 2, 3, 4, 6, 5]);
        assert_eq!((c.kept_notflat, c.kept_query, c.kept_rt), (1, 1, 1));

        // 4. Mode 1 fences LE and RO_EQ; Mode 2 reorders and merges across them.
        let items = [
            item(10, SORT_BLOCK_DEPTH_LE, 0, rt0, true, 0),
            item(20, SORT_BLOCK_DEPTH_EQ_RO, 0, rt0, true, 0),
            item(10, SORT_BLOCK_DEPTH_LE, 0, rt0, true, 0),
            item(20, SORT_BLOCK_DEPTH_EQ_RO, 0, rt0, true, 0),
        ];
        let (ord1, c1) = reorder_batch_indices(&items, |x| x.meta, |a, b| a.state == b.state, 1, true);
        assert_eq!(ord1, vec![0, 1, 2, 3]);
        assert_eq!((c1.kept_depth_le, c1.kept_depth_ro_eq), (2, 2));
        let (ord2, c2) = reorder_batch_indices(&items, |x| x.meta, |a, b| a.state == b.state, 2, true);
        assert_eq!(ord2, vec![0, 2, 1, 3]);
        assert_eq!((c2.kept_depth_le, c2.kept_depth_ro_eq), (0, 0));

        // 5. Per-item state splits buckets when enabled, ignores when disabled.
        let items = [
            item(10, 0, 0, rt0, true, 1),
            item(20, 0, 0, rt0, true, 1),
            item(10, 0, 0, rt0, true, 2),
            item(10, 0, 0, rt0, true, 1),
        ];
        let (ord_st, _) = reorder_batch_indices(&items, |x| x.meta, |a, b| a.state == b.state, 1, true);
        assert_eq!(ord_st, vec![0, 3, 1, 2]);
        let (ord_nost, _) = reorder_batch_indices(&items, |x| x.meta, |a, b| a.state == b.state, 1, false);
        assert_eq!(ord_nost, vec![0, 2, 3, 1]);
    }
}
