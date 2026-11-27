//! Diagnostics: where the submission copies of title memory go (which
//! ranges, how often, of what memory) and what limits their rate, logged
//! with the frame-rate line. `VICTORY_COPY_MODE=plain` copies without the
//! mapped-page guard, `none` skips the copies (both for timing only).

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Counters since the last line.
pub(crate) enum C {
    Submissions,
    Copies,
    CopyBytes,
    Refreshes,
    RefreshBytes,
    Skipped,
    SkippedBytes,
    Runs,
    RunUs,
    Queries,
    QueryUs,
    MoveUs,
    Unmapped,
    /// Write-watch askings and their time.
    Watches,
    WatchUs,
    /// Bytes of watched ranges checked, and of those found unchanged.
    Checked,
    Unchanged,
    /// Copies that met an unmapped page.
    Fallbacks,
    /// Writes taken by the guard on view memory.
    GuardFaults,
    /// Texture bytes detiled after a watched write; hashed; detiled after a
    /// hash change.
    TexWatched,
    TexHashed,
    TexChanged,
    /// Time in the kernel's write-watch answers, in the view check of the
    /// guard, in protecting; bytes and time of copies of memory neither
    /// watched nor guarded (copied whole).
    KernelUs,
    ViewQueryUs,
    ProtectUs,
    WholeBytes,
    WholeUs,
    /// Snapshots of ranges shaders write (bytes, time); page faults while
    /// preparing submissions and while copying back.
    SnapshotBytes,
    SnapshotUs,
    FaultsPrep,
    FaultsBack,
    /// Pages marked changed because a write landed on another mapping of
    /// them.
    AliasMarks,
    /// Time in the guard handler; protection changes making pages read-only
    /// (calls, pages) and giving write access back (pages).
    HandlerUs,
    ProtectCalls,
    ProtectPages,
    OpenPages,
    /// Tracked pages written (distinct, per frame), and of those the ones
    /// written the frame before too.
    WrittenPages,
    WrittenAgain,
    /// In change checks: time asking the runtime for other mappings, and
    /// waiting for the guard lock.
    AliasUs,
    GuardWaitUs,
    /// Preparing submissions: refresh batches done (copies and change
    /// checks); time in each kind of step (a step that flushes the batch
    /// counts that too); texture uploads for heaps; state preludes.
    FlushUs,
    StepRefreshUs,
    StepCopyUs,
    StepWorkUs,
    StepGpuWriteUs,
    StepTextureUs,
    StepHeapUs,
    StepMemoryUs,
    UploadsUs,
    PreludeUs,
    /// Copying back: bytes of copies compared with their snapshots, and
    /// the time.
    CompareBytes,
    CompareUs,
    /// Copying back pages shaders marked as written through views: pages
    /// compared, bytes written back, the time; pages that kept the title's
    /// bytes (it wrote them, their bytes from before unknown); pages whose
    /// bytes the title's first write saved.
    MarkedPages,
    MarkedBytes,
    MarkedUs,
    MarkedKept,
    SavedPages,
    /// Preparing submissions: descriptors the title copied into its heaps
    /// as bytes, made on the host first.
    SyncHeapsUs,
    /// Of those: heap slots looked at (every slot of each page written).
    SyncSlots,
    /// Time in copies redone piece by piece after meeting an unmapped page.
    FallbackUs,
    /// Title threads writing a view into a shader-visible heap: time
    /// waiting for the heaps' lock (held by heap syncs and other writers).
    MirrorWaitUs,
    /// Title command list recording calls (`list::with_state`) and summed ns.
    RecordCalls,
    RecordNs,
}
const COUNTERS: usize = 63;
static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

pub(crate) fn add(c: C, n: u64) {
    COUNT[c as usize].fetch_add(n, Relaxed);
}

/// Per-operation breakdown of command-list recording calls (`recording_ops:` line).
#[repr(usize)]
#[derive(Clone, Copy)]
pub(crate) enum RecordOp {
    Pipeline = 0,
    RootTable = 1,
    RootConst = 2,
    RootView = 3,
    Draw = 4,
    DrawIndexed = 5,
    Dispatch = 6,
    DispatchMesh = 7,
    Indirect = 8,
    Targets = 9,
    VbIb = 10,
    State = 11,
    ClearUav = 12,
    Barrier = 13,
    ClearRtvDsv = 14,
    Copy = 15,
}
const RECORD_OPS: usize = 16;
const RECORD_OP_NAMES: [&str; RECORD_OPS] = [
    "Pipeline",
    "RootTable",
    "RootConst",
    "RootView",
    "Draw",
    "DrawIndexed",
    "Dispatch",
    "DispatchMesh",
    "Indirect",
    "Targets",
    "VbIb",
    "State",
    "ClearUav",
    "Barrier",
    "ClearRtvDsv",
    "Copy",
];
static RECORD_OP_CALLS: [AtomicU64; RECORD_OPS] = [const { AtomicU64::new(0) }; RECORD_OPS];
static RECORD_OP_NS: [AtomicU64; RECORD_OPS] = [const { AtomicU64::new(0) }; RECORD_OPS];
static RECORD_OP_MAX_NS: [AtomicU64; RECORD_OPS] = [const { AtomicU64::new(0) }; RECORD_OPS];
/// Per-op call-duration histogram buckets:
/// `[0]` <1us, `[1]` 1-10us, `[2]` 10-50us, `[3]` 50-200us, `[4]` >=200us.
const REC_HIST_BUCKETS: usize = 5;
static RECORD_OP_HIST: [[AtomicU64; REC_HIST_BUCKETS]; RECORD_OPS] =
    [const { [const { AtomicU64::new(0) }; REC_HIST_BUCKETS] }; RECORD_OPS];

#[inline]
fn hist_bucket(ns: u64) -> usize {
    if ns < 1_000 {
        0
    } else if ns < 10_000 {
        1
    } else if ns < 50_000 {
        2
    } else if ns < 200_000 {
        3
    } else {
        4
    }
}

/// Notes one command-list recording call of kind `op` that began at `started`.
pub(crate) fn recorded_op(op: RecordOp, started: std::time::Instant) {
    let ns = started.elapsed().as_nanos() as u64;
    add(C::RecordCalls, 1);
    add(C::RecordNs, ns);
    let idx = op as usize;
    RECORD_OP_CALLS[idx].fetch_add(1, Relaxed);
    RECORD_OP_NS[idx].fetch_add(ns, Relaxed);
    RECORD_OP_MAX_NS[idx].fetch_max(ns, Relaxed);
    RECORD_OP_HIST[idx][hist_bucket(ns)].fetch_add(1, Relaxed);
}

/// Takes `(calls, nanoseconds)` of command-list recording since the last call.
pub(crate) fn take_recording() -> (u64, u64) {
    (
        COUNT[C::RecordCalls as usize].swap(0, Relaxed),
        COUNT[C::RecordNs as usize].swap(0, Relaxed),
    )
}

/// Detailed per-op recording statistics including latency histogram buckets
/// (`<1us`, `1-10us`, `10-50us`, `50-200us`, `>=200us`) and max call latency.
pub(crate) struct RecordOpStat {
    pub(crate) name: &'static str,
    pub(crate) calls: u64,
    pub(crate) ns: u64,
    pub(crate) max_ns: u64,
    pub(crate) hist: [u64; REC_HIST_BUCKETS],
}

/// Takes non-zero recording ops since the last call, sorted by descending total time.
pub(crate) fn take_recording_ops() -> Vec<RecordOpStat> {
    let mut out = Vec::with_capacity(RECORD_OPS);
    for i in 0..RECORD_OPS {
        let calls = RECORD_OP_CALLS[i].swap(0, Relaxed);
        let ns = RECORD_OP_NS[i].swap(0, Relaxed);
        let max_ns = RECORD_OP_MAX_NS[i].swap(0, Relaxed);
        let hist = std::array::from_fn(|b| RECORD_OP_HIST[i][b].swap(0, Relaxed));
        if calls > 0 {
            out.push(RecordOpStat {
                name: RECORD_OP_NAMES[i],
                calls,
                ns,
                max_ns,
                hist,
            });
        }
    }
    out.sort_by(|a, b| b.ns.cmp(&a.ns));
    out
}

/// Per-step CPU breakdown of `submit_busy` (`submit_ops:` 5 s log line & overlay).
#[repr(usize)]
#[derive(Clone, Copy)]
pub(crate) enum SubmitStep {
    SyncHeaps = 0,
    LateCheck = 1,
    SettleCopyBack = 2,
    Housekeep = 3,
    Uploads = 4,
    DeferredBuild = 5,
    BatchFlush = 6,
    Prelude = 7,
    D3dSubmit = 8,
}
const SUBMIT_STEPS: usize = 9;
const SUBMIT_STEP_NAMES: [&str; SUBMIT_STEPS] = [
    "sync_heaps",
    "late_check",
    "settle_cb",
    "housekeep",
    "uploads",
    "deferred",
    "batch_flush",
    "prelude",
    "d3d_submit",
];
static SUBMIT_STEP_CALLS: [AtomicU64; SUBMIT_STEPS] = [const { AtomicU64::new(0) }; SUBMIT_STEPS];
static SUBMIT_STEP_US: [AtomicU64; SUBMIT_STEPS] = [const { AtomicU64::new(0) }; SUBMIT_STEPS];

/// Records elapsed microseconds for one `submit_busy` sub-step.
#[inline]
pub(crate) fn submit_step(step: SubmitStep, started: std::time::Instant) {
    submit_step_us(step, started.elapsed().as_micros() as u64);
}

/// Records `us` microseconds directly for one `submit_busy` sub-step.
#[inline]
pub(crate) fn submit_step_us(step: SubmitStep, us: u64) {
    let idx = step as usize;
    SUBMIT_STEP_CALLS[idx].fetch_add(1, Relaxed);
    SUBMIT_STEP_US[idx].fetch_add(us, Relaxed);
}

/// Current cumulative `BatchFlush` microseconds (monotonic counter used to
/// subtract mid-`run_deferred` flushes from `DeferredBuild` so steps do not double-count).
#[inline]
pub(crate) fn batch_flush_us_now() -> u64 {
    SUBMIT_STEP_US[SubmitStep::BatchFlush as usize].load(Relaxed)
}

/// Takes `(name, calls, us)` for all `submit_busy` steps since the last call,
/// preserving a stable index order `[sync_heaps, late_check, settle_cb, housekeep,
/// uploads, deferred, batch_flush, prelude, d3d_submit]`.
pub(crate) fn take_submit_steps() -> [(&'static str, u64, u64); SUBMIT_STEPS] {
    std::array::from_fn(|i| {
        (
            SUBMIT_STEP_NAMES[i],
            SUBMIT_STEP_CALLS[i].swap(0, Relaxed),
            SUBMIT_STEP_US[i].swap(0, Relaxed),
        )
    })
}

/// Task J: per-step kernel cost counters (`submit_kern:` 5 s log line).
/// Buckets `0..9` = `SubmitStep`, `9` = `heaps_bg` (`"victory-heaps"`), `10` = `title_other`.
pub(crate) const KERN_HEAPS_BG: u8 = 9;
pub(crate) const KERN_OTHER: u8 = 10;
const KERN_BUCKETS: usize = 11;
const KERN_BUCKET_NAMES: [&str; KERN_BUCKETS] = [
    "sync_heaps",
    "late_check",
    "settle_cb",
    "housekeep",
    "uploads",
    "deferred",
    "batch_flush",
    "prelude",
    "d3d_submit",
    "heaps_bg",
    "title_other",
];
static KERN_VP_CALLS: [AtomicU64; KERN_BUCKETS] = [const { AtomicU64::new(0) }; KERN_BUCKETS];
static KERN_VP_US: [AtomicU64; KERN_BUCKETS] = [const { AtomicU64::new(0) }; KERN_BUCKETS];
static KERN_GW_US: [AtomicU64; KERN_BUCKETS] = [const { AtomicU64::new(0) }; KERN_BUCKETS];
static KERN_FAULTS: [AtomicU64; KERN_BUCKETS] = [const { AtomicU64::new(0) }; KERN_BUCKETS];
/// Monotonic cumulative counters per bucket so individual slow-call loggers can take exact deltas.
static KERN_VP_MONO: [AtomicU64; KERN_BUCKETS] = [const { AtomicU64::new(0) }; KERN_BUCKETS];
static KERN_GW_MONO: [AtomicU64; KERN_BUCKETS] = [const { AtomicU64::new(0) }; KERN_BUCKETS];
static KERN_FLT_FLUSH_MONO: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static STEP_TAG: std::cell::Cell<u8> = const { std::cell::Cell::new(KERN_OTHER) };
    static THREAD_VP_MONO: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[inline]
pub(crate) fn current_step_tag() -> u8 {
    STEP_TAG.with(|c| c.get())
}

#[inline]
pub(crate) fn current_step_name() -> &'static str {
    KERN_BUCKET_NAMES[(current_step_tag() as usize).min(KERN_BUCKETS - 1)]
}

#[inline]
pub(crate) fn current_step_vp_mono() -> u64 {
    THREAD_VP_MONO.with(|c| c.get())
}

/// RAII scope attributing `VirtualProtect` and `GUARDS` lock waits on the current
/// thread (and any `in_parallel_pooled` / `in_parallel_work` workers it dispatches)
/// to kernel-cost bucket `tag`.
pub(crate) struct StepScope {
    prev: u8,
}

impl StepScope {
    #[inline]
    pub(crate) fn enter(tag: u8) -> Self {
        let prev = STEP_TAG.with(|c| c.replace(tag.min(KERN_OTHER)));
        Self { prev }
    }
}

impl Drop for StepScope {
    #[inline]
    fn drop(&mut self) {
        STEP_TAG.with(|c| c.set(self.prev));
    }
}

#[inline]
pub(crate) fn note_step_vp(us: u64) {
    let idx = (current_step_tag() as usize).min(KERN_BUCKETS - 1);
    KERN_VP_CALLS[idx].fetch_add(1, Relaxed);
    KERN_VP_US[idx].fetch_add(us, Relaxed);
    KERN_VP_MONO[idx].fetch_add(1, Relaxed);
    THREAD_VP_MONO.with(|c| c.set(c.get().wrapping_add(1)));
}

#[inline]
pub(crate) fn note_step_guard_wait(us: u64) {
    if us == 0 {
        return;
    }
    let idx = (current_step_tag() as usize).min(KERN_BUCKETS - 1);
    KERN_GW_US[idx].fetch_add(us, Relaxed);
    KERN_GW_MONO[idx].fetch_add(us, Relaxed);
}

#[inline]
pub(crate) fn note_step_faults(tag: u8, delta: u64) {
    if delta == 0 {
        return;
    }
    let idx = (tag as usize).min(KERN_BUCKETS - 1);
    KERN_FAULTS[idx].fetch_add(delta, Relaxed);
    if idx == SubmitStep::BatchFlush as usize {
        KERN_FLT_FLUSH_MONO.fetch_add(delta, Relaxed);
    }
}

#[inline]
pub(crate) fn batch_flush_faults_now() -> u64 {
    KERN_FLT_FLUSH_MONO.load(Relaxed)
}

#[inline]
pub(crate) fn step_kern_mono(tag: u8) -> (u64, u64) {
    let idx = (tag as usize).min(KERN_BUCKETS - 1);
    (KERN_VP_MONO[idx].load(Relaxed), KERN_GW_MONO[idx].load(Relaxed))
}

pub(crate) struct StepKernStat {
    pub(crate) name: &'static str,
    pub(crate) vp_calls: u64,
    pub(crate) vp_us: u64,
    pub(crate) gw_us: u64,
    pub(crate) faults: u64,
}

pub(crate) fn take_submit_kern() -> Vec<StepKernStat> {
    let mut out = Vec::with_capacity(KERN_BUCKETS);
    for i in 0..KERN_BUCKETS {
        let vp_calls = KERN_VP_CALLS[i].swap(0, Relaxed);
        let vp_us = KERN_VP_US[i].swap(0, Relaxed);
        let gw_us = KERN_GW_US[i].swap(0, Relaxed);
        let faults = KERN_FAULTS[i].swap(0, Relaxed);
        if vp_calls > 0 || vp_us > 0 || gw_us > 0 || faults > 0 {
            out.push(StepKernStat {
                name: KERN_BUCKET_NAMES[i],
                vp_calls,
                vp_us,
                gw_us,
                faults,
            });
        }
    }
    out.sort_by(|a, b| (b.vp_us + b.gw_us).cmp(&(a.vp_us + a.gw_us)).then_with(|| b.faults.cmp(&a.faults)));
    out
}

/// Task J Q2: top 3 slowest `sync_heaps` calls (and `sync_heaps_for_submission` waits) per 5 s.
#[derive(Clone)]
pub(crate) struct SlowSync {
    pub(crate) us: u64,
    pub(crate) is_wait: bool,
    pub(crate) heaps: u32,
    pub(crate) dirty_pages: u64,
    pub(crate) changed_slots: u64,
    pub(crate) stale_slots: u64,
    pub(crate) take_us: u64,
    pub(crate) vp_calls: u64,
    pub(crate) gw_us: u64,
    pub(crate) faults: u64,
    pub(crate) top_heap_slots: u32,
    pub(crate) top_heap_dirty: u32,
}

static SLOW_SYNC: Mutex<Vec<SlowSync>> = Mutex::new(Vec::new());

pub(crate) fn note_slow_sync(entry: SlowSync) {
    if entry.us < 2_000 {
        return;
    }
    let mut g = SLOW_SYNC.lock().unwrap_or_else(|e| e.into_inner());
    let same_kind = |e: &SlowSync| e.is_wait == entry.is_wait;
    let count = g.iter().filter(|e| same_kind(e)).count();
    if count < 3 {
        g.push(entry);
    } else if let Some((min_i, min_e)) = g
        .iter()
        .enumerate()
        .filter(|(_, e)| same_kind(e))
        .min_by_key(|(_, e)| e.us)
        && entry.us > min_e.us
    {
        g[min_i] = entry;
    }
}

pub(crate) fn take_slow_sync() -> Vec<SlowSync> {
    let mut v = std::mem::take(&mut *SLOW_SYNC.lock().unwrap_or_else(|e| e.into_inner()));
    v.sort_by(|a, b| a.is_wait.cmp(&b.is_wait).then_with(|| b.us.cmp(&a.us)));
    v
}

/// Task J Q2: top 3 slowest `Batch::flush` calls per 5 s with full inputs.
#[derive(Clone)]
pub(crate) struct SlowFlush {
    pub(crate) us: u64,
    pub(crate) items: u32,
    pub(crate) span_bytes: u64,
    pub(crate) copied_bytes: u64,
    pub(crate) threads: u32,
    pub(crate) vp_calls: u64,
    pub(crate) gw_us: u64,
    pub(crate) faults: u64,
    pub(crate) top_addr: usize,
    pub(crate) top_span: usize,
    pub(crate) top_copied: usize,
    pub(crate) top_us: u64,
}

static SLOW_FLUSH: Mutex<Vec<SlowFlush>> = Mutex::new(Vec::new());

pub(crate) fn note_slow_flush(entry: SlowFlush) {
    if entry.us < 2_000 {
        return;
    }
    let mut g = SLOW_FLUSH.lock().unwrap_or_else(|e| e.into_inner());
    if g.len() < 3 {
        g.push(entry);
    } else if let Some((min_i, min_e)) = g.iter().enumerate().min_by_key(|(_, e)| e.us)
        && entry.us > min_e.us
    {
        g[min_i] = entry;
    }
}

pub(crate) fn take_slow_flush() -> Vec<SlowFlush> {
    let mut v = std::mem::take(&mut *SLOW_FLUSH.lock().unwrap_or_else(|e| e.into_inner()));
    v.sort_by(|a, b| b.us.cmp(&a.us));
    v
}

/// Task H: sub-breakdown of `RecordOp::State` (`state_ops:` 5 s log line).
#[repr(usize)]
#[derive(Clone, Copy)]
pub(crate) enum StateSub {
    Topology = 0,
    Viewports = 1,
    Scissors = 2,
    BlendFactor = 3,
    StencilRef = 4,
    Heaps = 5,
    FlushMesh = 6,
}
const STATE_SUBS: usize = 7;
const STATE_SUB_NAMES: [&str; STATE_SUBS] = [
    "topology",
    "viewports",
    "scissors",
    "blend",
    "stencil",
    "heaps",
    "flush_mesh",
];
static STATE_SUB_CALLS: [AtomicU64; STATE_SUBS] = [const { AtomicU64::new(0) }; STATE_SUBS];
static STATE_SUB_NS: [AtomicU64; STATE_SUBS] = [const { AtomicU64::new(0) }; STATE_SUBS];
static STATE_SUB_MAX_NS: [AtomicU64; STATE_SUBS] = [const { AtomicU64::new(0) }; STATE_SUBS];

#[inline]
pub(crate) fn state_sub_ns(sub: StateSub, ns: u64) {
    let idx = sub as usize;
    STATE_SUB_CALLS[idx].fetch_add(1, Relaxed);
    STATE_SUB_NS[idx].fetch_add(ns, Relaxed);
    STATE_SUB_MAX_NS[idx].fetch_max(ns, Relaxed);
}

pub(crate) fn take_state_subs() -> Vec<(&'static str, u64, u64, u64)> {
    let mut out = Vec::with_capacity(STATE_SUBS);
    for i in 0..STATE_SUBS {
        let calls = STATE_SUB_CALLS[i].swap(0, Relaxed);
        let ns = STATE_SUB_NS[i].swap(0, Relaxed);
        let max_ns = STATE_SUB_MAX_NS[i].swap(0, Relaxed);
        if calls > 0 {
            out.push((STATE_SUB_NAMES[i], calls, ns, max_ns));
        }
    }
    out.sort_by(|a, b| b.2.cmp(&a.2));
    out
}

/// Task H: sub-breakdown of `RecordOp::DrawIndexed` (`di_ops:` 5 s log line).
#[repr(usize)]
#[derive(Clone, Copy)]
pub(crate) enum DiSub {
    FlushMesh = 0,
    Prepare = 1,
    D3dDraw = 2,
}
const DI_SUBS: usize = 3;
const DI_SUB_NAMES: [&str; DI_SUBS] = ["flush_mesh", "prepare", "d3d_draw"];
static DI_SUB_CALLS: [AtomicU64; DI_SUBS] = [const { AtomicU64::new(0) }; DI_SUBS];
static DI_SUB_NS: [AtomicU64; DI_SUBS] = [const { AtomicU64::new(0) }; DI_SUBS];
static DI_SUB_MAX_NS: [AtomicU64; DI_SUBS] = [const { AtomicU64::new(0) }; DI_SUBS];

#[inline]
pub(crate) fn di_sub_ns(sub: DiSub, ns: u64) {
    let idx = sub as usize;
    DI_SUB_CALLS[idx].fetch_add(1, Relaxed);
    DI_SUB_NS[idx].fetch_add(ns, Relaxed);
    DI_SUB_MAX_NS[idx].fetch_max(ns, Relaxed);
}

pub(crate) fn take_di_subs() -> [(&'static str, u64, u64, u64); DI_SUBS] {
    std::array::from_fn(|i| {
        (
            DI_SUB_NAMES[i],
            DI_SUB_CALLS[i].swap(0, Relaxed),
            DI_SUB_NS[i].swap(0, Relaxed),
            DI_SUB_MAX_NS[i].swap(0, Relaxed),
        )
    })
}

/// Task H: top spikes (>2 ms) inside `State` / `DrawIndexed` calls per 5 s.
#[derive(Clone)]
pub(crate) struct RecSpike {
    pub(crate) label: &'static str,
    pub(crate) total_us: u64,
    pub(crate) flush_us: u64,
    pub(crate) batch_len: usize,
}

static REC_SPIKES: Mutex<Vec<RecSpike>> = Mutex::new(Vec::new());

pub(crate) fn note_rec_spike(label: &'static str, total_us: u64, flush_us: u64, batch_len: usize) {
    if total_us < 2_000 {
        return;
    }
    let mut g = REC_SPIKES.lock().unwrap_or_else(|e| e.into_inner());
    if g.len() < 8 {
        g.push(RecSpike { label, total_us, flush_us, batch_len });
    } else if let Some((min_i, min_s)) = g.iter().enumerate().min_by_key(|(_, s)| s.total_us)
        && total_us > min_s.total_us
    {
        g[min_i] = RecSpike { label, total_us, flush_us, batch_len };
    }
}

pub(crate) fn take_rec_spikes() -> Vec<RecSpike> {
    let mut v = std::mem::take(&mut *REC_SPIKES.lock().unwrap_or_else(|e| e.into_inner()));
    v.sort_by(|a, b| b.total_us.cmp(&a.total_us));
    v
}

/// Task H: sub-breakdown of `sync_heaps` (`sync_ops:` 5 s log line).
#[repr(usize)]
#[derive(Clone, Copy)]
pub(crate) enum SyncSub {
    TakePages = 0,
    Avx2Scan = 1,
    MirrorStale = 2,
}
const SYNC_SUBS: usize = 3;
const SYNC_SUB_NAMES: [&str; SYNC_SUBS] = ["take_pages", "avx2_scan", "mirror_stale"];
static SYNC_SUB_US: [AtomicU64; SYNC_SUBS] = [const { AtomicU64::new(0) }; SYNC_SUBS];
static SYNC_SUB_AUX: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3]; // [empty_rounds, dirty_pages, stale_slots]

#[inline]
pub(crate) fn sync_sub_us(sub: SyncSub, us: u64) {
    SYNC_SUB_US[sub as usize].fetch_add(us, Relaxed);
}

#[inline]
pub(crate) fn sync_sub_counts(empty_round: bool, dirty_pages: u64, stale_slots: u64) {
    if empty_round {
        SYNC_SUB_AUX[0].fetch_add(1, Relaxed);
    }
    if dirty_pages > 0 {
        SYNC_SUB_AUX[1].fetch_add(dirty_pages, Relaxed);
    }
    if stale_slots > 0 {
        SYNC_SUB_AUX[2].fetch_add(stale_slots, Relaxed);
    }
}

pub(crate) fn take_sync_subs() -> ([(&'static str, u64); SYNC_SUBS], [u64; 3]) {
    (
        std::array::from_fn(|i| (SYNC_SUB_NAMES[i], SYNC_SUB_US[i].swap(0, Relaxed))),
        std::array::from_fn(|i| SYNC_SUB_AUX[i].swap(0, Relaxed)),
    )
}

/// Task I: async submit worker idle-wait time (waiting for recording threads /
/// title queues to deliver a ready piece) and wake counts by reason.
static ASYNC_IDLE_US: AtomicU64 = AtomicU64::new(0);
static ASYNC_IDLE_CALLS: AtomicU64 = AtomicU64::new(0);
/// `[0]` Submission, `[1]` Signal, `[2]` Wait, `[3]` Fence, `[4]` Present, `[5]` Timer.
static ASYNC_WAKES: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

#[inline]
pub(crate) fn note_async_idle(us: u64, why_idx: usize) {
    ASYNC_IDLE_US.fetch_add(us, Relaxed);
    ASYNC_IDLE_CALLS.fetch_add(1, Relaxed);
    ASYNC_WAKES[why_idx.min(5)].fetch_add(1, Relaxed);
}

pub(crate) fn take_async_idle() -> (u64, u64, [u64; 6]) {
    (
        ASYNC_IDLE_US.swap(0, Relaxed),
        ASYNC_IDLE_CALLS.swap(0, Relaxed),
        std::array::from_fn(|i| ASYNC_WAKES[i].swap(0, Relaxed)),
    )
}

/// Task I: sub-step breakdown of `flush_mesh_batch_merged` (`flush_mesh_ops:` line).
#[repr(usize)]
#[derive(Clone, Copy)]
pub(crate) enum FlushMeshStep {
    Sort = 0,
    BuildRuns = 1,
    Scratch = 2,
    P1Meta = 3,
    P2Bind = 4,
    P2UserData = 5,
    P2Exec = 6,
    P3Prep = 7,
    P3UserData = 8,
    P3Exec = 9,
    Barriers = 10,
}
const FLUSH_MESH_STEPS: usize = 11;
const FLUSH_MESH_NAMES: [&str; FLUSH_MESH_STEPS] = [
    "sort",
    "build_runs",
    "scratch",
    "p1_meta",
    "p2_bind",
    "p2_ud",
    "p2_exec",
    "p3_prep",
    "p3_ud",
    "p3_exec",
    "barriers",
];
static FM_NS: [AtomicU64; FLUSH_MESH_STEPS] = [const { AtomicU64::new(0) }; FLUSH_MESH_STEPS];
static FM_CALLS: [AtomicU64; FLUSH_MESH_STEPS] = [const { AtomicU64::new(0) }; FLUSH_MESH_STEPS];
/// `[0]` flushes, `[1]` total items, `[2]` total runs, `[3]` ud resolves, `[4]` ud reused.
static FM_AUX: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

#[inline]
pub(crate) fn flush_mesh_step(step: FlushMeshStep, started: std::time::Instant) {
    let idx = step as usize;
    FM_CALLS[idx].fetch_add(1, Relaxed);
    FM_NS[idx].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
}

#[inline]
pub(crate) fn flush_mesh_step_ns(step: FlushMeshStep, ns: u64) {
    let idx = step as usize;
    FM_CALLS[idx].fetch_add(1, Relaxed);
    FM_NS[idx].fetch_add(ns, Relaxed);
}

#[inline]
pub(crate) fn flush_mesh_aux(idx: usize, delta: u64) {
    FM_AUX[idx].fetch_add(delta, Relaxed);
}

pub(crate) fn take_flush_mesh_ops() -> (Vec<(&'static str, u64, u64)>, [u64; 5]) {
    let mut out = Vec::with_capacity(FLUSH_MESH_STEPS);
    for i in 0..FLUSH_MESH_STEPS {
        let calls = FM_CALLS[i].swap(0, Relaxed);
        let ns = FM_NS[i].swap(0, Relaxed);
        if calls > 0 || ns > 0 {
            out.push((FLUSH_MESH_NAMES[i], calls, ns));
        }
    }
    out.sort_by(|a, b| b.2.cmp(&a.2));
    let aux = std::array::from_fn(|i| FM_AUX[i].swap(0, Relaxed));
    (out, aux)
}

/// Task I: classification + sub-timing of `mirror_stale` (`for_draw = false`) slots.
/// Kinds: `[0]` non_tag, `[1]` dead_gen, `[2]` placed_later, `[3]` placed_made,
/// `[4]` tex, `[5]` buf_const, `[6]` buf_other, `[7]` same_key_dup, `[8]` same_slot_prev_frame.
const STALE_KINDS: usize = 9;
static STALE_KIND_COUNTS: [AtomicU64; STALE_KINDS] = [const { AtomicU64::new(0) }; STALE_KINDS];
/// Sub-steps of `mirror_ex(for_draw=false)` in ns:
/// `[0]` view_at, `[1]` has_placed, `[2]` prepare, `[3]` make, `[4]` viewed, `[5]` keep.
const STALE_SUBS: usize = 6;
static STALE_SUB_NS: [AtomicU64; STALE_SUBS] = [const { AtomicU64::new(0) }; STALE_SUBS];

#[inline]
pub(crate) fn note_stale_kind(kind: usize, n: u64) {
    STALE_KIND_COUNTS[kind.min(STALE_KINDS - 1)].fetch_add(n, Relaxed);
}

#[inline]
pub(crate) fn add_stale_sub_ns(sub: usize, ns: u64) {
    STALE_SUB_NS[sub.min(STALE_SUBS - 1)].fetch_add(ns, Relaxed);
}

pub(crate) fn take_stale_diag() -> ([u64; STALE_KINDS], [u64; STALE_SUBS]) {
    (
        std::array::from_fn(|i| STALE_KIND_COUNTS[i].swap(0, Relaxed)),
        std::array::from_fn(|i| STALE_SUB_NS[i].swap(0, Relaxed)),
    )
}

/// Sub-step timing breakdown for indirect/draw recording (`indirect_ops:` line).
#[repr(usize)]
#[derive(Clone, Copy)]
pub(crate) enum IndirectStep {
    Setup = 0,
    Clamp = 1,
    MeshScratch = 2,
    BatchP1 = 3,
    BatchP2Bind = 4,
    BatchP2Exec = 5,
    BatchP3Prep = 6,
    BatchP3Exec = 7,
    TablesFast = 8,
    ReadableSlow = 9,
    MirrorSlow = 10,
    OtherBind = 11,
    OtherExec = 12,
}
const INDIRECT_STEPS: usize = 13;
const INDIRECT_STEP_NAMES: [&str; INDIRECT_STEPS] = [
    "setup",
    "clamp",
    "mesh_scratch",
    "batch_p1",
    "batch_p2_bind",
    "batch_p2_exec",
    "batch_p3_prep",
    "batch_p3_exec",
    "tables_fast",
    "readable_slow",
    "mirror_slow",
    "other_bind",
    "other_exec",
];
static INDIRECT_STEP_CALLS: [AtomicU64; INDIRECT_STEPS] = [const { AtomicU64::new(0) }; INDIRECT_STEPS];
static INDIRECT_STEP_NS: [AtomicU64; INDIRECT_STEPS] = [const { AtomicU64::new(0) }; INDIRECT_STEPS];

/// Adds one sub-step timing sample (`indirect_ops:` line).
#[inline]
pub(crate) fn indirect_step(step: IndirectStep, started: std::time::Instant) {
    let idx = step as usize;
    INDIRECT_STEP_CALLS[idx].fetch_add(1, Relaxed);
    INDIRECT_STEP_NS[idx].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
}

/// Adds `calls` and `ns` directly to an indirect sub-step counter.
#[inline]
pub(crate) fn indirect_step_add(step: IndirectStep, calls: u64, ns: u64) {
    let idx = step as usize;
    INDIRECT_STEP_CALLS[idx].fetch_add(calls, Relaxed);
    INDIRECT_STEP_NS[idx].fetch_add(ns, Relaxed);
}

/// Takes non-zero `(name, calls, ns)` indirect sub-steps since the last call,
/// sorted by descending total time.
pub(crate) fn take_indirect_steps() -> Vec<(&'static str, u64, u64)> {
    let mut out = Vec::with_capacity(INDIRECT_STEPS);
    for i in 0..INDIRECT_STEPS {
        let calls = INDIRECT_STEP_CALLS[i].swap(0, Relaxed);
        let ns = INDIRECT_STEP_NS[i].swap(0, Relaxed);
        if calls > 0 {
            out.push((INDIRECT_STEP_NAMES[i], calls, ns));
        }
    }
    out.sort_by(|a, b| b.2.cmp(&a.2));
    out
}

/// How copies run: 0 guarded (as always), 1 plain, 2 not at all.
pub(crate) fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_COPY_MODE").as_deref() {
        Ok("plain") => 1,
        Ok("none") => 2,
        _ => 0,
    })
}

/// Per source range (start, length): copies, bytes, microseconds, memory type.
type Ranges = HashMap<(usize, usize), (u64, u64, u64, u32)>;
static RANGES: Mutex<Option<Ranges>> = Mutex::new(None);

/// A refresh of `[src, src + len)` copied `copied` bytes (memory type `kind`) in `us`.
pub(crate) fn range(src: usize, len: usize, copied: usize, us: u64, kind: u32) {
    let mut map = RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let e = map
        .get_or_insert_with(HashMap::new)
        .entry((src, len))
        .or_insert((0, 0, 0, kind));
    e.0 += 1;
    e.1 += copied as u64;
    e.2 += us;
}

/// Snapshot bytes per host copy (its title start and length).
static SNAPSHOTS: Mutex<Option<HashMap<(u64, u64), u64>>> = Mutex::new(None);

/// A snapshot of `bytes` of the copy of `[start, start + len)`.
pub(crate) fn snapshot(start: u64, len: u64, bytes: u64) {
    *SNAPSHOTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .entry((start, len))
        .or_default() += bytes;
}

/// Our process's working set, bytes.
fn working_set() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.WorkingSetSize as u64
}

/// Our process's hard page faults so far (read from disk or the page
/// file), from the system's process list: `HardFaultCount` at +0x10 of
/// each entry, the process id at +0x50.
fn hard_faults() -> u64 {
    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn NtQuerySystemInformation(class: u32, info: *mut u8, len: u32, ret: *mut u32) -> i32;
    }
    const PROCESSES: u32 = 5;
    let id = std::process::id() as usize;
    let mut buf = vec![0u8; 4 << 20];
    let mut ret = 0;
    // SAFETY: a buffer of that length.
    if unsafe { NtQuerySystemInformation(PROCESSES, buf.as_mut_ptr(), buf.len() as u32, &mut ret) } < 0 {
        return 0;
    }
    let mut at = 0usize;
    loop {
        let entry = &buf[at..];
        let next = u32::from_le_bytes(entry[0..4].try_into().unwrap_or_default()) as usize;
        let pid = usize::from_le_bytes(entry[0x50..0x58].try_into().unwrap_or_default());
        if pid == id {
            return u64::from(u32::from_le_bytes(entry[0x10..0x14].try_into().unwrap_or_default()));
        }
        if next == 0 || at + next + 0x58 > buf.len() {
            return 0;
        }
        at += next;
    }
}

pub(crate) fn page_faults() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    u64::from(c.PageFaultCount)
}

/// Logs the counters per frame over `frames` frames, and the ranges that
/// took most bytes.
pub(crate) fn log(frames: f64) {
    static FAULTS: AtomicU64 = AtomicU64::new(0);
    let faults = page_faults();
    let faults = faults - FAULTS.swap(faults, Relaxed).min(faults);
    let c: Vec<f64> = COUNT
        .iter()
        .map(|a| a.swap(0, Relaxed) as f64 / frames)
        .collect();
    let mb = |v: f64| v / 1e6;
    let ms = |v: f64| v / 1e3;
    tracing::info!(
        "copies per frame: {:.1} submissions; {:.0} title copies {:.1} MB; {:.0} refreshes {:.1} MB, \
         {:.0} skipped {:.1} MB; {:.0} runs {:.1} ms; {:.0} queries {:.2} ms, moves {:.2} ms, \
         {:.2} MB unmapped; {:.0} page faults; {:.0} watches {:.2} ms, {:.1} MB checked, {:.1} MB \
         unchanged; {:.1} fallbacks ({:.1} ms); {:.0} guard faults; textures {:.1} MB watched and \
         changed, {:.1} MB hashed, {:.1} MB of them changed; watch time: kernel {:.1} ms, view queries {:.1} ms, protecting {:.1} ms; copied whole (not tracked) {:.1} MB in {:.1} ms; snapshots {:.1} MB in {:.1} ms; page faults {:.0} preparing, {:.0} copying back; {:.0} tracked pages marked through another mapping; \
         guards: {:.2} ms in the handler, {:.0} protect calls for {:.0} pages, {:.0} pages opened; \
         {:.0} tracked pages written ({:.0} of them the frame before too); change checks: {:.1} ms \
         asking for other mappings, {:.1} ms waiting for the guard lock; preparing: {:.1} ms in \
         refresh batches, steps (each with the batch it flushes): refresh {:.1} ms, copy {:.1} ms, \
         work {:.1} ms, GPU writes {:.1} ms, textures {:.1} ms, heaps {:.1} ms, title memory {:.1} ms; \
         heap texture uploads {:.1} ms, state preludes {:.1} ms, heap slots the title copied {:.1} ms ({:.0} slots), title threads waiting to write views {:.1} ms; copying back compared {:.1} MB          in {:.1} ms; marked pages: {:.0} compared, {:.1} MB written back in {:.1} ms, {:.0} kept the title's, {:.0} saved; working set {:.0} MB, \
         {:.0} hard faults",
        c[C::Submissions as usize],
        c[C::Copies as usize],
        mb(c[C::CopyBytes as usize]),
        c[C::Refreshes as usize],
        mb(c[C::RefreshBytes as usize]),
        c[C::Skipped as usize],
        mb(c[C::SkippedBytes as usize]),
        c[C::Runs as usize],
        ms(c[C::RunUs as usize]),
        c[C::Queries as usize],
        ms(c[C::QueryUs as usize]),
        ms(c[C::MoveUs as usize]),
        mb(c[C::Unmapped as usize]),
        faults as f64 / frames,
        c[C::Watches as usize],
        ms(c[C::WatchUs as usize]),
        mb(c[C::Checked as usize]),
        mb(c[C::Unchanged as usize]),
        c[C::Fallbacks as usize],
        ms(c[C::FallbackUs as usize]),
        c[C::GuardFaults as usize],
        mb(c[C::TexWatched as usize]),
        mb(c[C::TexHashed as usize]),
        mb(c[C::TexChanged as usize]),
        ms(c[C::KernelUs as usize]),
        ms(c[C::ViewQueryUs as usize]),
        ms(c[C::ProtectUs as usize]),
        mb(c[C::WholeBytes as usize]),
        ms(c[C::WholeUs as usize]),
        mb(c[C::SnapshotBytes as usize]),
        ms(c[C::SnapshotUs as usize]),
        c[C::FaultsPrep as usize],
        c[C::FaultsBack as usize],
        c[C::AliasMarks as usize],
        ms(c[C::HandlerUs as usize]),
        c[C::ProtectCalls as usize],
        c[C::ProtectPages as usize],
        c[C::OpenPages as usize],
        c[C::WrittenPages as usize],
        c[C::WrittenAgain as usize],
        ms(c[C::AliasUs as usize]),
        ms(c[C::GuardWaitUs as usize]),
        ms(c[C::FlushUs as usize]),
        ms(c[C::StepRefreshUs as usize]),
        ms(c[C::StepCopyUs as usize]),
        ms(c[C::StepWorkUs as usize]),
        ms(c[C::StepGpuWriteUs as usize]),
        ms(c[C::StepTextureUs as usize]),
        ms(c[C::StepHeapUs as usize]),
        ms(c[C::StepMemoryUs as usize]),
        ms(c[C::UploadsUs as usize]),
        ms(c[C::PreludeUs as usize]),
        ms(c[C::SyncHeapsUs as usize]),
        c[C::SyncSlots as usize],
        ms(c[C::MirrorWaitUs as usize]),
        mb(c[C::CompareBytes as usize]),
        ms(c[C::CompareUs as usize]),
        c[C::MarkedPages as usize],
        mb(c[C::MarkedBytes as usize]),
        ms(c[C::MarkedUs as usize]),
        c[C::MarkedKept as usize],
        c[C::SavedPages as usize],
        working_set() as f64 / 1e6,
        {
            static HARD: AtomicU64 = AtomicU64::new(0);
            let hard = hard_faults();
            (hard - HARD.swap(hard, Relaxed).min(hard)) as f64 / frames
        },
    );
    let held: Vec<String> = crate::watch::held_times()
        .iter()
        .map(|(line, total, longest)| format!("watch.rs:{line} {:.1} ms (longest {longest:.1})", total / frames))
        .collect();
    tracing::info!("  guard lock held per frame: {}", held.join(", "));
    let mut snapshots: Vec<((u64, u64), u64)> =
        SNAPSHOTS.lock().unwrap_or_else(|e| e.into_inner()).take().into_iter().flatten().collect();
    snapshots.sort_by_key(|&(_, bytes)| std::cmp::Reverse(bytes));
    let snapshots: Vec<String> = snapshots
        .iter()
        .take(6)
        .map(|((start, len), bytes)| format!("{start:#x}+{len:#x} {:.1} MB", *bytes as f64 / 1e6 / frames))
        .collect();
    tracing::info!("  snapshots per frame by copy: {}", snapshots.join(", "));
    let ranges = RANGES.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut ranges: Vec<_> = ranges.into_iter().flatten().collect();
    ranges.sort_by_key(|&(_, (_, _, us, _))| std::cmp::Reverse(us));
    for ((src, len), (n, bytes, us, _)) in ranges.into_iter().take(15) {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        unsafe { VirtualQuery(src as *const _, &mut info, size_of_val(&info)) };
        let kind = info.Type;
        tracing::info!(
            "  copied from {src:#x}+{len:#x} (memory {kind:#x}): {:.1}x/frame, {:.2} MB copied/frame, {:.2} ms/frame",
            n as f64 / frames,
            bytes as f64 / 1e6 / frames,
            us as f64 / 1e3 / frames
        );
    }
}

/// Whether the address space is walked for the memory map line
/// ([`log_memory_map`]). On by default (this module is in diagnostics
/// builds only); `VICTORY_MEMORY_MAP=0` leaves the walk out.
/// Ported from avatarmanz/VIctory-7900XTX copystat.rs.
fn memory_map() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MEMORY_MAP").is_none_or(|v| v != "0"))
}

/// Triggers an asynchronous VirtualQuery walk on the 2nd video-memory line
/// and every 6th line after (~30 s cadence) so growing memory regions are
/// named without stalling submissions.
pub(crate) fn maybe_log_memory_map() {
    static LINES: AtomicU64 = AtomicU64::new(0);
    static WALKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let n = LINES.fetch_add(1, Relaxed);
    if memory_map() && (n == 1 || n % 6 == 5) && !WALKING.swap(true, Relaxed) {
        let walk = std::thread::Builder::new().name("victory-memory-map".into()).spawn(|| {
            log_memory_map();
            WALKING.store(false, Relaxed);
        });
        if walk.is_err() {
            WALKING.store(false, Relaxed);
        }
    }
}

/// Asks which of the pages in `asked` (address, answer) are in physical
/// memory and adds the bytes each stands for (kind, bytes) to its kind.
fn in_memory(asked: &mut Vec<[usize; 2]>, stands: &mut Vec<(usize, u64)>, present: &mut [u64; 10]) {
    use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: our own process; `asked` holds that many entries of two
    // words each, as the call fills them in.
    let ok = unsafe {
        K32QueryWorkingSetEx(GetCurrentProcess(), asked.as_mut_ptr().cast(), (asked.len() * 16) as u32)
    } != 0;
    if ok {
        for (a, &(kind, bytes)) in asked.iter().zip(stands.iter()) {
            // Bit 0 of the answer: the page is in the process's memory.
            if a[1] & 1 != 0 {
                present[kind] += bytes;
            }
        }
    }
    asked.clear();
    stands.clear();
}

/// Logs what the process has committed by kind, from a walk of its address
/// space, and how much of each kind is in physical memory (one page in
/// sixteen is asked about), plus the 20 biggest private/write-combined size
/// groups. Ported from avatarmanz/VIctory-7900XTX copystat.rs.
fn log_memory_map() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_FREE, MEM_IMAGE, MEM_MAPPED, MEMORY_BASIC_INFORMATION, PAGE_WRITECOMBINE,
        VirtualQuery,
    };
    const KINDS: [&str; 10] = [
        "the title's heaps (private, console addresses)",
        "views of the title's pages (mapped, console addresses)",
        "the title's page pool (mapped, 1 GB and more)",
        "process heap segments (private, 15.8 MB each)",
        "windows of title memory and other 4 MiB allocations",
        "write-combined (buffers shared with the card)",
        "other private allocations of 1 MB and more",
        "other private allocations under 1 MB",
        "files and other mappings at host addresses",
        "programs and libraries",
    ];
    /// Console addresses lie below this.
    const HOST: usize = 1 << 40;
    /// One page asked about stands for this much.
    const STEP: usize = 64 << 10;
    let started = std::time::Instant::now();
    // Allocation, start, bytes, committed, type, protection.
    type Region = (usize, usize, usize, bool, u32, u32);
    let mut regions: Vec<Region> = Vec::new();
    let mut at = 0usize;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } == 0 {
            break;
        }
        if m.State != MEM_FREE {
            regions.push((
                m.AllocationBase as usize,
                m.BaseAddress as usize,
                m.RegionSize,
                m.State == MEM_COMMIT,
                m.Type,
                m.Protect,
            ));
        }
        let next = (m.BaseAddress as usize).saturating_add(m.RegionSize);
        if next <= at {
            break;
        }
        at = next;
    }
    // Each allocation's whole size, reserved parts included.
    let mut whole: HashMap<usize, usize> = HashMap::new();
    for r in &regions {
        *whole.entry(r.0).or_default() += r.2;
    }
    let kind = |r: &Region| -> usize {
        let size = whole.get(&r.0).copied().unwrap_or(0);
        let console = r.0 < HOST;
        if r.4 == MEM_IMAGE {
            9
        } else if r.4 == MEM_MAPPED {
            match (console, size >= 1 << 30) {
                (false, _) => 8,
                (true, true) => 2,
                (true, false) => 1,
            }
        } else if console {
            0
        } else if size == 0xfd_0000 {
            3
        } else if size == 4 << 20 {
            4
        } else if r.5 & PAGE_WRITECOMBINE != 0 {
            5
        } else if size >= 1 << 20 {
            6
        } else {
            7
        }
    };
    let mut committed = [0u64; 10];
    let mut present = [0u64; 10];
    let mut asked: Vec<[usize; 2]> = Vec::with_capacity(4096);
    let mut stands: Vec<(usize, u64)> = Vec::with_capacity(4096);
    for r in regions.iter().filter(|r| r.3) {
        let k = kind(r);
        committed[k] += r.2 as u64;
        let mut offset = 0;
        while offset < r.2 {
            asked.push([r.1 + offset, 0]);
            stands.push((k, STEP.min(r.2 - offset) as u64));
            if asked.len() == 4096 {
                in_memory(&mut asked, &mut stands, &mut present);
            }
            offset += STEP;
        }
    }
    if !asked.is_empty() {
        in_memory(&mut asked, &mut stands, &mut present);
    }
    let text: Vec<String> = (0..KINDS.len())
        .filter(|&k| committed[k] > 0)
        .map(|k| format!("{} {} MB ({} MB in memory)", KINDS[k], committed[k] >> 20, present[k] >> 20))
        .collect();
    tracing::info!(
        "memory map ({} regions, {} ms): {}",
        regions.len(),
        started.elapsed().as_millis(),
        text.join("; ")
    );
    let mut by_allocation: HashMap<usize, (usize, u64)> = HashMap::new();
    for r in regions.iter().filter(|r| r.3) {
        let k = kind(r);
        if k == 5 || k == 6 {
            by_allocation.entry(r.0).or_insert((k, 0)).1 += r.2 as u64;
        }
    }
    let mut groups: HashMap<(usize, usize), (u64, u64)> = HashMap::new();
    for (base, &(k, bytes)) in &by_allocation {
        let group = groups.entry((k, whole.get(base).copied().unwrap_or(0))).or_default();
        group.0 += 1;
        group.1 += bytes;
    }
    let mut groups: Vec<((usize, usize), (u64, u64))> = groups.into_iter().collect();
    groups.sort_by_key(|g| std::cmp::Reverse(g.1.1));
    let biggest: Vec<String> = groups
        .iter()
        .take(20)
        .map(|&((k, size), (n, bytes))| {
            format!(
                "{n} of {:.2} MB{}: {} MB",
                size as f64 / (1 << 20) as f64,
                if k == 5 { " write-combined" } else { "" },
                bytes >> 20
            )
        })
        .collect();
    tracing::info!(
        "memory map, other private allocations by size, the {} biggest groups of {} (committed): {}",
        biggest.len(),
        groups.len(),
        biggest.join("; ")
    );
}

/// A global allocator that counts the bytes Rust code holds (the
/// statistics' "our heap"; the binary installs it in diagnostics builds).
pub struct CountingAlloc;

/// Bytes [`CountingAlloc`] has handed out and not taken back.
pub(crate) static HEAP_BYTES: AtomicU64 = AtomicU64::new(0);

/// Allocations of at least this many bytes name their caller, once per
/// power-of-two size class (who holds the big blocks of our heap).
const LARGE: usize = 32 << 20;

/// Logs the stack of a large allocation of `size` bytes, the first of its
/// size class.
fn note_large(size: usize) {
    static SEEN: std::sync::Mutex<u64> = std::sync::Mutex::new(0);
    std::thread_local!(static INSIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
    let class = 1u64 << size.ilog2().min(63);
    if INSIDE.with(|i| i.replace(true)) {
        return;
    }
    let first = {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let first = *seen & class == 0;
        *seen |= class;
        first
    };
    if first {
        let trace = std::backtrace::Backtrace::force_capture().to_string();
        let frames: Vec<&str> = trace.lines().filter(|l| l.contains("victory")).take(24).collect();
        tracing::info!(mb = size >> 20, "a large heap allocation (first of its size class): {}", frames.join(" | "));
    }
    INSIDE.with(|i| i.set(false));
}

// SAFETY: every call goes to the system allocator unchanged; only counted.
unsafe impl std::alloc::GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        // SAFETY: the caller's layout, passed on.
        let p = unsafe { std::alloc::System.alloc(layout) };
        if !p.is_null() {
            HEAP_BYTES.fetch_add(layout.size() as u64, Relaxed);
            if layout.size() >= LARGE {
                note_large(layout.size());
            }
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        // SAFETY: as above.
        let p = unsafe { std::alloc::System.alloc_zeroed(layout) };
        if !p.is_null() {
            HEAP_BYTES.fetch_add(layout.size() as u64, Relaxed);
            if layout.size() >= LARGE {
                note_large(layout.size());
            }
        }
        p
    }

    unsafe fn dealloc(&self, p: *mut u8, layout: std::alloc::Layout) {
        HEAP_BYTES.fetch_sub(layout.size() as u64, Relaxed);
        // SAFETY: a block this allocator handed out with this layout.
        unsafe { std::alloc::System.dealloc(p, layout) }
    }

    unsafe fn realloc(&self, p: *mut u8, layout: std::alloc::Layout, size: usize) -> *mut u8 {
        // SAFETY: as above.
        let q = unsafe { std::alloc::System.realloc(p, layout, size) };
        if !q.is_null() {
            HEAP_BYTES.fetch_sub(layout.size() as u64, Relaxed);
            HEAP_BYTES.fetch_add(size as u64, Relaxed);
            if size >= LARGE {
                note_large(size);
            }
        }
        q
    }
}
