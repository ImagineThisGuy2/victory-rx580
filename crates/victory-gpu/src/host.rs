//! The host GPU: one D3D12 device and direct queue (decision 0007), and a
//! window to present on.
//!
//! shortcut: every submission is waited for, so CPU and GPU never overlap;
//! overlap them with per-submission fences once more than clears run.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{HANDLE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{
    D3D_FEATURE_LEVEL_12_0, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob,
};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{Interface, PCSTR, PCWSTR, s, w};

pub(crate) mod rec;

/// Whether `HostList::defer_gpu_write` deduplicates identical ranges until a
/// title write intervenes (`VICTORY_DECLARE_ONCE`, live `declare_once`, default on).
fn declare_once() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::declare_once()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_DECLARE_ONCE").is_none_or(|v| v != "0"))
    }
}

/// Resource states without the console's own bits (compression hints from
/// bit 25 up), which the host rejects.
pub(crate) fn pc_state(state: u32) -> u32 {
    state & 0x01ff_ffff
}

/// A console state as a host texture state: PC bits only, and none of the
/// buffer-only ones the console allows on textures (vertex, constant and
/// index buffer, stream out, indirect arguments, as in "generic read").
pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    pc_state(state) & !BUFFER_ONLY
}

/// Render target views live only until their command is recorded, so a
/// ring of host descriptors is enough.
const RTV_RING: u32 = 1024;

pub(crate) struct Host {
    pub(crate) device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    /// The last value signalled on `fence`, behind the submission lock.
    submitted: Mutex<u64>,
    event: HANDLE,
    rtvs: ID3D12DescriptorHeap,
    rtv_size: u32,
    /// A ring of depth views, used as `rtvs`.
    dsvs: ID3D12DescriptorHeap,
    dsv_size: u32,
    next_dsv: AtomicU32,
    /// A ring of CPU-only views, for the CPU handles of unordered access
    /// clears, used as `rtvs`.
    cpu_views: ID3D12DescriptorHeap,
    cpu_view_size: u32,
    next_cpu_view: AtomicU32,
    /// With `VICTORY_D3D12_DEBUG` set (diagnostics builds): the debug
    /// layer's messages.
    messages: Option<ID3D12InfoQueue>,
    next_rtv: AtomicU32,
    presenter: Mutex<Presentation>,
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded; the event handle is only waited on under `submitted`.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

/// Time spent in submissions since the last frame-rate line, in
/// microseconds: preparing them on the CPU (title memory copies, texture
/// detiling), then waiting for the GPU.
static SUBMISSION_US: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// After submissions: shader-written ranges compared and copied back into
/// title memory (microseconds, bytes that differed), since the last
/// frame-rate line.
static COPY_BACK: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// Microseconds since process-first-use epoch, for `WORKING` and `CardClock`.
fn now_us() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_micros() as u64
}

/// The card's clock (`avatarmanz 073d2d5`):
/// `[0]` us card had nothing of ours queued,
/// `[1]` us of that while the submitting thread was working (card idle behind us),
/// `[2]` us the submitting thread stood waiting for the card.
static CARD_CLOCK_US: [std::sync::atomic::AtomicU64; 3] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Submitting thread busy time, depth-counted so concurrent `execute` (e.g.
/// `PresentX` copy) and `execute_segments` (`one_flight` prewarm/prep) never
/// clobber the active start timestamp and stick it permanently on.
struct WorkClock {
    depth: u32,
    since: u64,
    total: u64,
}

static WORKING: Mutex<WorkClock> = Mutex::new(WorkClock {
    depth: 0,
    since: 0,
    total: 0,
});

fn work_push() {
    let now = now_us();
    let mut w = WORKING.lock().unwrap_or_else(|e| e.into_inner());
    if w.depth == 0 {
        w.since = now;
    }
    w.depth = w.depth.saturating_add(1);
}

fn work_pop() {
    let now = now_us();
    let mut w = WORKING.lock().unwrap_or_else(|e| e.into_inner());
    if w.depth > 0 {
        w.depth -= 1;
        if w.depth == 0 {
            w.total = w.total.saturating_add(now.saturating_sub(w.since));
            w.since = 0;
        }
    }
}

struct WorkGuard(bool);

impl WorkGuard {
    fn enter() -> Self {
        work_push();
        Self(true)
    }

    fn pause(&mut self) {
        if self.0 {
            work_pop();
            self.0 = false;
        }
    }

    fn resume(&mut self) {
        if !self.0 {
            work_push();
            self.0 = true;
        }
    }
}

impl Drop for WorkGuard {
    fn drop(&mut self) {
        if self.0 {
            work_pop();
        }
    }
}

fn worked() -> u64 {
    let now = now_us();
    let w = WORKING.lock().unwrap_or_else(|e| e.into_inner());
    let live = if w.depth > 0 {
        now.saturating_sub(w.since)
    } else {
        0
    };
    w.total.saturating_add(live)
}

fn stood(since: Instant) {
    CARD_CLOCK_US[2].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
}

struct CardClock {
    fence: ID3D12Fence,
    state: Mutex<(u64, Option<(Instant, u64)>)>,
    sent: std::sync::Condvar,
}

// SAFETY: ID3D12Fence is free-threaded; state is mutex-protected.
unsafe impl Send for CardClock {}
// SAFETY: as above.
unsafe impl Sync for CardClock {}

fn card_clock_watch(clock: &'static CardClock) {
    // SAFETY: plain auto-reset event.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let mut seen = 0u64;
    loop {
        let target = {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            while state.0 == seen {
                state = clock.sent.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.0
        };
        // SAFETY: clock's fence and this thread's event.
        unsafe {
            if clock.fence.SetEventOnCompletion(target, event).is_ok() {
                WaitForSingleObject(event, INFINITE);
            }
        }
        seen = target;
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.0 == target && state.1.is_none() {
            state.1 = Some((Instant::now(), worked()));
        }
    }
}

/// Whether `Host::execute_segments` submits without blocking and settles on the
/// landing thread (`VICTORY_ONE_FLIGHT=1` or live `one_flight=1`; default off).
pub(crate) fn one_flight() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::one_flight()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_ONE_FLIGHT").is_some_and(|v| v != "0"))
    }
}

/// `one_flight` diagnostics since last 5s log:
/// `[0]` flights launched, `[1]` settles where GPU was already done,
/// `[2]` prewarms run, `[3]` prewarm us.
static ONE_FLIGHT_STATS: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

// ---------------------------------------------------------------------------
// Phase 2B: Multi-flight GPU pipelining (`late_wait=1`, default OFF).
// Keeps multiple submissions in flight on the GPU, predicts bottom-of-pipe
// `ValueWait`s so dependent compute/graphics pieces launch without stalling,
// and settles flights together only on real CPU-visible hazards.

pub(crate) fn late_wait() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::late_wait()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_LATE_WAIT").is_some_and(|v| v == "1"))
    }
}

pub(crate) fn late_fast() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::late_fast()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_LATE_FAST").is_some_and(|v| v == "1"))
    }
}

/// `[0]` full-heap scans skipped by `late_fast=1`, `[1]` direct stale hits, `[2]` direct clean passes.
static LATE_FAST_STATS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

pub(crate) fn sync_needed_on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::sync_needed()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_NEEDED").is_some_and(|v| v == "1"))
    }
}

pub(crate) fn gpu_root_cbv_on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::gpu_root_cbv()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_ROOT_CBV").is_some_and(|v| v == "1"))
    }
}

pub(crate) fn gpu_buf_copy_on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::gpu_buf_copy()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_BUF_COPY").is_some_and(|v| v == "1"))
    }
}

/// `[0]` skipped (no `Step::Heap`), `[1]` ran (with `Step::Heap`).
static SYNC_NEEDED_STATS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];
/// `[0]` GPU unaligned root CBV copies, `[1]` total bytes.
static GPU_ROOT_CBV_STATS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];
/// `[0]` GPU `CopyBufferRegion` copies, `[1]` total bytes.
static GPU_BUF_COPY_STATS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

// ---------------------------------------------------------------------------
// Task I: 1-frame submit-thread millisecond timeline (`timeline=1` one-shot).
// Zero overhead when off (single `TIMELINE_STATE` relaxed atomic check).
#[cfg(feature = "diagnostics")]
mod timeline {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    use std::time::Instant;

    /// 0 = idle, 1 = armed (starts on next present), 2 = recording current frame.
    static STATE: AtomicU8 = AtomicU8::new(0);

    struct Entry {
        start_us: u64,
        dur_us: u64,
        kind: &'static str,
        detail: String,
    }

    struct Buf {
        t0: Instant,
        frame_start: u64,
        entries: Vec<Entry>,
    }

    static BUF: Mutex<Option<Buf>> = Mutex::new(None);

    pub(crate) fn arm() {
        STATE.store(1, Relaxed);
    }

    #[inline]
    pub(crate) fn active() -> bool {
        STATE.load(Relaxed) == 2
    }

    pub(crate) fn event(kind: &'static str, started: Instant, detail: String) {
        if STATE.load(Relaxed) != 2 {
            return;
        }
        let now = Instant::now();
        let mut g = BUF.lock().unwrap_or_else(|e| e.into_inner());
        let Some(b) = g.as_mut() else { return };
        if b.entries.len() >= 512 {
            return;
        }
        let start_us = started.saturating_duration_since(b.t0).as_micros() as u64;
        let dur_us = now.saturating_duration_since(started).as_micros() as u64;
        b.entries.push(Entry { start_us, dur_us, kind, detail });
    }

    pub(crate) fn mark(kind: &'static str, detail: String) {
        if STATE.load(Relaxed) != 2 {
            return;
        }
        let now = Instant::now();
        let mut g = BUF.lock().unwrap_or_else(|e| e.into_inner());
        let Some(b) = g.as_mut() else { return };
        if b.entries.len() >= 512 {
            return;
        }
        let start_us = now.saturating_duration_since(b.t0).as_micros() as u64;
        b.entries.push(Entry { start_us, dur_us: 0, kind, detail });
    }

    pub(crate) fn on_present(frame: u64, started: Instant) {
        let st = STATE.load(Relaxed);
        if st == 0 {
            return;
        }
        if st == 1 {
            let mut g = BUF.lock().unwrap_or_else(|e| e.into_inner());
            *g = Some(Buf {
                t0: Instant::now(),
                frame_start: frame,
                entries: Vec::with_capacity(256),
            });
            STATE.store(2, Relaxed);
            tracing::info!("timeline: started capture after frame {frame}");
            return;
        }
        // st == 2 -> finish capture and dump ordered timeline.
        event("present", started, format!("frame={frame}"));
        STATE.store(0, Relaxed);
        let captured = BUF.lock().unwrap_or_else(|e| e.into_inner()).take();
        let Some(b) = captured else { return };
        let total_ms = b.t0.elapsed().as_secs_f64() * 1000.0;
        let (mut idle_us, mut gpu_us, mut work_us, mut pres_us) = (0u64, 0u64, 0u64, 0u64);
        for e in &b.entries {
            match e.kind {
                "idle_wait" => idle_us += e.dur_us,
                "gpu_wait" => gpu_us += e.dur_us,
                "present" => pres_us += e.dur_us,
                "piece" => {}
                _ => work_us += e.dur_us,
            }
        }
        tracing::info!(
            "timeline (frame {} -> {}, total {total_ms:.1}ms, {} events): \
             work {:.1}ms | gpu_wait {:.1}ms | idle_wait_piece {:.1}ms | present {:.1}ms",
            b.frame_start,
            frame,
            b.entries.len(),
            work_us as f64 / 1000.0,
            gpu_us as f64 / 1000.0,
            idle_us as f64 / 1000.0,
            pres_us as f64 / 1000.0,
        );
        for e in &b.entries {
            if e.dur_us >= 100 || e.kind == "piece" || e.kind == "present" || e.kind == "gpu_wait" {
                tracing::info!(
                    "  tl [+{:6.1}ms {:5.1}ms] {:<11} {}",
                    e.start_us as f64 / 1000.0,
                    e.dur_us as f64 / 1000.0,
                    e.kind,
                    e.detail,
                );
            }
        }
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn arm_timeline() {
    timeline::arm();
}

#[cfg(feature = "diagnostics")]
pub(crate) fn timeline_event(kind: &'static str, started: Instant, detail: String) {
    timeline::event(kind, started, detail);
}

#[cfg(feature = "diagnostics")]
pub(crate) fn timeline_mark(kind: &'static str, detail: String) {
    timeline::mark(kind, detail);
}

#[cfg(feature = "diagnostics")]
pub(crate) fn timeline_on_present(frame: u64, started: Instant) {
    timeline::on_present(frame, started);
}

const LATE_MAX_LISTS: usize = 256;

const LATE_WHY_SYNC: usize = 0;
const LATE_WHY_VALUE: usize = 1;
const LATE_WHY_STALE: usize = 2;
const LATE_WHY_READ_CP: usize = 3;
const LATE_WHY_RUN: usize = 4;
const LATE_WHY_MOST: usize = 5;
const LATE_WHY_FENCE: usize = 6;
const LATE_WHY_SNAP: usize = 7;
const LATE_WHY_TABLE: usize = 8;
const LATE_WHY_DONE: usize = 9;
const LATE_WHY_READ_FL: usize = 10;
const LATE_WHY_READ_TX: usize = 11;
const LATE_WHY_N: usize = 12;

const LATE_WHY_NAMES: [&str; LATE_WHY_N] = [
    "sync", "val", "stale", "read_cp", "run", "most", "fence", "snap", "table", "done",
    "read_fl", "read_tx",
];

/// `[0]` flights sent, `[1]` settles, `[2]` flights settled,
/// `[3]` ValueWaits met ahead, `[4]` signals deferred.
static LATE_STATS: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];
static LATE_WHY_COUNT: [std::sync::atomic::AtomicU64; LATE_WHY_N] =
    [const { std::sync::atomic::AtomicU64::new(0) }; LATE_WHY_N];
static LATE_WHY_US: [std::sync::atomic::AtomicU64; LATE_WHY_N] =
    [const { std::sync::atomic::AtomicU64::new(0) }; LATE_WHY_N];
#[cfg(feature = "diagnostics")]
static LATE_BLOCKERS: Mutex<Option<std::collections::HashMap<(usize, usize, usize), (u64, u64)>>> =
    Mutex::new(None);

struct LateFlight {
    uploads: Option<crate::bindless::Uploads>,
    segments: Vec<std::sync::Arc<HostList>>,
    batch: Batch,
    heaps: Vec<std::sync::Arc<crate::bindless::Viewed>>,
}

enum LateItem {
    Flight(LateFlight),
    Write(usize, crate::queue::Written, usize),
    Signal(usize, u64),
}

struct LateLine {
    items: Vec<LateItem>,
    /// Sorted, merged title-memory ranges `[from, to)` that in-flight shaders may write.
    written: Vec<(usize, usize)>,
    /// Deduplicated `(shadow, from, to, marked)` ranges for in-flight `Step::GpuWrite`s.
    written_shadows: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, bool)>,
    lists: usize,
    target: u64,
}

static LATE_LINE: Mutex<LateLine> = Mutex::new(LateLine {
    items: Vec::new(),
    written: Vec::new(),
    written_shadows: Vec::new(),
    lists: 0,
    target: 0,
});
static LATE_WATCH_WAKE: std::sync::Condvar = std::sync::Condvar::new();
static LATE_WATCH_STARTED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static LATE_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn late_flying() -> bool {
    LATE_ACTIVE.load(Ordering::Acquire)
}

fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

fn join_ranges(ranges: &mut Vec<(usize, usize)>, more: impl IntoIterator<Item = (usize, usize)>) {
    ranges.extend(more.into_iter().filter(|r| r.0 < r.1));
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for &(from, to) in ranges.iter() {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    *ranges = out;
}

/// Merges overlapping/adjacent ranges per `Shadow` in `written_shadows` so
/// repeated writes to the same buffer collapse to a single range check.
fn join_written_shadows(
    dst: &mut Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, bool)>,
    more: impl IntoIterator<Item = (std::sync::Arc<crate::shadow::Shadow>, usize, usize, bool)>,
) {
    for (shadow, from, to, marked) in more {
        if from >= to {
            continue;
        }
        let key = std::sync::Arc::as_ptr(&shadow) as usize;
        if let Some(existing) = dst.iter_mut().find(|(s, a, b, _)| {
            std::sync::Arc::as_ptr(s) as usize == key && from <= *b && *a <= to
        }) {
            existing.1 = existing.1.min(from);
            existing.2 = existing.2.max(to);
            existing.3 &= marked;
        } else {
            dst.push((shadow, from, to, marked));
        }
    }
}

/// Predicts the memory value at `[address, address + bytes)` after all currently
/// in-flight `late_wait` submissions finish their bottom-of-pipe writes.
/// Returns `Some(val)` if an in-flight `Written::Value(val)` unambiguously writes
/// that exact word (and no later overlapping non-value write supersedes it).
pub(crate) fn late_predicted_value(address: u64, bytes: u8) -> Option<u64> {
    if !LATE_ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    let addr = address as usize;
    let width = usize::from(bytes.min(8));
    let end = addr.saturating_add(width);
    let line = LATE_LINE.lock().unwrap_or_else(|e| e.into_inner());
    if line.items.is_empty() {
        return None;
    }
    for item in line.items.iter().rev() {
        if let LateItem::Write(at, what, n) = item {
            if *at >= end || addr >= at.saturating_add(*n) {
                continue;
            }
            return match what {
                crate::queue::Written::Value(v) if *at == addr && *n >= width => {
                    LATE_STATS[3].fetch_add(1, Ordering::Relaxed);
                    Some(*v)
                }
                _ => None,
            };
        }
    }
    None
}

fn ensure_late_watcher() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("victory late watch".into())
            .spawn(late_watcher_loop);
        LATE_WATCH_STARTED.store(true, Ordering::Release);
    });
}

/// Watches the host fence for in-flight `late_wait` submissions: if the GPU
/// finishes all flights and no newer flight was pushed, settles them with
/// `LATE_WHY_DONE` so any title thread polling a bottom-of-pipe write or fence
/// wakes up immediately without deadlock.
fn late_watcher_loop() {
    // SAFETY: plain auto-reset event for this thread.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let mut seen = 0u64;
    loop {
        let target = {
            let mut line = LATE_LINE.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if !line.items.is_empty() && line.target > seen {
                    break line.target;
                }
                line = LATE_WATCH_WAKE.wait(line).unwrap_or_else(|e| e.into_inner());
            }
        };
        if let Some(h) = host() {
            // SAFETY: host fence and this thread's event.
            unsafe {
                if h.fence.SetEventOnCompletion(target, event).is_ok() {
                    WaitForSingleObject(event, INFINITE);
                }
            }
            seen = target;
            let still_same = {
                let line = LATE_LINE.lock().unwrap_or_else(|e| e.into_inner());
                !line.items.is_empty() && line.target == target
            };
            if still_same {
                h.settle_late_if_target(target);
            }
        }
    }
}

/// Checks whether preparing `runs` (plus `heaps` & `textures`) while flights are
/// in `LATE_LINE` has a real CPU-visible hazard that requires settling first.
fn late_blocked(
    runs: &[&HostList],
    heaps: &[std::sync::Arc<crate::bindless::Viewed>],
    textures: &[(
        std::sync::Arc<crate::texture::Staging>,
        std::sync::Arc<crate::resource::HostTexture>,
    )],
) -> Option<(usize, usize, usize)> {
    let (written, written_shadows) = {
        let line = LATE_LINE.lock().unwrap_or_else(|e| e.into_inner());
        if line.items.is_empty() {
            return None;
        }
        (line.written.clone(), line.written_shadows.clone())
    };
    let mut has_memory_step = false;
    for list in runs {
        for step in &list.deferred().copies {
            match step {
                Step::Run(_) => return Some((LATE_WHY_RUN, 0, 0)),
                &Step::Copy(dst, src, len) => {
                    if touches(&written, src, src.saturating_add(len)) {
                        return Some((LATE_WHY_READ_CP, src, len));
                    }
                    if touches(&written, dst, dst.saturating_add(len)) {
                        return Some((LATE_WHY_READ_CP, dst, len));
                    }
                }
                &Step::Fill(_, src, len) => {
                    if touches(&written, src, src.saturating_add(len)) {
                        return Some((LATE_WHY_READ_FL, src, len));
                    }
                }
                Step::Texture(staging, _) => {
                    if staging.maybe_changed() {
                        let (addr, len) = staging.memory_range();
                        if touches(&written, addr, addr.saturating_add(len)) {
                            return Some((LATE_WHY_READ_TX, addr, len));
                        }
                    }
                }
                &Step::Memory(heap) => {
                    has_memory_step = true;
                    if crate::memory::needs_rewrite(heap) {
                        return Some((LATE_WHY_TABLE, heap, 0));
                    }
                }
                Step::GpuWrite(shadow, addr, len, marked, _) => {
                    if !*marked && !written_shadows.is_empty() {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        let end = addr.saturating_add(*len);
                        let overlaps = written_shadows.iter().any(|(ws, wa, wb, _)| {
                            std::sync::Arc::as_ptr(ws) as usize == key && *addr < *wb && *wa < end
                        });
                        if overlaps && !shadow.snapshot_covers(*addr, *len) {
                            return Some((LATE_WHY_SNAP, *addr, *len));
                        }
                    }
                }
                Step::Refresh(shadow, addr, len) => {
                    if !written_shadows.is_empty() && !shadow.clean() {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        let end = addr.saturating_add(*len);
                        for (ws, wa, wb, _) in &written_shadows {
                            if std::sync::Arc::as_ptr(ws) as usize == key && *addr < *wb && *wa < end {
                                let (oa, ob) = ((*addr).max(*wa), end.min(*wb));
                                if shadow.has_dirty_pages_in(oa, ob) {
                                    return Some((LATE_WHY_STALE, oa, ob - oa));
                                }
                            }
                        }
                    }
                }
                Step::Heap(_) | Step::Host(_) => {}
            }
        }
    }
    if !written.is_empty() {
        for (staging, copy) in textures {
            if !copy.host_written.load(Ordering::Relaxed) && staging.maybe_changed() {
                let (addr, len) = staging.memory_range();
                if touches(&written, addr, addr.saturating_add(len)) {
                    return Some((LATE_WHY_READ_TX, addr, len));
                }
            }
        }
        if crate::bindless::any_dirty_texture_in(heaps, &written) {
            return Some((LATE_WHY_READ_TX, 0, 0));
        }
    }
    if !written_shadows.is_empty() && (!heaps.is_empty() || has_memory_step) {
        if late_fast() {
            // Task G (`late_fast=1`): O(written_shadows) direct check instead of
            // rescanning all 267k bindless views + 4,376 title-memory copies.
            // Only a shadow already in `written_shadows` can collide with an
            // in-flight shader write.
            LATE_FAST_STATS[0].fetch_add(1, Ordering::Relaxed);
            for (ws, wa, wb, _) in &written_shadows {
                if !ws.clean() && ws.has_dirty_pages_in(*wa, *wb) {
                    LATE_FAST_STATS[1].fetch_add(1, Ordering::Relaxed);
                    return Some((LATE_WHY_STALE, *wa, wb - wa));
                }
            }
            LATE_FAST_STATS[2].fetch_add(1, Ordering::Relaxed);
            return None;
        }
        // Check dirty bindless / title-memory hulls against in-flight shader writes.
        let mut stale_hit: Option<(usize, usize, usize)> = None;
        let check_shadow = |shadow: &std::sync::Arc<crate::shadow::Shadow>,
                            addr: usize,
                            len: usize,
                            hit: &mut Option<(usize, usize, usize)>| {
            if hit.is_some() || shadow.clean() {
                return;
            }
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            let end = addr.saturating_add(len);
            for (ws, wa, wb, _) in &written_shadows {
                if std::sync::Arc::as_ptr(ws) as usize == key && addr < *wb && *wa < end {
                    let (oa, ob) = (addr.max(*wa), end.min(*wb));
                    if shadow.has_dirty_pages_in(oa, ob) {
                        *hit = Some((LATE_WHY_STALE, oa, ob - oa));
                        return;
                    }
                }
            }
        };
        for viewed in heaps {
            crate::bindless::refresh(viewed, |s, a, l| check_shadow(s, a, l, &mut stale_hit));
            if stale_hit.is_some() {
                return stale_hit;
            }
        }
        for list in runs {
            for step in &list.deferred().copies {
                if let &Step::Memory(heap) = step {
                    crate::memory::prepare(heap, |s, a, l| check_shadow(s, a, l, &mut stale_hit));
                    if stale_hit.is_some() {
                        return stale_hit;
                    }
                }
            }
        }
    }
    None
}

struct Flight {
    target: u64,
    sent: Instant,
    uploads: Option<crate::bindless::Uploads>,
    segments: Vec<std::sync::Arc<HostList>>,
    batch: Batch,
    heaps: Vec<std::sync::Arc<crate::bindless::Viewed>>,
}

struct FlightSlot {
    pending: Option<Flight>,
    landing: bool,
    target: u64,
    writes: Vec<(usize, usize, usize)>,
    signals: Vec<(usize, u64)>,
}

static FLIGHT_MU: Mutex<FlightSlot> = Mutex::new(FlightSlot {
    pending: None,
    landing: false,
    target: 0,
    writes: Vec::new(),
    signals: Vec::new(),
});
static LAND_WAKE: std::sync::Condvar = std::sync::Condvar::new();
static FLIGHT_DONE: std::sync::Condvar = std::sync::Condvar::new();
static LAND_STARTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn ensure_land_thread() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("victory land".into())
            .spawn(land_worker_loop);
        LAND_STARTED.store(true, Ordering::Release);
    });
}

fn land_worker_loop() {
    // SAFETY: plain auto-reset event for this thread.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    loop {
        let flight = {
            let mut s = FLIGHT_MU.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(f) = s.pending.take() {
                    s.landing = true;
                    break f;
                }
                s = LAND_WAKE.wait(s).unwrap_or_else(|e| e.into_inner());
            }
        };
        if let Some(host) = host() {
            // SAFETY: host fence and this thread's event.
            unsafe {
                match host.fence.SetEventOnCompletion(flight.target, event) {
                    Ok(()) => {
                        WaitForSingleObject(event, INFINITE);
                    }
                    Err(e) => tracing::warn!(error = %e, "one_flight fence wait failed"),
                }
            }
            let gpu = flight.sent.elapsed();
            SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
            // SAFETY: plain device-removed check.
            if unsafe { host.device.GetDeviceRemovedReason() }.is_err() {
                let runs: Vec<&HostList> = flight
                    .uploads
                    .as_ref()
                    .map(|u| u.list())
                    .into_iter()
                    .chain(flight.segments.iter().map(|s| &**s))
                    .collect();
                fail(format_args!(
                    "host GPU device removed after a flight of {} lists{}{}",
                    runs.len(),
                    host.removal_data(&runs),
                    last_notes(&runs),
                ));
            }
            {
                let runs: Vec<&HostList> = flight
                    .uploads
                    .as_ref()
                    .map(|u| u.list())
                    .into_iter()
                    .chain(flight.segments.iter().map(|s| &**s))
                    .collect();
                if vram_shadow_enabled() {
                    let mut sub = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
                    host.readback_vram_for_runs(&runs, &mut sub);
                }
                host.finish_submission(&runs, flight.batch, flight.heaps);
            }
            drop(flight.uploads);
            flight.segments.into_iter().for_each(crate::list::recycle);
        }
        let signals = {
            let mut s = FLIGHT_MU.lock().unwrap_or_else(|e| e.into_inner());
            s.landing = false;
            s.target = 0;
            s.writes.clear();
            let sigs = std::mem::take(&mut s.signals);
            FLIGHT_DONE.notify_all();
            sigs
        };
        for (f, value) in signals {
            crate::fence::set(f as crate::object::This, value);
            crate::fence::let_go(f as crate::object::This);
        }
        crate::queue::on_flight_landed();
    }
}

/// Refreshes read-only `Step::Refresh` buffers of `segments` whose ranges do
/// not overlap any `Step::GpuWrite` of the currently flying GPU submission.
fn prewarm(segments: &[std::sync::Arc<HostList>], flight_writes: &[(usize, usize, usize)]) {
    let started = Instant::now();
    let mut batch = Batch::default();
    #[cfg(feature = "diagnostics")]
    let heaps_too = crate::live::prewarm_heaps();
    #[cfg(not(feature = "diagnostics"))]
    let heaps_too = std::env::var_os("VICTORY_PREWARM_HEAPS").is_some_and(|v| v == "1");
    for list in segments {
        for step in &list.deferred().copies {
            // Heap (bindless) copies too, while the previous flight runs:
            // only the ranges that flight's shaders do not write.
            if heaps_too {
                if let Step::Heap(viewed) = step {
                    crate::bindless::refresh(viewed, |shadow, address, len| {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        let end = address.saturating_add(len);
                        let overlaps = flight_writes
                            .iter()
                            .any(|&(wk, wa, wb)| wk == key && address < wb && wa < end);
                        if !overlaps {
                            batch.add(shadow, address, len);
                        }
                    });
                    continue;
                }
            }
            if let Step::Refresh(shadow, address, len) = step {
                let key = std::sync::Arc::as_ptr(shadow) as usize;
                let end = address.saturating_add(*len);
                let overlaps = flight_writes
                    .iter()
                    .any(|&(wk, wa, wb)| wk == key && *address < wb && wa < end);
                if !overlaps {
                    batch.add(shadow, *address, *len);
                }
            }
        }
    }
    let copied = batch.flush();
    if copied > 0 || !batch.current.is_empty() {
        ONE_FLIGHT_STATS[2].fetch_add(1, Ordering::Relaxed);
        ONE_FLIGHT_STATS[3].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// Task J `late_prewarm=1` stats: `[calls, us, copied_bytes]`.
static LATE_PREWARM_STATS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[inline]
fn late_prewarm_on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::late_prewarm()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_LATE_PREWARM").is_some_and(|v| v == "1"))
    }
}

/// Task J (`late_prewarm=1`): while in-flight GPU work is still executing before
/// `settle_late_locked` sleeps on `WaitForSingleObject`, pre-refreshes read-only
/// `Step::Refresh` (and `Step::Heap` if `prewarm_heaps=1`) ranges of `segments`
/// that do not overlap any `Step::GpuWrite` of the flying submissions and precede
/// any title-writing `Step::Copy`/`Step::Run`/`Step::Fill`.
fn prewarm_for_late(
    segments: &[std::sync::Arc<HostList>],
    flight_writes: &[(usize, usize, usize)],
) {
    let started = Instant::now();
    let mut batch = Batch::default();
    #[cfg(feature = "diagnostics")]
    let heaps_too = crate::live::prewarm_heaps();
    #[cfg(not(feature = "diagnostics"))]
    let heaps_too = std::env::var_os("VICTORY_PREWARM_HEAPS").is_some_and(|v| v == "1");
    'outer: for list in segments {
        for step in &list.deferred().copies {
            match step {
                Step::Copy(..) | Step::Run(_) | Step::Fill(..) => break 'outer,
                Step::Heap(viewed) if heaps_too => {
                    crate::bindless::refresh(viewed, |shadow, address, len| {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        let end = address.saturating_add(len);
                        let overlaps = flight_writes
                            .iter()
                            .any(|&(wk, wa, wb)| wk == key && address < wb && wa < end);
                        if !overlaps {
                            batch.add(shadow, address, len);
                        }
                    });
                }
                Step::Refresh(shadow, address, len) => {
                    let key = std::sync::Arc::as_ptr(shadow) as usize;
                    let end = address.saturating_add(*len);
                    let overlaps = flight_writes
                        .iter()
                        .any(|&(wk, wa, wb)| wk == key && *address < wb && wa < end);
                    if !overlaps {
                        batch.add(shadow, *address, *len);
                    }
                }
                _ => {}
            }
        }
    }
    let copied = batch.flush();
    if copied > 0 || !batch.current.is_empty() {
        LATE_PREWARM_STATS[0].fetch_add(1, Ordering::Relaxed);
        LATE_PREWARM_STATS[1].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        LATE_PREWARM_STATS[2].fetch_add(copied as u64, Ordering::Relaxed);
    }
}

/// Indirect argument clamp & mesh fallback capacity diagnostics since the last
/// frame-rate line (populated from each `HostList`'s budget buffer after GPU completion).
static INDIRECT_BUDGET_REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static INDIRECT_BUDGET_BIGGEST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static INDIRECT_MESH_CAP_REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// (rx580-main-fps) Mesh fallback groups and records the merged conversion
/// pass gave out (ei_merge), since the last frame-rate line.
static MESH_GROUPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MESH_RECORDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static INDIRECT_LISTS_OVER_BUDGET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Of the preparing: title memory copies (microseconds, bytes) and texture
/// refreshes (microseconds, bytes hashed), since the last frame-rate line.
pub(crate) static PREPARING: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// What the runtime does when the host GPU fails for good: report it like a
/// crash and end the run. The console has no such state, and carrying on
/// draws nothing at seconds per frame.
static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

/// Sets what a host GPU failure does (the runtime's crash report).
pub fn on_failure(report: fn(&str) -> !) {
    let _ = ON_FAILURE.set(report);
}

/// Ends the run on a host GPU failure: what failed, the removal reason and
/// the debug layer's first error, if any (`VICTORY_D3D12_DEBUG=1` in a
/// diagnostics build names the command).
pub(crate) fn fail(what: std::fmt::Arguments) -> ! {
    let mut text = what.to_string();
    if let Some(host) = host() {
        // SAFETY: a plain query.
        if let Err(e) = unsafe { host.device.GetDeviceRemovedReason() } {
            text.push_str(&format!("; device removed: {e}"));
        }
        match host.log_messages() {
            Some(first) => text.push_str(&format!("; debug layer: {first}")),
            None if host.messages.is_none() => text.push_str(
                "; a diagnostics build with VICTORY_D3D12_DEBUG=1 names the command",
            ),
            None => {}
        }
    }
    tracing::error!("{text}");
    match ON_FAILURE.get() {
        Some(report) => report(&text),
        None => std::process::abort(),
    }
}

/// The host GPU, created on first use; `None` without one (a run then
/// behaves as before: nothing executes).
pub(crate) fn host() -> Option<&'static Host> {
    static HOST: OnceLock<Option<Host>> = OnceLock::new();
    HOST.get_or_init(|| match create() {
        Ok(host) => Some(host),
        Err(e) => {
            tracing::warn!(error = %e, "no host D3D12 device; command lists will not run");
            None
        }
    })
    .as_ref()
}

fn create() -> windows::core::Result<Host> {
    // SAFETY: plain D3D12 object creation with valid descriptions.
    unsafe {
        // The debug layer only in builds with diagnostics.
        let debug = cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_DEBUG");
        if debug {
            let mut layer: Option<ID3D12Debug> = None;
            match D3D12GetDebugInterface(&mut layer) {
                Ok(()) => layer.iter().for_each(|l| l.EnableDebugLayer()),
                Err(e) => tracing::warn!(error = %e, "no D3D12 debug layer"),
            }
            // GPU-based validation (`VICTORY_D3D12_GBV`): out-of-range
            // descriptor heap indices and the like become messages naming
            // the command instead of page faults. Without state tracking
            // (directly indexed textures are not transitioned).
            if crate::switch::on("VICTORY_D3D12_GBV")
                && let Some(l) = &layer
            {
                if let Ok(d1) = l.cast::<ID3D12Debug1>() {
                    d1.SetEnableGPUBasedValidation(true);
                }
                if let Ok(d2) = l.cast::<ID3D12Debug2>() {
                    d2.SetGPUBasedValidationFlags(
                        D3D12_GPU_BASED_VALIDATION_FLAGS_DISABLE_STATE_TRACKING,
                    );
                }
                tracing::info!("GPU-based validation on");
            }
        }
        // Diagnostics: device-removed data (the command that faulted, the
        // faulting address), read when the device is removed.
        if dred_on() {
            let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
            if D3D12GetDebugInterface(&mut dred).is_ok()
                && let Some(dred) = dred
            {
                dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            }
        }
        let mut device: Option<ID3D12Device> = None;
        // Diagnostics: the software adapter, on which a shader's wild access
        // is an access violation in this process (a crash report with the
        // address and instruction) instead of a GPU fault and driver reset.
        if cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_WARP") {
            let adapter = warp_adapter()?;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)?;
            tracing::info!("host device on the software adapter (WARP)");
        } else {
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device)?;
            // Whether a GPU hang ends the run or freezes the PC (#1054).
            crate::tdr::log();
        }
        let device = device.ok_or_else(windows::core::Error::empty)?;
        {
            // (rx580) the narrowest wave: a 64-lane-only GPU (GCN) refuses
            // WaveSize(32), so the translator runs such programs in halves
            let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
            if device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS1,
                    (&raw mut o1).cast(),
                    size_of_val(&o1) as u32,
                )
                .is_ok()
            {
                victory_shader::emit::set_host_wave_min(o1.WaveLaneCountMin);
                tracing::info!(
                    min = o1.WaveLaneCountMin,
                    max = o1.WaveLaneCountMax,
                    halves = o1.WaveLaneCountMin > 32,
                    "host wave lanes"
                );
            }
        }
        let messages = debug
            .then(|| device.cast::<ID3D12InfoQueue>().ok())
            .flatten();
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let event = CreateEventW(None, false, false, None)?;
        let rtvs: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })?;
        let rtv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        let dsvs: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })?;
        let dsv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
        let cpu_views: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })?;
        let cpu_view_size =
            device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        tracing::info!("host D3D12 device ready");
        // The console fuses its multiply-adds (`v_fma_f32`, `v_fmac_f32`,
        // `v_fma_mix*`); the lowering's DXIL `FMad` is fused only where the
        // host chooses (the RX 6700 XT does, WARP does not).
        match (victory_shader::emit::host::Host {
            device: device.clone(),
        })
        .fuses_fmad()
        {
            Ok(true) => {}
            Ok(false) => tracing::warn!(
                "the host GPU does not fuse multiply-adds: results of the console's fused v_fma and v_fmac can differ in kind here"
            ),
            Err(e) => tracing::debug!(error = %e, "multiply-add fusing not checked"),
        }
        Ok(Host {
            device,
            queue,
            fence,
            submitted: Mutex::new(0),
            event,
            rtvs,
            rtv_size,
            dsvs,
            dsv_size,
            next_dsv: AtomicU32::new(0),
            cpu_views,
            cpu_view_size,
            next_cpu_view: AtomicU32::new(0),
            messages,
            next_rtv: AtomicU32::new(0),
            presenter: Mutex::new(Presentation::default()),
        })
    }
}

/// Diagnostics: our process's private commit and working set, bytes.
#[cfg(feature = "diagnostics")]
fn process_memory() -> (u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (c.PagefileUsage as u64, c.WorkingSetSize as u64)
}

/// DXGI may return hardware for `EnumWarpAdapter` (notably under Proton).
/// Reject it before creating a device in diagnostics' software-only mode.
fn warp_adapter() -> windows::core::Result<IDXGIAdapter> {
    // SAFETY: plain DXGI adapter queries.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter()?;
        let desc = adapter.cast::<IDXGIAdapter1>()?.GetDesc1()?;
        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
            tracing::warn!(
                vendor = format_args!("{:#x}", desc.VendorId),
                flags = format_args!("{:#x}", desc.Flags),
                "DXGI did not identify the WARP adapter as software; refusing device"
            );
            return Err(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_FAIL,
            ));
        }
        Ok(adapter)
    }
}

/// Diagnostics, `VICTORY_GPU_TIMING`: GPU time per kind of command and
/// pipeline (ms, commands) and lists' wall time against the sum of their
/// commands' (ms), since the last frame-rate line.
#[cfg(feature = "diagnostics")]
type GpuTimes = (std::collections::HashMap<String, (f64, u64)>, f64, f64);
#[cfg(feature = "diagnostics")]
static GPU_TIMES: Mutex<Option<GpuTimes>> = Mutex::new(None);

/// Adds a timed list's commands (from [`HostList::slowest`]) to [`GPU_TIMES`],
/// by the command's kind and pipeline: its note before the first ` | `,
/// without counts and addresses.
#[cfg(feature = "diagnostics")]
fn gpu_times(wall: Duration, commands: &[(f64, String)]) {
    let mut times = GPU_TIMES.lock().unwrap_or_else(|e| e.into_inner());
    let (by, wall_ms, sum) = times.get_or_insert_with(Default::default);
    *wall_ms += wall.as_secs_f64() * 1e3;
    let mut split = MESH_SPLIT.lock().unwrap_or_else(|e| e.into_inner());
    for (ms, note) in commands {
        // "draw 3x1 [mesh 1f.., pixel 2e..] | ...": the kind and the pipeline.
        let head = note.split(" | ").next().unwrap_or_default();
        let mut kind = head.split(' ').next().unwrap_or_default().to_owned();
        // (rx580-main-fps) mesh fallback: the compute half and the draw half
        // apart, with the mesh records each ExecuteIndirect carries.
        let half = if head.contains(" as compute") {
            Some(0)
        } else if head.contains(" drawn") {
            Some(1)
        } else {
            None
        };
        if let Some(h) = half {
            kind.push_str(if h == 0 { "-CS" } else { "-DRAW" });
            let records = head
                .split("mesh ")
                .nth(1)
                .and_then(|r| r.split(' ').next())
                .and_then(|r| r.parse::<u64>().ok())
                .unwrap_or(0);
            let s = &mut split[h];
            (s.0, s.1, s.2) = (s.0 + ms, s.1 + 1, s.2 + records);
        }
        let key = match head.find('[') {
            Some(at) => format!("{kind} {}", &head[at..]),
            None => kind,
        };
        let e = by.entry(key).or_default();
        (e.0, e.1) = (e.0 + ms, e.1 + 1);
        *sum += ms;
    }
}

/// (rx580-main-fps) Mesh fallback GPU time by half, since the last log:
/// `[compute, draw]` as (ms, ExecuteIndirect commands, mesh records).
#[cfg(feature = "diagnostics")]
static MESH_SPLIT: Mutex<[(f64, u64, u64); 2]> = Mutex::new([(0.0, 0, 0); 2]);

/// Logs [`GPU_TIMES`] per frame over `frames` frames: the 25 costliest.
#[cfg(feature = "diagnostics")]
fn log_gpu_times(frames: f64) {
    let Some((by, wall, sum)) = GPU_TIMES.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    tracing::info!(
        "GPU timing: lists {:.1} ms/frame of wall time, their commands {:.1} ms/frame",
        wall / frames,
        sum / frames
    );
    let split = std::mem::take(&mut *MESH_SPLIT.lock().unwrap_or_else(|e| e.into_inner()));
    for (name, (ms, n, recs)) in ["compute", "draw"].iter().zip(split) {
        tracing::info!(
            "  mesh_split {name}: {:.1} ms/frame in {:.0} EIs/frame ({:.1} us/EI, {:.1} records/EI, {:.2} us/record)",
            ms / frames,
            n as f64 / frames,
            if n > 0 { ms * 1e3 / n as f64 } else { 0.0 },
            if n > 0 { recs as f64 / n as f64 } else { 0.0 },
            if recs > 0 { ms * 1e3 / recs as f64 } else { 0.0 },
        );
    }
    let mut by: Vec<_> = by.into_iter().collect();
    by.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
    *GPU_TOP.lock().unwrap_or_else(|e| e.into_inner()) =
        (sum / frames, by.iter().take(6).map(|(k, (ms, _))| (ms / frames, k.clone())).collect());
    for (key, (ms, n)) in by.iter().take(25) {
        tracing::info!("  GPU {:.2} ms/frame in {:.1} commands/frame: {key}", ms / frames, *n as f64 / frames);
    }
}

/// Diagnostics: the host device's video memory use and budget, in MB, local
/// (on the card) and non-local (system memory the GPU reads), as the
/// system's memory manager sees them: use over budget makes it page
/// allocations at submissions.
pub(crate) fn video_memory() -> Option<[(f64, f64); 2]> {
    static ADAPTER: OnceLock<Option<IDXGIAdapter3>> = OnceLock::new();
    let adapter = ADAPTER
        .get_or_init(|| {
            let device = &host()?.device;
            // SAFETY: plain device and DXGI queries.
            unsafe {
                let luid = device.GetAdapterLuid();
                let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
                factory.EnumAdapterByLuid(luid).ok()
            }
        })
        .as_ref()?;
    let info = |group| {
        let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: a valid out pointer.
        unsafe { adapter.QueryVideoMemoryInfo(0, group, &mut info) }.ok()?;
        Some((info.CurrentUsage as f64 / 1e6, info.Budget as f64 / 1e6))
    };
    Some([info(DXGI_MEMORY_SEGMENT_GROUP_LOCAL)?, info(DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL)?])
}

#[cfg(test)]
pub(crate) mod tests {
    thread_local! {
        /// Every transition barrier built on this thread (resource, before,
        /// after), in order.
        pub(crate) static ISSUED: std::cell::RefCell<Vec<(usize, u32, u32)>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// The barriers built on this thread since the last call.
    pub(crate) fn issued() -> Vec<(usize, u32, u32)> {
        ISSUED.with(|l| std::mem::take(&mut *l.borrow_mut()))
    }

    /// Replays transitions in the order the GPU runs them from the states
    /// in `states` (resources not in it are not checked), by the debug
    /// layer's rule: each barrier's before-state is the resource's current
    /// one. The first that is not, else the states after.
    pub(crate) fn replay(issued: &[(usize, u32, u32)], states: &mut std::collections::HashMap<usize, u32>) -> Result<(), String> {
        for (k, &(resource, before, after)) in issued.iter().enumerate() {
            if let Some(state) = states.get_mut(&resource) {
                if *state != before {
                    return Err(format!("barrier {k} on {resource:#x}: before {before:#x}, but the resource is in {state:#x}"));
                }
                *state = after;
            }
        }
        Ok(())
    }

    #[test]
    fn swap_chain_failures_retry_once_per_second_and_success_clears_the_wait() {
        use super::{Duration, Instant, SwapChainRetry};

        let start = Instant::now();
        let mut retry = SwapChainRetry::default();
        let mut attempts = 0;
        // Two seconds at 60 Hz, with a failure on every eligible attempt.
        for frame in 0..120 {
            retry.attempt(start + Duration::from_millis(frame * 1000 / 60), || {
                attempts += 1;
                Err::<(), _>("desktop unavailable")
            });
        }
        assert_eq!(attempts, 2);
        let recovered = start + Duration::from_secs(2);
        assert_eq!(retry.attempt(recovered, || Ok::<_, ()>(42)), Some(Ok(42)));
        assert_eq!(retry.attempt(recovered, || Ok::<_, ()>(43)), Some(Ok(43)));
    }

    use super::*;

    /// Shaders that use title memory mark their reads in their own bitmap:
    /// read marks of both bitmaps are taken, each slot once until it is
    /// forgotten, and a forgotten slot's next read is taken again.
    #[test]
    fn read_marks_of_both_bitmaps_are_taken() {
        let Some(host) = host() else { return };
        // No submission takes the marks meanwhile.
        let _one = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let (plain, memory) = (victory_shader::emit::HEAP_VIEWS - 2, victory_shader::emit::HEAP_VIEWS - 1);
        crate::shadow::tests::mark_read(false, plain);
        crate::shadow::tests::mark_read(true, memory);
        let taken = crate::shadow::take_reads();
        assert!(taken.contains(&plain), "a plain shader's read");
        assert!(taken.contains(&memory), "a read by a shader that uses title memory");
        let again = crate::shadow::take_reads();
        assert!(!again.contains(&plain) && !again.contains(&memory), "each once");
        crate::shadow::forget_read(memory);
        assert!(!crate::shadow::take_reads().contains(&memory), "forgotten: its mark cleared");
        crate::shadow::tests::mark_read(true, memory);
        assert!(crate::shadow::take_reads().contains(&memory), "read again after it was forgotten");
    }

    /// The textures shaders read through the heap since the last eviction
    /// pass are named again at each pass (a slot's read is reported as new
    /// only once), and the marks are cleared for the next.
    #[test]
    fn heap_reads_since_the_last_pass_name_their_textures() {
        let Some(host) = host() else { return };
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
        let heap_host = title_heap.host().expect("a host view heap");
        assert!(heap_host.mirror(0, title_heap.start, true).is_some());
        let texture = crate::resource::texture_at(address, &words).expect("its resource");
        let raw = windows::core::Interface::as_raw(&crate::resource::made_copy(texture).unwrap().texture) as usize;
        // No submission takes the marks meanwhile.
        let _one = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
        for _ in 0..2 {
            crate::shadow::tests::mark_read(false, 0);
            let slots = crate::shadow::reads_since();
            assert!(slots.contains(&0), "the slot read");
            assert!(crate::descriptor::read_textures(&slots).contains(&raw), "its texture named");
            assert!(!crate::shadow::reads_since().contains(&0), "the marks cleared");
        }
    }

    /// The idle rule against the heap reads that thrashed (run evict1): a
    /// texture shaders read through the heap in every frame stays over more
    /// frames and time than the idle limits; one read once is given up. A
    /// list of the title's naming a texture (a table read, a copy) stamps it
    /// as used; a list of ours (uploads) does not.
    #[test]
    fn textures_read_every_frame_stay_and_title_lists_stamp_theirs() {
        let Some(host) = host() else { return };
        let null = std::ptr::null();
        let heap_desc: [u32; 8] = [0, 8, 1, 0, 0, 0, 0, 0];
        let mut heap = null;
        let iid = crate::object::guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
        assert_eq!(crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut heap), 0);
        let title_heap = crate::descriptor::heap(heap);
        let step = 32;
        // Two 4x1 RGBA8 textures, linear, in memory of their own, viewed at
        // slots 5 and 6.
        let memory = vec![0u8; 1 << 17];
        let words: [u32; 14] = [3, 0, 0, 0, 4, 0, 1, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0];
        let heap_host = title_heap.host().expect("a host view heap");
        let textures: Vec<crate::object::This> = [5u32, 6]
            .iter()
            .map(|&slot| {
                let address = memory.as_ptr() as u64 + u64::from(slot) * (1 << 13);
                let mut view = [0u32; 16];
                view[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
                (view[10], view[11]) = (address as u32, (address >> 32) as u32);
                let at = title_heap.start + u64::from(slot) * step;
                crate::descriptor::create_placed_srv(null, &words, &view, at);
                assert!(heap_host.mirror(slot, at, true).is_some());
                crate::resource::texture_at(address, &words).expect("its resource")
            })
            .collect();
        let owned: Vec<_> = textures.iter().map(|&t| crate::resource::owned(t).expect("may be given up")).collect();
        let (idle_frames, idle_ms) = (crate::resource::IDLE_FRAMES, crate::resource::IDLE_MS);
        {
            // No submission takes the marks meanwhile.
            let _one = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            // Passes a third of the idle limits apart, over three times them.
            for k in 0..10 {
                crate::shadow::tests::mark_read(false, 5);
                if k == 0 {
                    crate::shadow::tests::mark_read(false, 6);
                }
                let read = crate::descriptor::read_textures(&crate::shadow::reads_since());
                crate::resource::evict_among(&owned, &read, 1000 + k * idle_frames / 3, 1_000_000 + k * idle_ms / 3, 0);
                assert!(crate::resource::made_copy(textures[0]).is_some(), "read every frame: stays (frame {k})");
            }
        }
        assert!(crate::resource::made_copy(textures[1]).is_none(), "read once: given up");
        drop(owned);
        // A title list naming the texture stamps it, an upload list does not.
        let copy = crate::resource::host_copy(textures[0]).unwrap();
        for (ours, stamped) in [(true, false), (false, true)] {
            copy.unstamp();
            let list = host.new_list().unwrap();
            if ours {
                list.set_ours();
            }
            let _ = list.transition(textures[0], 0x40);
            assert_eq!(copy.last_used().0 != u64::MAX, stamped, "ours: {ours}");
        }
    }

    /// Textures the heaps view are brought up to date only if the title used
    /// them lately: one whose pages changed but that no shader read is not
    /// uploaded; read in the last pass, it is.
    #[test]
    fn heap_textures_unread_lately_are_not_brought_up() {
        let Some(host) = host() else { return };
        let address = crate::watch::tests::pool(1) as u64;
        let words: [u32; 14] = [3, 0, 0, 0, 64, 0, 64, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0];
        let iid = crate::object::guid(0x696442be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad]);
        let mut object = std::ptr::null();
        let null = std::ptr::null();
        assert_eq!(crate::resource::create_at_address(null, address, words.as_ptr().cast(), 0, std::ptr::null(), &iid, &mut object), 0);
        let copy = crate::resource::host_copy(object).expect("a host texture");
        let mut desc = [0u32; 10];
        desc[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
        let viewed = std::sync::Arc::new(crate::bindless::Viewed::default());
        viewed.set(0, Some(&crate::descriptor::View::Shader(object as usize, Some(desc))), true);
        // No submission uploads meanwhile.
        let _one = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the texture's memory, 256-byte rows of 64 texels.
        unsafe { std::ptr::write_bytes(address as *mut u8, 0x40, 64 * 64 * 4) };
        copy.unstamp();
        let _ = crate::bindless::uploads(std::slice::from_ref(&viewed), &[]);
        assert_eq!(crate::texture::uploads(object), 0, "not read lately: not brought up");
        copy.stamp();
        let _ = crate::bindless::uploads(std::slice::from_ref(&viewed), &[]);
        assert_eq!(crate::texture::uploads(object), 1, "read in the last pass: brought up");
    }

    /// Heap textures brought up in one submission are refreshed side by
    /// side, each into its own staging and its own upload.
    #[test]
    fn heap_textures_brought_up_together_each_get_their_upload() {
        let Some(host) = host() else { return };
        let iid = crate::object::guid(0x696442be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad]);
        let pool = crate::watch::tests::pool(6);
        let viewed = std::sync::Arc::new(crate::bindless::Viewed::default());
        let objects: Vec<crate::object::This> = (0..6u32)
            .map(|k| {
                // RGBA8 128x128 (one page each), linear, each its own bytes.
                let address = (pool + k as usize * crate::watch::PAGE) as u64;
                // SAFETY: the texture's own page of the pool.
                unsafe { std::ptr::write_bytes(address as *mut u8, 0x10 * k as u8, crate::watch::PAGE) };
                let words: [u32; 14] = [3, 0, 0, 0, 128, 0, 128, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0];
                let mut object = std::ptr::null();
                assert_eq!(crate::resource::create_at_address(std::ptr::null(), address, words.as_ptr().cast(), 0, std::ptr::null(), &iid, &mut object), 0);
                crate::resource::host_copy(object).expect("a host texture").stamp();
                let mut desc = [0u32; 10];
                desc[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
                viewed.set(k, Some(&crate::descriptor::View::Shader(object as usize, Some(desc))), true);
                object
            })
            .collect();
        // No submission uploads meanwhile.
        let _one = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let _ = crate::bindless::uploads(std::slice::from_ref(&viewed), &[]);
        for &object in &objects {
            assert_eq!(crate::texture::uploads(object), 1, "each brought up once");
        }
        let _ = crate::bindless::uploads(std::slice::from_ref(&viewed), &[]);
        for &object in &objects {
            assert_eq!(crate::texture::uploads(object), 1, "unchanged: not again");
        }
    }

    #[test]
    fn list_scratch_grows_to_fit_and_reuses_fenced_chunks() {
        let Some(host) = host() else { return };
        let list = host.new_list().unwrap();
        let first = list.scratch(1).unwrap();
        let second = list.scratch(1).unwrap();
        assert_eq!(second.0 - first.0, 256);
        assert_eq!(second.1 as usize - first.1 as usize, 256);
        assert_eq!(list.scratch.lock().unwrap().chunks[0].capacity, FIRST_SCRATCH_CHUNK);
        let large = list.scratch(96 << 10).unwrap();
        assert_eq!(list.scratch.lock().unwrap().chunks[1].capacity, 128 << 10);
        assert!(list.scratch(u64::MAX).is_none());
        assert!(list.scratch(SCRATCH_CHUNK + 1).is_some());
        list.close();
        host.execute(&[&list]);
        list.reset();
        assert_eq!(list.scratch(96 << 10).unwrap(), large);
        assert_eq!(list.scratch.lock().unwrap().chunks.len(), 2);
        list.close();
        host.execute(&[&list]);
        list.reset();
        assert_eq!(list.scratch(512).unwrap(), first);
        list.close();
    }

    #[test]
    fn present_compositor_builds_both_pipeline_states() {
        let Some(host) = host() else {
            eprintln!("skipping compositor initialization: no D3D12 device");
            return;
        };
        Compositor::new(&host.device, DXGI_FORMAT_R8G8B8A8_UNORM)
            .expect("create compositor root signature and both pipeline states");
        eprintln!("PresentX compositor initialized");
    }

    #[test]
    fn warp_adapter_accepts_only_software() {
        // This probes DXGI without creating a D3D12 device or running a title.
        // SAFETY: plain DXGI adapter queries.
        let raw = unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            else {
                return;
            };
            factory.EnumWarpAdapter::<IDXGIAdapter>()
        };
        let Ok(raw) = raw else { return };
        // SAFETY: EnumWarpAdapter returns a DXGI adapter, which implements
        // IDXGIAdapter1; `raw` owns that interface.
        let desc = unsafe { raw.cast::<IDXGIAdapter1>().unwrap().GetDesc1().unwrap() };
        eprintln!(
            "EnumWarpAdapter: vendor={:#x}, flags={:#x}",
            desc.VendorId, desc.Flags
        );
        assert_eq!(
            warp_adapter().is_ok(),
            desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
        );
    }

    /// A node of the device-removed data is a list by pointer or by name.
    /// The name is what still matches when the runtime records another
    /// object than the one we hold (the debug layer wraps ours), and a
    /// different list or an unnamed node never matches.
    #[test]
    fn a_breadcrumb_node_is_found_by_pointer_or_by_name() {
        let ours = [0x1000, 0x1008];
        let name = list_name(7);
        let is = |pointer, text| node_is_list(pointer, text, &ours, &name);
        assert_eq!(name, "victory host list 7");
        assert!(is(Some(0x1000), None));
        assert!(is(Some(0x1008), Some("other")));
        assert!(is(Some(0x9999), Some("victory host list 7")));
        assert!(is(None, Some("victory host list 7")));
        assert!(!is(Some(0x9999), Some("victory host list 70")));
        assert!(!is(Some(0x9999), None));
        assert!(!is(None, None));
        // The debug layer appends its own note to the name we gave.
        assert!(is(None, Some("victory host list 7 (debug layer indirect)")));
        assert!(is(None, Some("victory host list 7 (x)")));
        assert!(!is(
            None,
            Some("victory host list 70 (debug layer indirect)")
        ));
        assert!(!is(None, Some("victory host list 7 debug layer")));
        assert!(!is(None, Some("victory host list 7(")));
        assert!(is(None, Some("victory host list 7")));
        assert_eq!(list_name(70), "victory host list 70");
    }

    /// The pointers of one list: the interface pointers it answers with
    /// are all there, and another list's are not.
    #[test]
    fn a_list_knows_every_pointer_it_answers_with() {
        // SAFETY: plain device and list creation on the software adapter.
        unsafe {
            let Ok(adapter) = warp_adapter() else { return };
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                return;
            }
            let device = device.unwrap();
            // An open list holds its allocator: one each.
            let make = || -> ID3D12GraphicsCommandList {
                let allocator: ID3D12CommandAllocator = device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .unwrap();
                device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                    .unwrap()
            };
            let (a, b) = (make(), make());
            let pointers = identities(&a);
            assert!(pointers.contains(&(a.as_raw() as usize)));
            let unknown = a.cast::<windows::core::IUnknown>().unwrap();
            assert!(pointers.contains(&(unknown.as_raw() as usize)));
            let command_list = a.cast::<ID3D12CommandList>().unwrap();
            assert!(pointers.contains(&(command_list.as_raw() as usize)));
            let other = identities(&b);
            assert!(pointers.iter().all(|p| !other.contains(p)));
            // As a node: the same object by any of its pointers; a node
            // naming the other list by pointer and our name still matches.
            let name = list_name(3);
            let is = |pointer, text| node_is_list(pointer, text, &pointers, &name);
            assert!(is(Some(command_list.as_raw() as usize), None));
            assert!(!is(Some(b.as_raw() as usize), None));
            assert!(is(Some(b.as_raw() as usize), Some(&name)));
        }
    }

    /// A node as the runtime gives it, built by hand: `HostList::is_node`
    /// reads the pointer and the copied name, and the name alone finds a
    /// list the runtime records under another object.
    #[test]
    fn is_node_reads_the_name_the_runtime_copied() {
        let Some(host) = host() else { return };
        let Ok(list) = host.new_list() else { return };
        let mut wide: Vec<u16> = list_name(list.id).encode_utf16().collect();
        wide.push(0);
        let mut node = D3D12_AUTO_BREADCRUMB_NODE::default();
        assert!(!list.is_node(&node), "an empty node is no list");
        node.pCommandListDebugNameW = windows::core::PCWSTR(wide.as_ptr());
        assert!(list.is_node(&node), "found by its name alone");
        let mut other: Vec<u16> = list_name(list.id + 1).encode_utf16().collect();
        other.push(0);
        node.pCommandListDebugNameW = windows::core::PCWSTR(other.as_ptr());
        assert!(!list.is_node(&node), "another list's name is no match");
        // With the debug layer: our name and the layer's note, in either
        // name field; and a list whose number only starts with ours is not it.
        let note = std::ffi::CString::new(format!("{} (debug layer indirect)", list_name(list.id)))
            .unwrap();
        node.pCommandListDebugNameW = windows::core::PCWSTR::null();
        node.pCommandListDebugNameA = note.as_ptr().cast();
        assert!(
            list.is_node(&node),
            "found by its ANSI name with the layer's note"
        );
        let longer =
            std::ffi::CString::new(format!("{}0 (debug layer indirect)", list_name(list.id)))
                .unwrap();
        node.pCommandListDebugNameA = longer.as_ptr().cast();
        assert!(!list.is_node(&node), "a number that only starts with ours is no match");
    }
}

/// A list's buffer of clamped indirect arguments, with its width, and whether
/// an execution left it readable as arguments (`COMMON` otherwise; Marvisak PR #3307).
#[derive(Default)]
struct Arguments {
    buffer: Option<(ID3D12Resource, u64)>,
    readable: bool,
}

/// One async-compute mesh-fallback batch split inside a [`HostList`] (`async_mesh`).
pub(crate) struct AsyncStep {
    /// Closed `DIRECT` command list holding work recorded before this async batch.
    pub(crate) direct_before: (ID3D12CommandAllocator, ID3D12GraphicsCommandList),
    /// Whether `direct_before` recorded any GPU buffer/UAV write, dispatch, or clear.
    pub(crate) had_uav_write: bool,
    /// Closed `COMPUTE` command list holding Phase 1 (`ConvertMerge`) + Phase 2 (`f.compute`).
    pub(crate) compute: (ID3D12CommandAllocator, ID3D12GraphicsCommandList),
    /// Scratch buffers `(resource, size)` dedicated to this async batch, returned on reset/drop.
    pub(crate) bufs: Vec<(ID3D12Resource, u64)>,
}

struct PooledCmdList(ID3D12CommandAllocator, ID3D12GraphicsCommandList);
// SAFETY: D3D12 command allocators and closed command lists are free-threaded when idle.
unsafe impl Send for PooledCmdList {}

static ASYNC_DIRECT_POOL: Mutex<Vec<PooledCmdList>> = Mutex::new(Vec::new());
static ASYNC_COMPUTE_POOL: Mutex<Vec<PooledCmdList>> = Mutex::new(Vec::new());
const ASYNC_CMD_POOL_CAP: usize = 96;

struct AsyncQueues {
    compute_queue: ID3D12CommandQueue,
    d2c_fence: ID3D12Fence,
    d2c_val: std::sync::atomic::AtomicU64,
    c2d_fence: ID3D12Fence,
    c2d_val: std::sync::atomic::AtomicU64,
}
// SAFETY: D3D12 queues and fences are free-threaded.
unsafe impl Send for AsyncQueues {}
// SAFETY: as above.
unsafe impl Sync for AsyncQueues {}

/// Whether GPU command timing is currently active (live or env).
pub(crate) fn timing_active() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        timing()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        false
    }
}

/// Takes a power-of-two UAV buffer (`>= 64 KiB`) in `COMMON` state for an `async_mesh`
/// sub-batch, reusing `MESH_SPARE` chunks when sharing is active.
pub(crate) fn take_async_uav_buffer(len: u64) -> Option<(ID3D12Resource, u64)> {
    let size = len.max(64 << 10).next_power_of_two();
    if mesh_share()
        && let Some(c) = MESH_SPARE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take(size)
    {
        return Some((c.0, size));
    }
    let buffer = host()?.uav_buffer(size)?;
    name(&buffer, || format!("async mesh scratch {size:#x}"));
    MESH_SCRATCH_TOTAL.fetch_add(size, Ordering::Relaxed);
    Some((buffer, size))
}

pub(crate) fn give_async_uav_buffers(bufs: Vec<(ID3D12Resource, u64)>) {
    if bufs.is_empty() {
        return;
    }
    if !mesh_share() {
        let freed: u64 = bufs.iter().map(|(_, s)| *s).sum();
        drop(bufs);
        MESH_SCRATCH_TOTAL.fetch_sub(freed, Ordering::Relaxed);
        return;
    }
    let most = mesh_spare_most();
    let mut freed = 0u64;
    let mut dropped = Vec::new();
    {
        let mut spare = MESH_SPARE.lock().unwrap_or_else(|e| e.into_inner());
        for (chunk, size) in bufs {
            if let Some(back) = spare.give(SpareMeshChunk(chunk), size, most) {
                freed += size;
                dropped.push(back);
            }
        }
    }
    drop(dropped);
    MESH_SCRATCH_TOTAL.fetch_sub(freed, Ordering::Relaxed);
}

/// A host command list and its allocator, always used together.
pub(crate) struct HostList {
    /// Replaced on reset when large or after [`allocator_renew_every`] resets,
    /// because D3D12 `ID3D12CommandAllocator::Reset` never shrinks its high-water
    /// memory (avatarmanz found ~9 GB in command allocators).
    allocator: Mutex<ID3D12CommandAllocator>,
    pub(crate) list: rec::Rec,
    /// Resets since `allocator` was created.
    resets: std::sync::atomic::AtomicU64,
    /// Work for submission time, in recorded order.
    deferred: Mutex<Deferred>,
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset.
    scratch: Mutex<Scratch>,
    /// Default-heap GPU scratch memory for `gpu_root_cbv=1` aligned copies.
    gpu_scratch: Mutex<GpuScratch>,
    /// Shader-writable memory for what mesh programs run as compute write
    /// (see [`HostList::mesh_scratch`]), reused after a reset.
    mesh_scratch: Mutex<MeshScratch>,
    /// Host texture states the list assumes, by host copy: at its start and
    /// at its end. Lists are recorded on many threads and run in submission
    /// order, so the transitions from a texture's real state are made at
    /// submission, in `prelude`. Holding the copies keeps every texture the
    /// list names alive until it is reset, even if the title releases the
    /// resource first.
    states: Mutex<States>,
    /// Depth textures with a writable twin the list uses (`crate::twin`),
    /// by host copy: the side its first use needs and the side it leaves
    /// newer.
    twins: Mutex<std::collections::HashMap<usize, crate::twin::Use>>,
    /// A copy of ours replaced the list's compute root signature and
    /// pipeline: draws and dispatches set theirs again.
    rebind: std::sync::atomic::AtomicBool,
    /// A list of ours (uploads), whose uses are no use of the title's
    /// (`crate::resource::evict`).
    ours: std::sync::atomic::AtomicBool,
    /// The draw or dispatch being recorded runs a program using title
    /// memory ([`HostList::writer_uses_memory`]).
    memory_writer: std::sync::atomic::AtomicBool,
    /// Monotonically bumped on reset, title-memory writes (`defer_copy`/`defer`),
    /// and any actual texture state transition or depth-twin route so
    /// `draw::State`'s per-list `readable_seen` cache invalidates safely.
    state_epoch: std::sync::atomic::AtomicU64,
    /// The list that runs those transitions just before this one.
    prelude: (Mutex<ID3D12CommandAllocator>, ID3D12GraphicsCommandList),
    /// Prelude recordings since `prelude.0` was created.
    prelude_resets: std::sync::atomic::AtomicU64,
    /// Detached from its title `List` (early reset or list release) and owned
    /// solely by the held queue until `list::recycle` (diagnostics).
    detached: std::sync::atomic::AtomicBool,
    /// The pipelines the list binds, for reports of slow submissions.
    pipelines: Mutex<std::collections::BTreeSet<String>>,
    /// Which list this is, for the name that tells it apart in device-removed
    /// data (see [`HostList::is_node`]).
    id: u64,
    /// The work its indirect executions may still do (`indirect`): a
    /// shader-writable word, zeroed when the list is submitted.
    budget: OnceLock<Option<(ID3D12Resource, usize)>>,
    /// Separate budget word for `COMPUTE`-queue `async_mesh` passes so `DIRECT`
    /// and `COMPUTE` never touch the same UAV resource concurrently.
    async_budget: OnceLock<Option<(ID3D12Resource, usize)>>,
    /// Whether the current open `DIRECT` piece recorded any GPU UAV write/dispatch/clear.
    uav_written: std::sync::atomic::AtomicBool,
    /// Ordered `async_mesh` split steps recorded into this list.
    async_steps: Mutex<Vec<AsyncStep>>,
    /// Clamped indirect arguments (`crate::indirect`), reused by each
    /// execution in turn; replaced by a bigger one when too small.
    arguments: Mutex<Arguments>,
    /// The host pipeline last kept by [`HostList::holds_pipeline`] (Marvisak PR #3307).
    kept_pipeline: std::sync::atomic::AtomicUsize,
    /// The texts of the markers `note_op` set, in order (for device-removed
    /// data without marker texts), with the host GPU range a copy reads.
    #[cfg(feature = "diagnostics")]
    notes: Mutex<Vec<Note>>,
    /// In a frame `crate::capture` lists: the textures the list renders to
    /// or writes, and the pipeline that first wrote each (diagnostics).
    #[cfg(feature = "diagnostics")]
    targets: Mutex<Vec<(usize, String)>>,
    /// With `VICTORY_GPU_TIMING`: a GPU timestamp before each noted command
    /// and at the end, and where they are read back.
    #[cfg(feature = "diagnostics")]
    stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
}

// SAFETY: D3D12 objects are free-threaded; a host list is recorded by the
// title list's one recording thread, then run by one submission at a time
// (the queues hold it between, `crate::hold`).
unsafe impl Send for HostList {}
// SAFETY: as above.
unsafe impl Sync for HostList {}

/// Timestamps per list (diagnostics); commands past them are not timed.
#[cfg(feature = "diagnostics")]
const STAMPS: u32 = 4096;

/// A marker's text and the host range its command reads (diagnostics).
#[cfg(feature = "diagnostics")]
type Note = (String, Option<(u64, u64)>);

type States = std::collections::HashMap<
    usize,
    (u32, u32, std::sync::Arc<crate::resource::HostTexture>),
>;

/// Whether device-removed data is on (`VICTORY_D3D12_DRED`, diagnostics
/// builds).
pub(crate) fn dred_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_DRED"))
}

/// Whether each list of a submission runs and is timed on its own, slow
/// ones logged with their commands (`VICTORY_GPU_TIMING`, diagnostics
/// builds; the commands are noted with `VICTORY_D3D12_DRED` on).
#[cfg(feature = "diagnostics")]
fn timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // (rx580-main-fps) Also live (`gpu_timing`, Ctrl+Alt+9 in the box).
    *ON.get_or_init(|| crate::switch::on("VICTORY_GPU_TIMING")) || crate::live::gpu_timing()
}

/// (rx580-main-fps) The costliest GPU commands per frame from the last
/// timing line, for the in-game box: (ms per frame, kind and pipeline),
/// and the commands' total.
#[cfg(feature = "diagnostics")]
pub(crate) static GPU_TOP: Mutex<(f64, Vec<(f64, String)>)> = Mutex::new((0.0, Vec::new()));

/// Names a host object for the device-removed report, which names the
/// allocations a page fault hit (only with device-removed data on).
pub(crate) fn name(object: &impl Interface, text: impl FnOnce() -> String) {
    if dred_on()
        && let Ok(object) = object.cast::<ID3D12Object>()
    {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text())) };
    }
}

/// The id of the next host list (see [`HostList::is_node`]).
static NEXT_LIST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
/// Live [`HostList`] objects, total created, and command allocators renewed
/// (main and prelude) for the video-memory line.
static LISTS_ALIVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LISTS_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ALLOCATORS_RENEWED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PRELUDE_ALLOCATORS_RENEWED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Renew a command allocator on reset when a list's scratch reaches this
/// many MiB (`VICTORY_ALLOCATOR_RENEW_MB`, default 64; 0 disables all
/// allocator renewal, including periodic).
fn allocator_renew_mb() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("VICTORY_ALLOCATOR_RENEW_MB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(64)
    })
}

/// Also renew an allocator after this many resets even on smaller lists
/// (`VICTORY_ALLOCATOR_RENEW_EVERY`, default 16; 0 = size/complexity only).
fn allocator_renew_every() -> u64 {
    static EVERY: OnceLock<u64> = OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("VICTORY_ALLOCATOR_RENEW_EVERY")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(16)
    })
}

impl Drop for HostList {
    fn drop(&mut self) {
        self.recycle_async_steps();
        LISTS_ALIVE.fetch_sub(1, Ordering::Relaxed);
    }
}

/// The name a host list gets with device-removed data on.
fn list_name(id: u64) -> String {
    format!("victory host list {id}")
}

/// The pointers one of our list objects answers to: its own and the one each
/// interface a runtime may record it by gives (COM identity is the
/// `IUnknown` one). Only our live object is queried: a node of the
/// device-removed data may name a list that is long released, so its pointer
/// is compared and never dereferenced.
fn identities(list: &impl Interface) -> Vec<usize> {
    let mut found = vec![list.as_raw() as usize];
    let mut add = |pointer: Option<*mut core::ffi::c_void>| {
        if let Some(pointer) = pointer {
            found.push(pointer as usize);
        }
    };
    add(list
        .cast::<windows::core::IUnknown>()
        .ok()
        .map(|i| i.as_raw()));
    add(list.cast::<ID3D12Object>().ok().map(|i| i.as_raw()));
    add(list.cast::<ID3D12DeviceChild>().ok().map(|i| i.as_raw()));
    add(list.cast::<ID3D12CommandList>().ok().map(|i| i.as_raw()));
    found.sort_unstable();
    found.dedup();
    found
}

/// Whether a node of the device-removed data is a list: by pointer, or by the
/// name the runtime copied when the list was submitted. With the debug layer
/// on, the object we hold is its wrapper and the runtime records another
/// one, so no pointer of ours matches, and it appends its own note to our
/// name ("victory host list 158 (debug layer indirect)"). The name matches
/// exactly or followed by " (": never as the start of another number.
fn node_is_list(
    node_pointer: Option<usize>,
    node_name: Option<&str>,
    pointers: &[usize],
    name: &str,
) -> bool {
    node_pointer.is_some_and(|p| pointers.contains(&p))
        || node_name.is_some_and(|n| {
            n == name
                || n.strip_prefix(name)
                    .is_some_and(|rest| rest.starts_with(" ("))
        })
}

/// Upload chunks handed out front to back: the chunks, the one in use and
/// the bytes used in it.
#[derive(Default)]
struct Scratch {
    chunks: Vec<ScratchChunk>,
    current: usize,
    used: u64,
}

// SAFETY: the chunk pointers are persistent mappings of upload buffers.
unsafe impl Send for Scratch {}

const SCRATCH_CHUNK: u64 = 4 << 20;
const FIRST_SCRATCH_CHUNK: u64 = 64 << 10;

struct ScratchChunk {
    _buffer: ID3D12Resource,
    mapped: usize,
    gpu: u64,
    capacity: u64,
}

#[derive(Default)]
struct GpuScratch {
    chunks: Vec<GpuScratchChunk>,
    current: usize,
    used: u64,
}

struct GpuScratchChunk {
    buffer: ID3D12Resource,
    gpu: u64,
    capacity: u64,
    state: D3D12_RESOURCE_STATES,
}

/// Things of some sizes that nothing holds now, kept for whoever next asks
/// for one of the same size.
struct Spare<T> {
    kept: Vec<(T, u64)>,
    bytes: u64,
}

impl<T> Spare<T> {
    const fn new() -> Self {
        Spare { kept: Vec::new(), bytes: 0 }
    }

    /// A kept thing of `size` bytes, the one given last.
    fn take(&mut self, size: u64) -> Option<T> {
        let at = self.kept.iter().rposition(|(_, s)| *s == size)?;
        self.bytes -= size;
        Some(self.kept.remove(at).0)
    }

    /// Keeps `thing` (`size` bytes) unless that takes the kept bytes past
    /// `most`: then it comes back.
    fn give(&mut self, thing: T, size: u64, most: u64) -> Option<T> {
        if self.bytes + size > most {
            return Some(thing);
        }
        self.bytes += size;
        self.kept.push((thing, size));
        None
    }
}

/// Default-heap memory a list's mesh fallback draws write and read: per
/// [`ScratchPool`], chunks handed out in order, each draw getting a region
/// of its own (see [`HostList::mesh_scratch`]).
#[derive(Default)]
struct MeshScratch {
    pools: [Pool; 2],
}

/// Which memory a mesh fallback draw asks for: what the mesh program writes,
/// or the commands an indirect draw executes. Kept apart because a draw
/// moves the chunks it uses between states, and an indirect draw reads its
/// commands (indirect arguments) while it writes its data (UAV).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ScratchPool {
    Data = 0,
    Commands = 1,
}

/// Chunks (buffer, size, bytes used since the reset, used as a UAV since the
/// reset) and the chunk being filled.
#[derive(Default)]
struct Pool {
    chunks: Vec<(ID3D12Resource, u64, u64, bool)>,
    current: usize,
}

/// A list's first mesh fallback chunk: small, since every list that makes
/// one fallback draw keeps its chunks, and a frame has dozens of lists (with
/// 64 MiB each from the start, an 8 GB card ran out of memory, #961).
const MESH_CHUNK_FIRST: u64 = 1 << 20;
/// Each further chunk of a list doubles, up to this; bigger regions get a
/// chunk of their own (a power of two, kept for later draws).
const MESH_CHUNK: u64 = 64 << 20;
/// What a list's pool may hold before it reuses its chunks from the start
/// rather than make more. Reuse is safe because each fallback draw ends
/// with its chunks moved from read back to UNORDERED_ACCESS, which waits
/// for the draw's reads before any later write; without it, a list of many
/// indirect mesh draws (each reserving its worst case) ran an 8 GB card out
/// of memory (#961).
const MESH_POOL_BUDGET: u64 = 64 << 20;

/// (rx580) The budget in use: `VICTORY_MESH_POOL_MB` (1 to 64, default 64 =
/// [`MESH_POOL_BUDGET`]); each list has two pools and keeps them.
fn mesh_pool_budget() -> u64 {
    // (rx580-main-fps) Live (`mesh_pool_mb`, Ctrl+Alt+3 in the box): small
    // pools end mesh batches early ("pool would wrap").
    #[cfg(feature = "diagnostics")]
    if let Some(mb) = crate::live::mesh_pool_mb() {
        return mb << 20;
    }
    static B: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *B.get_or_init(|| {
        let mb = std::env::var("VICTORY_MESH_POOL_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(64, |m| m.clamp(1, 64));
        tracing::info!(mb, "mesh fallback pool budget per list and pool");
        mb << 20
    })
}

/// (rx580) Mesh fallback scratch made so far, over every list (bytes).
static MESH_SCRATCH_TOTAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// (rx580) Pools that made at least one chunk (≈ lists with fallback draws).
static MESH_SCRATCH_POOLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// (rx580) Whether lists share their mesh fallback chunks: a list gives its
/// chunks back when it is reset (every submission of it has run) or dropped,
/// and the next list that needs a chunk of that size takes one of them.
/// Before, every list kept its chunks (card memory) for as long as it lived:
/// 672 lists held 4.1 GB of an 8 GB card's 7.4 GB budget after seven
/// minutes of the world, the rest moved into the PC's memory, and the
/// driver failed (0x887A0020) once 12.3 GB of that was in use (five runs).
/// `VICTORY_MESH_SHARE=0`: kept by their list, as before.
fn mesh_share() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    !cfg!(test) && *ON.get_or_init(|| std::env::var_os("VICTORY_MESH_SHARE").is_none_or(|v| v != "0"))
}

/// (rx580) The bytes of mesh fallback chunks no list holds that are kept for
/// later lists, at most (`VICTORY_MESH_SPARE_MB`, default 512); past it a
/// given chunk is freed.
fn mesh_spare_most() -> u64 {
    static B: OnceLock<u64> = OnceLock::new();
    *B.get_or_init(|| {
        let mb = std::env::var("VICTORY_MESH_SPARE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(512);
        tracing::info!(mb, share = mesh_share(), "mesh fallback chunks shared between lists, spare kept at most");
        mb << 20
    })
}

/// (rx580) A mesh fallback chunk no list holds.
struct SpareMeshChunk(ID3D12Resource);
// SAFETY: D3D12 resources are free-threaded; a spare chunk is not in use.
unsafe impl Send for SpareMeshChunk {}

/// (rx580) Mesh fallback chunks no list holds (in COMMON: buffers decay to it
/// once the submission that used them has run).
static MESH_SPARE: Mutex<Spare<SpareMeshChunk>> = Mutex::new(Spare::new());

/// A region of a list's mesh fallback memory.
pub(crate) struct ScratchRegion {
    pub(crate) buffer: ID3D12Resource,
    /// Byte offset of the region in `buffer`.
    pub(crate) offset: u64,
    /// The list uses `buffer` for the first time since its reset: it is in
    /// COMMON (new, or decayed after the list last ran) and must move to
    /// UNORDERED_ACCESS first. Otherwise it is in UNORDERED_ACCESS.
    pub(crate) first: bool,
}

impl Pool {
    /// A region of at least `len` bytes; `make` makes a chunk of a size.
    /// With `allow_wrap == false`, returns `None` instead of wrapping `used = 0`
    /// so a batched caller can flush earlier draws before reusing offsets.
    fn region(
        &mut self,
        len: u64,
        allow_wrap: bool,
        budget_override: Option<u64>,
        make: impl FnOnce(u64) -> Option<ID3D12Resource>,
    ) -> Option<ScratchRegion> {
        let len = len.max(16).next_multiple_of(256);
        // The chunk being filled, else the next one big enough (chunks past
        // the current one are unused since the reset), else a new one.
        let mut at = self.current;
        while at < self.chunks.len() {
            let (_, size, used, _) = &self.chunks[at];
            if used + len <= *size {
                break;
            }
            at += 1;
        }
        if at == self.chunks.len() {
            let base = if cfg!(test) { MESH_POOL_BUDGET } else { mesh_pool_budget() };
            let budget = budget_override.map_or(base, |b| b.max(base));
            let doubled = MESH_CHUNK_FIRST << self.chunks.len().min(16);
            let size = doubled.min(MESH_CHUNK).min(budget.max(MESH_CHUNK_FIRST)).max(len.next_power_of_two());
            let held: u64 = self.chunks.iter().map(|c| c.1).sum();
            let fits = self.chunks.iter().position(|c| len <= c.1);
            match fits {
                // Over the budget: start again in the first chunk that holds
                // it (its earlier regions are done with, see the budget).
                Some(first) if held + size > budget => {
                    if !allow_wrap {
                        return None;
                    }
                    for (_, _, used, _) in &mut self.chunks {
                        *used = 0;
                    }
                    at = first;
                }
                _ => {
                    use std::sync::atomic::Ordering::Relaxed;
                    // (rx580) a chunk another list gave back, else a new one
                    let spare = if mesh_share() {
                        MESH_SPARE.lock().unwrap_or_else(|e| e.into_inner()).take(size).map(|c| c.0)
                    } else {
                        None
                    };
                    let chunk = match spare {
                        Some(chunk) => chunk,
                        None => {
                            let chunk = make(size)?;
                            if self.chunks.is_empty() {
                                MESH_SCRATCH_POOLS.fetch_add(1, Relaxed);
                            }
                            let before = MESH_SCRATCH_TOTAL.fetch_add(size, Relaxed);
                            // (rx580) a line per 256 MiB of scratch over all lists
                            if (before >> 28) != ((before + size) >> 28) {
                                tracing::info!(
                                    total_mb = (before + size) >> 20,
                                    pools = MESH_SCRATCH_POOLS.load(Relaxed),
                                    spare_mb = MESH_SPARE.lock().unwrap_or_else(|e| e.into_inner()).bytes >> 20,
                                    "mesh fallback scratch over all lists"
                                );
                            }
                            chunk
                        }
                    };
                    self.chunks.push((chunk, size, 0, false));
                }
            }
        }
        self.current = at;
        let (buffer, _, used, touched) = &mut self.chunks[at];
        let region = ScratchRegion {
            buffer: buffer.clone(),
            offset: *used,
            first: !*touched,
        };
        *used += len;
        *touched = true;
        Some(region)
    }

    fn reset(&mut self) {
        for (_, _, used, touched) in &mut self.chunks {
            (*used, *touched) = (0, false);
        }
        self.current = 0;
    }

    /// (rx580) After a reset with [`mesh_share`]: every chunk goes to
    /// [`MESH_SPARE`] for the next list, or is freed past
    /// [`mesh_spare_most`]. Only when nothing reads them any more (every
    /// submission of the list has run, or the list is dropped).
    fn give_back(&mut self) {
        self.current = 0;
        if self.chunks.is_empty() {
            return;
        }
        let most = mesh_spare_most();
        let mut freed = 0u64;
        let mut dropped = Vec::new();
        {
            let mut spare = MESH_SPARE.lock().unwrap_or_else(|e| e.into_inner());
            for (chunk, size, _, _) in self.chunks.drain(..) {
                if let Some(back) = spare.give(SpareMeshChunk(chunk), size, most) {
                    freed += size;
                    dropped.push(back);
                }
            }
        }
        // Released outside the lock.
        drop(dropped);
        MESH_SCRATCH_TOTAL.fetch_sub(freed, std::sync::atomic::Ordering::Relaxed);
    }
}

impl Drop for MeshScratch {
    fn drop(&mut self) {
        if mesh_share() {
            self.pools.iter_mut().for_each(Pool::give_back);
        }
    }
}

/// One piece of submission-time work, in recorded order.
enum Step {
    /// A copy into title memory (destination, source, bytes): the title's
    /// buffer copies, which later refreshes must see.
    Copy(usize, usize, usize),
    /// A copy of title memory into the list's own upload memory.
    Fill(usize, usize, usize),
    /// Brings a range (address, bytes) of a buffer's host copy up to date:
    /// once per submission, whichever lists ask, until a `Copy` or `Run`
    /// intervenes.
    Refresh(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Work that may write title memory.
    Run(Box<dyn Fn() + Send>),
    /// Work that writes host memory only.
    Host(Box<dyn Fn() + Send>),
    /// Shaders write a range (address, bytes) of a buffer's host copy;
    /// whether they mark the pages they write (no snapshot then), and
    /// whether their program uses title memory (then the range is withheld
    /// when such a list misses, `crate::memory::withholding`).
    GpuWrite(std::sync::Arc<crate::shadow::Shadow>, usize, usize, bool, bool),
    /// Brings a texture's staging buffer up to date: once per submission,
    /// whichever lists sample it, until a `Copy` or `Run` intervenes.
    Texture(std::sync::Arc<crate::texture::Staging>, std::sync::Arc<crate::resource::HostTexture>),
    /// Brings every buffer range a view heap's views reach up to date
    /// (`crate::bindless`).
    Heap(std::sync::Arc<crate::bindless::Viewed>),
    /// Shaders read title memory through a view heap's page table (the
    /// heap's key, `crate::memory`): the table names every copy, each
    /// brought up to date.
    Memory(usize),
}

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
#[derive(Default)]
struct Deferred {
    /// Destination, source, bytes.
    copies: Vec<Step>,
    uploads: Vec<ID3D12Resource>,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    kept: Vec<windows::core::IUnknown>,
    /// Raw COM pointers already in `kept`, so repeated draws in the same list
    /// skip redundant `QueryInterface`/`AddRef`/`Release` in [`HostList::keep`].
    kept_ptrs: std::collections::HashSet<usize>,
    /// Buffer ranges refreshed since the last title copy (host copy,
    /// address, bytes): refreshing them again would find the same bytes.
    refreshed: std::collections::HashSet<(usize, usize, usize)>,
    /// Buffer ranges already declared as GPU-written since the last title copy
    /// (`VICTORY_DECLARE_ONCE`): `(shadow, address, len, marked, memory)`.
    gpu_written: std::collections::HashSet<(usize, usize, usize, bool, bool)>,
    /// Textures whose contents the list brings up to date.
    textures: std::collections::HashSet<usize>,
    /// Bottom-of-pipe writes, done once the list has run: address, what,
    /// bytes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// The memory values the list waits for before it starts (a list the
    /// title records with a wait after commands is cut there,
    /// `crate::list`).
    waits: Vec<crate::hold::ValueWait>,
    /// Whether a step zeroes the indirect-work budget.
    budget_zeroed: bool,
    /// Whether a submission's deferred `Host` zeroed the async budget buffer.
    async_budget_zeroed: bool,
    /// Work done once the list has run, before the bottom-of-pipe writes
    /// (title memory shaders wrote at addresses they computed goes back).
    after: Vec<Box<dyn Fn() + Send>>,
    /// Asked once the list has run, before anything goes back: whether its
    /// shaders read title memory with no copy (`crate::memory`); then what
    /// they wrote through views does not go back either.
    missed: Vec<Box<dyn Fn() -> bool + Send>>,
}

impl Host {
    /// Whether the host runs mesh shaders at shader model 6.6 (translated
    /// mesh shaders need both); logged once.
    pub(crate) fn mesh_shaders(&self) -> bool {
        static MESH: OnceLock<bool> = OnceLock::new();
        *MESH.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL_6_6,
            };
            // SAFETY: each query writes its own structure of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS7,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
                    && self
                        .device
                        .CheckFeatureSupport(
                            D3D12_FEATURE_SHADER_MODEL,
                            (&raw mut model).cast(),
                            size_of_val(&model) as u32,
                        )
                        .is_ok()
            };
            let mesh = ok
                && options.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
                && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
            tracing::info!(mesh, "host mesh shader support");
            mesh
        })
    }

    /// Whether the host runs 64-bit atomics on typed resources in the
    /// descriptor heap (translated 64-bit image atomics); logged once.
    pub(crate) fn heap_atomics64(&self) -> bool {
        static ATOMICS: OnceLock<bool> = OnceLock::new();
        *ATOMICS.get_or_init(|| {
            let mut typed = D3D12_FEATURE_DATA_D3D12_OPTIONS9::default();
            let mut heap = D3D12_FEATURE_DATA_D3D12_OPTIONS11::default();
            // SAFETY: each query writes its own structure of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS9,
                        (&raw mut typed).cast(),
                        size_of_val(&typed) as u32,
                    )
                    .is_ok()
                    && self
                        .device
                        .CheckFeatureSupport(
                            D3D12_FEATURE_D3D12_OPTIONS11,
                            (&raw mut heap).cast(),
                            size_of_val(&heap) as u32,
                        )
                        .is_ok()
            };
            let atomics = ok
                && typed.AtomicInt64OnTypedResourceSupported.as_bool()
                && heap.AtomicInt64OnDescriptorHeapResourceSupported.as_bool();
            tracing::info!(atomics, "host 64-bit atomics on typed heap resources");
            atomics
        })
    }

    /// Whether mesh pipelines run their mesh program as compute and draw
    /// what it wrote with a vertex shader (issue #3): on hosts without mesh
    /// shaders, or everywhere with `VICTORY_MESH_FALLBACK=1` (to compare).
    pub(crate) fn mesh_fallback(&self) -> bool {
        static FALLBACK: OnceLock<bool> = OnceLock::new();
        *FALLBACK.get_or_init(|| {
            let forced = std::env::var("VICTORY_MESH_FALLBACK").is_ok_and(|v| v == "1");
            let fallback = forced || !self.mesh_shaders();
            tracing::info!(fallback, forced, "mesh programs run as compute");
            fallback
        })
    }

    /// A new list, open for recording.
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        // SAFETY: plain object creation.
        unsafe {
            let allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &allocator,
                None,
            )?;
            let prelude_allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let prelude: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &prelude_allocator,
                None,
            )?;
            prelude.Close()?;
            let id = NEXT_LIST.fetch_add(1, Ordering::Relaxed);
            name(&list, || list_name(id));
            LISTS_ALIVE.fetch_add(1, Ordering::Relaxed);
            LISTS_MADE.fetch_add(1, Ordering::Relaxed);
            Ok(HostList {
                allocator: Mutex::new(allocator),
                list: rec::Rec::new(list),
                resets: std::sync::atomic::AtomicU64::new(0),
                deferred: Mutex::default(),
                scratch: Mutex::default(),
                gpu_scratch: Mutex::default(),
                mesh_scratch: Mutex::default(),
                states: Mutex::default(),
                twins: Mutex::default(),
                rebind: false.into(),
                ours: false.into(),
                memory_writer: false.into(),
                state_epoch: std::sync::atomic::AtomicU64::new(1),
                prelude: (Mutex::new(prelude_allocator), prelude),
                prelude_resets: std::sync::atomic::AtomicU64::new(0),
                detached: false.into(),
                pipelines: Mutex::default(),
                id,
                budget: OnceLock::new(),
                async_budget: OnceLock::new(),
                uav_written: false.into(),
                async_steps: Mutex::default(),
                arguments: Mutex::default(),
                kept_pipeline: std::sync::atomic::AtomicUsize::new(0),
                #[cfg(feature = "diagnostics")]
                notes: Mutex::default(),
                #[cfg(feature = "diagnostics")]
                targets: Mutex::default(),
                #[cfg(feature = "diagnostics")]
                stamps: OnceLock::new(),
            })
        }
    }

    /// Lazy `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue and cross-queue fences (`async_mesh`).
    fn async_queues(&self) -> Option<&'static AsyncQueues> {
        static QUEUES: OnceLock<Option<AsyncQueues>> = OnceLock::new();
        QUEUES
            .get_or_init(|| {
                // SAFETY: plain queue and fence creation on our device.
                unsafe {
                    let compute_queue: ID3D12CommandQueue =
                        self.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                            Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                            ..Default::default()
                        }).ok()?;
                    let d2c_fence: ID3D12Fence =
                        self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                    let c2d_fence: ID3D12Fence =
                        self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                    tracing::info!("async compute queue ready (async_mesh)");
                    Some(AsyncQueues {
                        compute_queue,
                        d2c_fence,
                        d2c_val: std::sync::atomic::AtomicU64::new(0),
                        c2d_fence,
                        c2d_val: std::sync::atomic::AtomicU64::new(0),
                    })
                }
            })
            .as_ref()
    }

    pub(crate) fn ensure_async_queues(&self) -> bool {
        self.async_queues().is_some()
    }

    fn take_async_cmd_list(
        &self,
        pool: &Mutex<Vec<PooledCmdList>>,
        kind: D3D12_COMMAND_LIST_TYPE,
        label: impl FnOnce() -> String,
    ) -> Option<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)> {
        if let Some(PooledCmdList(alloc, list)) =
            pool.lock().unwrap_or_else(|e| e.into_inner()).pop()
        {
            // SAFETY: idle pooled allocator and closed command list.
            let ok = unsafe { alloc.Reset().and_then(|()| list.Reset(&alloc, None)) }.is_ok();
            if ok {
                name(&list, label);
                return Some((alloc, list));
            }
        }
        // SAFETY: plain D3D12 allocator and command list creation.
        unsafe {
            let alloc: ID3D12CommandAllocator = self.device.CreateCommandAllocator(kind).ok()?;
            let list: ID3D12GraphicsCommandList =
                self.device.CreateCommandList(0, kind, &alloc, None).ok()?;
            name(&list, label);
            Some((alloc, list))
        }
    }

    /// Submits `runs` interleaving `async_mesh` `COMPUTE` lists on `compute_queue`
    /// overlapped with Phase 3 graphics lists on `self.queue`. Consecutive async
    /// steps with no intervening GPU UAV write share a single `d2c_fence` wait so
    /// GCN's ACE runs Phase 1+2 ahead while GFX rasterizes Phase 3.
    fn submit_runs_with_async_mesh(
        &self,
        runs: &[&HostList],
        preludes: &[Option<ID3D12CommandList>],
    ) {
        enum Piece {
            Direct {
                list: ID3D12CommandList,
                had_uav: bool,
            },
            Async {
                compute: ID3D12CommandList,
            },
        }
        let Some(aq) = self.async_queues() else {
            return;
        };
        let mut pieces: Vec<Piece> = Vec::with_capacity(runs.len() * 4);
        for (r, prelude) in runs.iter().zip(preludes) {
            if let Some(p) = prelude {
                pieces.push(Piece::Direct {
                    list: p.clone(),
                    had_uav: false,
                });
            }
            {
                let steps = r.async_steps.lock().unwrap_or_else(|e| e.into_inner());
                for s in steps.iter() {
                    if let Ok(dl) = s.direct_before.1.cast::<ID3D12CommandList>() {
                        pieces.push(Piece::Direct {
                            list: dl,
                            had_uav: s.had_uav_write,
                        });
                    }
                    if let Ok(cl) = s.compute.1.cast::<ID3D12CommandList>() {
                        pieces.push(Piece::Async { compute: cl });
                    }
                }
            }
            if let Ok(tail) = r.list.cast::<ID3D12CommandList>() {
                pieces.push(Piece::Direct {
                    list: tail,
                    had_uav: r.uav_written.load(Ordering::Relaxed),
                });
            }
        }

        let mut pending_direct: Vec<Option<ID3D12CommandList>> = Vec::new();
        // Always fence before the first async compute batch in a submission so
        // uploads, buffer copies, and prior submissions on `self.queue` settle first.
        let mut dirty_since_d2c = true;
        let mut total_batches = 0u64;
        let mut overlapped = 0u64;
        let mut idx = 0usize;
        while idx < pieces.len() {
            match &pieces[idx] {
                Piece::Direct { list, had_uav } => {
                    pending_direct.push(Some(list.clone()));
                    if *had_uav {
                        dirty_since_d2c = true;
                    }
                    idx += 1;
                }
                Piece::Async { compute: first_cs } => {
                    // Greedily gather `Async_0, [Directs_0], Async_1, ...` while no
                    // intervening `Direct` piece wrote a UAV/dispatch/clear.
                    let mut cs_group: Vec<ID3D12CommandList> = vec![first_cs.clone()];
                    let mut between_directs: Vec<Vec<Option<ID3D12CommandList>>> = Vec::new();
                    let mut scan = idx + 1;
                    loop {
                        let mut cur_directs: Vec<Option<ID3D12CommandList>> = Vec::new();
                        let mut hit_uav = false;
                        let mut cur = scan;
                        while let Some(Piece::Direct { list, had_uav }) = pieces.get(cur) {
                            if *had_uav {
                                hit_uav = true;
                                break;
                            }
                            cur_directs.push(Some(list.clone()));
                            cur += 1;
                        }
                        if !hit_uav
                            && let Some(Piece::Async { compute }) = pieces.get(cur)
                        {
                            between_directs.push(cur_directs);
                            cs_group.push(compute.clone());
                            scan = cur + 1;
                        } else {
                            break;
                        }
                    }

                    total_batches += cs_group.len() as u64;
                    if cs_group.len() > 1 {
                        overlapped += (cs_group.len() - 1) as u64;
                    }

                    // SAFETY: closed lists and valid queues/fences on `self.device`.
                    unsafe {
                        if !pending_direct.is_empty() {
                            self.queue.ExecuteCommandLists(&pending_direct);
                            pending_direct.clear();
                        }
                        if dirty_since_d2c {
                            let d_val = aq.d2c_val.fetch_add(1, Ordering::Relaxed) + 1;
                            let _ = self.queue.Signal(&aq.d2c_fence, d_val);
                            let _ = aq.compute_queue.Wait(&aq.d2c_fence, d_val);
                            dirty_since_d2c = false;
                        }
                        let mut c_vals: Vec<u64> = Vec::with_capacity(cs_group.len());
                        for cs in &cs_group {
                            aq.compute_queue.ExecuteCommandLists(&[Some(cs.clone())]);
                            let c_val = aq.c2d_val.fetch_add(1, Ordering::Relaxed) + 1;
                            let _ = aq.compute_queue.Signal(&aq.c2d_fence, c_val);
                            c_vals.push(c_val);
                        }
                        for (j, c_val) in c_vals.into_iter().enumerate() {
                            let _ = self.queue.Wait(&aq.c2d_fence, c_val);
                            if let Some(ds) = between_directs.get(j)
                                && !ds.is_empty()
                            {
                                self.queue.ExecuteCommandLists(ds);
                            }
                        }
                    }
                    idx = scan;
                }
            }
        }
        if !pending_direct.is_empty() {
            // SAFETY: closed direct command lists.
            unsafe {
                self.queue.ExecuteCommandLists(&pending_direct);
            }
        }
        crate::draw::note_async_overlapped(total_batches, overlapped);
    }

    /// The card's clock (`CARD_CLOCK_US`), created on first submission.
    fn card_clock(&self) -> Option<&'static CardClock> {
        static CLOCK: OnceLock<Option<CardClock>> = OnceLock::new();
        static WATCH: std::sync::Once = std::sync::Once::new();
        let clock = CLOCK
            .get_or_init(|| {
                // SAFETY: plain fence creation on our device.
                let fence: ID3D12Fence =
                    unsafe { self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
                Some(CardClock {
                    fence,
                    state: Mutex::new((0, None)),
                    sent: std::sync::Condvar::new(),
                })
            })
            .as_ref()?;
        WATCH.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("victory-card-clock".into())
                .spawn(move || card_clock_watch(clock));
        });
        Some(clock)
    }

    /// Notes that lists were just sent to `self.queue`, ending any GPU idle stretch.
    fn card_sent(&self) {
        let Some(clock) = self.card_clock() else {
            return;
        };
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        state.0 += 1;
        // SAFETY: our queue and the clock's fence.
        let _ = unsafe { self.queue.Signal(&clock.fence, state.0) };
        if let Some((since, worked_then)) = state.1.take() {
            CARD_CLOCK_US[0].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
            CARD_CLOCK_US[1].fetch_add(worked().saturating_sub(worked_then), Ordering::Relaxed);
        }
        drop(state);
        clock.sent.notify_one();
    }

    /// Whether a `one_flight` or `late_wait` submission is currently pending or landing.
    pub(crate) fn has_flight(&self) -> bool {
        if late_flying() {
            return true;
        }
        if !LAND_STARTED.load(Ordering::Acquire) {
            return false;
        }
        let s = FLIGHT_MU.lock().unwrap_or_else(|e| e.into_inner());
        s.pending.is_some() || s.landing
    }

    /// Waits until any in-flight `one_flight` or `late_wait` submission has
    /// finished on the GPU and settled (copy-back + bottom-of-pipe writes +
    /// list recycle).
    pub(crate) fn settle_flight(&self) {
        if late_flying() {
            self.settle_late(LATE_WHY_SYNC, 0, 0);
        }
        self.settle_one_flight();
    }

    fn settle_one_flight(&self) {
        if !LAND_STARTED.load(Ordering::Acquire) {
            return;
        }
        let started = Instant::now();
        let mut s = FLIGHT_MU.lock().unwrap_or_else(|e| e.into_inner());
        let mut waited = false;
        while s.pending.is_some() || s.landing {
            waited = true;
            s = FLIGHT_DONE.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        drop(s);
        if waited {
            stood(started);
        }
    }

    /// Settles all in-flight `late_wait` submissions because a queue is blocked
    /// on a `ValueWait` at `addr` not satisfied by any in-flight bottom-of-pipe write.
    pub(crate) fn settle_late_for_value(&self, addr: usize) {
        self.settle_late(LATE_WHY_VALUE, addr, 0);
    }

    /// Settles all in-flight `late_wait` submissions because a queue/title
    /// fence wait requires earlier GPU work to finish.
    pub(crate) fn settle_late_for_fence(&self, fence: usize) {
        self.settle_late(LATE_WHY_FENCE, fence, 0);
    }

    /// Settles all in-flight `late_wait` submissions with reason `why`.
    pub(crate) fn settle_late(&self, why: usize, addr: usize, len: usize) {
        if !late_flying() {
            return;
        }
        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let mut work = WorkGuard::enter();
        self.settle_late_locked(&mut submitted, &mut work, why, addr, len);
    }

    /// Called by `"victory late watch"` when GPU finished `target` with no newer
    /// flight pushed: settles under `self.submitted` only if `target` is still current.
    fn settle_late_if_target(&self, target: u64) {
        let settled = {
            let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
            let should = {
                let line = LATE_LINE.lock().unwrap_or_else(|e| e.into_inner());
                !line.items.is_empty() && line.target == target
            };
            if should {
                let mut work = WorkGuard::enter();
                self.settle_late_locked(&mut submitted, &mut work, LATE_WHY_DONE, 0, 0);
                true
            } else {
                false
            }
        };
        if settled {
            crate::queue::on_flight_landed();
        }
    }

    fn settle_late_locked(
        &self,
        submitted: &mut u64,
        work: &mut WorkGuard,
        why: usize,
        addr: usize,
        len: usize,
    ) {
        let (items, target) = {
            let mut line = LATE_LINE.lock().unwrap_or_else(|e| e.into_inner());
            if line.items.is_empty() {
                LATE_ACTIVE.store(false, Ordering::Release);
                return;
            }
            let items = std::mem::take(&mut line.items);
            line.written.clear();
            line.written_shadows.clear();
            line.lists = 0;
            let target = line.target;
            LATE_ACTIVE.store(false, Ordering::Release);
            (items, target)
        };
        let flights: Vec<&LateFlight> = items
            .iter()
            .filter_map(|i| match i {
                LateItem::Flight(f) => Some(f),
                _ => None,
            })
            .collect();
        let flight_count = flights.len() as u64;
        LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
        LATE_STATS[2].fetch_add(flight_count, Ordering::Relaxed);
        LATE_WHY_COUNT[why.min(LATE_WHY_N - 1)].fetch_add(1, Ordering::Relaxed);
        if !flights.is_empty() {
            let wait_at = Instant::now();
            // SAFETY: host fence and event owned by `self` under `self.submitted`.
            unsafe {
                match self.fence.SetEventOnCompletion(target, self.event) {
                    Ok(()) => {
                        work.pause();
                        WaitForSingleObject(self.event, INFINITE);
                        stood(wait_at);
                        work.resume();
                    }
                    Err(e) => tracing::warn!(error = %e, "late_wait fence wait failed"),
                }
            }
            let wait_us = wait_at.elapsed().as_micros() as u64;
            #[cfg(feature = "diagnostics")]
            if timeline::active() {
                let why_name = LATE_WHY_NAMES[why.min(LATE_WHY_N - 1)];
                timeline::event(
                    "gpu_wait",
                    wait_at,
                    format!("{why_name}@{addr:#x}+{len:#x} fl={flight_count}"),
                );
            }
            #[cfg(feature = "diagnostics")]
            let settle_cpu_t0 = Instant::now();
            #[cfg(feature = "diagnostics")]
            let _settle_scope = crate::copystat::StepScope::enter(
                crate::copystat::SubmitStep::SettleCopyBack as u8,
            );
            #[cfg(feature = "diagnostics")]
            let settle_flt0 = crate::copystat::page_faults();
            LATE_WHY_US[why.min(LATE_WHY_N - 1)].fetch_add(wait_us, Ordering::Relaxed);
            SUBMISSION_US[1].fetch_add(wait_us, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            if wait_us > 0 {
                let mut b = LATE_BLOCKERS.lock().unwrap_or_else(|e| e.into_inner());
                let entry = b
                    .get_or_insert_with(Default::default)
                    .entry((why, addr, len))
                    .or_insert((0, 0));
                entry.0 += 1;
                entry.1 += wait_us;
            }
            let all_runs: Vec<&HostList> = flights
                .iter()
                .flat_map(|f| {
                    f.uploads
                        .as_ref()
                        .map(|u| u.list())
                        .into_iter()
                        .chain(f.segments.iter().map(|s| &**s))
                })
                .collect();
            // SAFETY: plain device-removed query.
            if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                fail(format_args!(
                    "host GPU device removed after {flight_count} late_wait flights of {} lists{}{}",
                    all_runs.len(),
                    self.removal_data(&all_runs),
                    last_notes(&all_runs),
                ));
            }
            if vram_shadow_enabled() {
                self.readback_vram_for_runs(&all_runs, submitted);
            }
            // Deduplicated copy-back across all settled flights (once per marked
            // page / declared range, with exact `pending` refcount decrement).
            let copying = Instant::now();
            #[cfg(feature = "diagnostics")]
            let faults = crate::copystat::page_faults();
            let mut back: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, bool, u32, bool)> =
                Vec::new();
            let mut index: std::collections::HashMap<(usize, usize, usize), usize> =
                std::collections::HashMap::new();
            let missed: Vec<bool> = all_runs
                .iter()
                .map(|list| list.deferred().missed.iter().any(|check| check()))
                .collect();
            crate::memory::note_submission(missed.contains(&true));
            let withholding = crate::memory::withholding();
            for (list, &missed) in all_runs.iter().zip(&missed) {
                let deferred = list.deferred();
                let missed = missed || withholding && !deferred.missed.is_empty();
                for step in &deferred.copies {
                    if let Step::GpuWrite(shadow, address, len, marked, memory) = step {
                        let key = (std::sync::Arc::as_ptr(shadow) as usize, *address, *len);
                        let goes_back = !(missed && *memory);
                        match index.get(&key) {
                            Some(&i) => {
                                back[i].3 &= goes_back;
                                back[i].4 += 1;
                                back[i].5 &= *marked;
                            }
                            None => {
                                index.insert(key, back.len());
                                back.push((shadow.clone(), *address, *len, goes_back, 1, *marked));
                            }
                        }
                    }
                }
            }
            let held: Vec<(usize, usize, usize)> = back
                .iter()
                .filter(|b| !b.3)
                .map(|(s, a, n, ..)| (std::sync::Arc::as_ptr(s) as usize, *a, *n))
                .collect();
            for b in back.iter_mut().filter(|b| b.3) {
                let copy = std::sync::Arc::as_ptr(&b.0) as usize;
                b.3 = !held
                    .iter()
                    .any(|&(c, a, n)| c == copy && a < b.1 + b.2 && b.1 < a + n);
            }
            let withheld: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = back
                .iter()
                .filter(|b| !b.3)
                .map(|(s, a, n, ..)| (s.clone(), *a, *n))
                .collect();
            crate::shadow::copy_back_marks(&withheld, withholding);
            let read = crate::shadow::take_reads();
            if !read.is_empty() {
                crate::descriptor::make_read(&read);
            }
            crate::descriptor::flush_shown();
            let copy_sub = crate::watch::copy_sub();
            for (shadow, address, len, goes_back, count, all_marked) in &back {
                if *goes_back {
                    let written = shadow.copy_back_count(*address, *len, *count);
                    COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
                } else if copy_sub && *all_marked {
                    // Task L: `copy_back_marks` already called `drop_withheld(page, PAGE)`
                    // for every exact 64 KiB page written by shaders; do NOT retake the
                    // whole 24-174 MB declared range!
                    shadow.keep_writes_count(*address, *len, *count);
                    crate::memory::note_withheld(*len as u64);
                } else if copy_sub {
                    // Task L: unmarked withheld range — diff against `before` snapshot and
                    // retake ONLY the 64 KiB pieces the GPU actually modified.
                    shadow.keep_writes_diff_count(*address, *len, *count);
                    crate::memory::note_withheld(*len as u64);
                } else {
                    shadow.keep_writes_count(*address, *len, *count);
                    crate::memory::note_withheld(*len as u64);
                    crate::memory::drop_withheld(*address, *len);
                }
            }
            for list in &all_runs {
                for work_fn in &list.deferred().after {
                    work_fn();
                }
            }
            COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(
                crate::copystat::C::FaultsBack,
                crate::copystat::page_faults().saturating_sub(faults),
            );
            release_retired();
            crate::memory::on_late_settled();
            release_later(Box::new((back, withheld)));
            self.log_messages();
            crate::texture::recycle();
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::note_step_faults(
                    crate::copystat::SubmitStep::SettleCopyBack as u8,
                    crate::copystat::page_faults().saturating_sub(settle_flt0),
                );
                drop(_settle_scope);
                crate::copystat::submit_step(crate::copystat::SubmitStep::SettleCopyBack, settle_cpu_t0);
                if timeline::active() {
                    timeline::event("settle_cb", settle_cpu_t0, format!("fl={flight_count}"));
                }
            }
        }
        // Replay bottom-of-pipe writes and queue fence signals in exact original order,
        // and recycle every flight's host lists & upload lists.
        let mut keep_batches = Vec::new();
        for item in items {
            match item {
                LateItem::Flight(flight) => {
                    drop(flight.uploads);
                    flight.segments.into_iter().for_each(crate::list::recycle);
                    keep_batches.push((flight.batch, flight.heaps));
                }
                LateItem::Write(at, what, bytes) => {
                    what.write(at as *mut u8, bytes);
                }
                LateItem::Signal(f, value) => {
                    crate::fence::set(f as crate::object::This, value);
                    crate::fence::let_go(f as crate::object::This);
                }
            }
        }
        if !keep_batches.is_empty() {
            release_later(Box::new(keep_batches));
        }
    }

    /// If a `late_wait` or `one_flight` submission is currently in flight or
    /// landing, attaches `(fence, value)` to be signalled right after it settles;
    /// returns `false` if no flight is active (caller should signal immediately).
    pub(crate) fn attach_signal(&self, fence: usize, value: u64) -> bool {
        if LATE_ACTIVE.load(Ordering::Acquire) {
            let mut line = LATE_LINE.lock().unwrap_or_else(|e| e.into_inner());
            if !line.items.is_empty() {
                line.items.push(LateItem::Signal(fence, value));
                LATE_STATS[4].fetch_add(1, Ordering::Relaxed);
                return true;
            }
        }
        if !LAND_STARTED.load(Ordering::Acquire) {
            return false;
        }
        let mut s = FLIGHT_MU.lock().unwrap_or_else(|e| e.into_inner());
        if s.pending.is_some() || s.landing {
            s.signals.push((fence, value));
            true
        } else {
            false
        }
    }

    fn execute_segments_late(&self, segments: Vec<std::sync::Arc<HostList>>) {
        // Drain any leftover `one_flight` submission from before live toggle.
        self.settle_one_flight();
        ensure_late_watcher();
        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let mut work = WorkGuard::enter();
        let started = Instant::now();
        #[cfg(feature = "diagnostics")]
        let faults = crate::copystat::page_faults();
        #[cfg(feature = "diagnostics")]
        crate::live::poll();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);

        let seg_refs: Vec<&HostList> = segments.iter().map(|s| &**s).collect();
        let heaps: Vec<std::sync::Arc<crate::bindless::Viewed>> = seg_refs
            .iter()
            .flat_map(|l| {
                l.deferred()
                    .copies
                    .iter()
                    .filter_map(|s| match s {
                        Step::Heap(v) => Some(v.clone()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let textures: Vec<_> = seg_refs
            .iter()
            .flat_map(|l| {
                l.deferred()
                    .copies
                    .iter()
                    .filter_map(|s| match s {
                        Step::Texture(staging, copy) => Some((staging.clone(), copy.clone())),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            })
            .collect();

        if sync_needed_on() && heaps.is_empty() {
            SYNC_NEEDED_STATS[0].fetch_add(1, Ordering::Relaxed);
        } else {
            SYNC_NEEDED_STATS[1].fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            let _sync_scope = crate::copystat::StepScope::enter(
                crate::copystat::SubmitStep::SyncHeaps as u8,
            );
            #[cfg(feature = "diagnostics")]
            let (sync_t0, sync_flt0) = (Instant::now(), crate::copystat::page_faults());
            #[cfg(feature = "diagnostics")]
            let syncing = crate::watch::Timed(sync_t0, crate::copystat::C::SyncHeapsUs);
            crate::descriptor::sync_heaps_for_submission();
            #[cfg(feature = "diagnostics")]
            {
                drop(syncing);
                crate::copystat::note_step_faults(
                    crate::copystat::SubmitStep::SyncHeaps as u8,
                    crate::copystat::page_faults().saturating_sub(sync_flt0),
                );
                drop(_sync_scope);
                crate::copystat::submit_step(crate::copystat::SubmitStep::SyncHeaps, sync_t0);
                if timeline::active() {
                    timeline::event("sync_heaps", sync_t0, format!("heaps={}", heaps.len()));
                }
            }
        }

        // Settle prior flights ONLY if this submission has a real CPU-visible hazard.
        if late_flying() {
            #[cfg(feature = "diagnostics")]
            let _chk_scope = crate::copystat::StepScope::enter(
                crate::copystat::SubmitStep::LateCheck as u8,
            );
            #[cfg(feature = "diagnostics")]
            let (chk_t0, chk_flt0) = (Instant::now(), crate::copystat::page_faults());
            let blocked = late_blocked(&seg_refs, &heaps, &textures);
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::note_step_faults(
                    crate::copystat::SubmitStep::LateCheck as u8,
                    crate::copystat::page_faults().saturating_sub(chk_flt0),
                );
                drop(_chk_scope);
                crate::copystat::submit_step(crate::copystat::SubmitStep::LateCheck, chk_t0);
                if timeline::active() {
                    let why = blocked.map_or("ok", |(w, _, _)| LATE_WHY_NAMES[w.min(LATE_WHY_N - 1)]);
                    timeline::event("late_check", chk_t0, why.to_string());
                }
            }
            if let Some((why, addr, len)) = blocked {
                if late_prewarm_on() {
                    let flight_writes: Vec<(usize, usize, usize)> = {
                        let line = LATE_LINE.lock().unwrap_or_else(|e| e.into_inner());
                        line.written_shadows
                            .iter()
                            .map(|(s, a, b, _)| (std::sync::Arc::as_ptr(s) as usize, *a, *b))
                            .collect()
                    };
                    prewarm_for_late(&segments, &flight_writes);
                }
                self.settle_late_locked(&mut submitted, &mut work, why, addr, len);
            }
        }
        // Only run eviction / idle-shadow release / read-mark flush when GPU is settled.
        if !late_flying() {
            #[cfg(feature = "diagnostics")]
            let _hk_scope = crate::copystat::StepScope::enter(
                crate::copystat::SubmitStep::Housekeep as u8,
            );
            #[cfg(feature = "diagnostics")]
            let (hk_t0, hk_flt0) = (Instant::now(), crate::copystat::page_faults());
            crate::resource::evict_unused();
            crate::shadow::let_go_idle();
            crate::shadow::flush_forgotten();
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::note_step_faults(
                    crate::copystat::SubmitStep::Housekeep as u8,
                    crate::copystat::page_faults().saturating_sub(hk_flt0),
                );
                drop(_hk_scope);
                crate::copystat::submit_step(crate::copystat::SubmitStep::Housekeep, hk_t0);
                if timeline::active() {
                    timeline::event("housekeep", hk_t0, String::new());
                }
            }
        }

        #[cfg(feature = "diagnostics")]
        let _up_scope = crate::copystat::StepScope::enter(
            crate::copystat::SubmitStep::Uploads as u8,
        );
        #[cfg(feature = "diagnostics")]
        let (up_t0, up_flt0) = (Instant::now(), crate::copystat::page_faults());
        #[cfg(feature = "diagnostics")]
        let uploading = crate::watch::Timed(up_t0, crate::copystat::C::UploadsUs);
        let uploads = (!heaps.is_empty() || !textures.is_empty())
            .then(|| crate::bindless::uploads(&heaps, &textures))
            .flatten();
        #[cfg(feature = "diagnostics")]
        {
            drop(uploading);
            crate::copystat::note_step_faults(
                crate::copystat::SubmitStep::Uploads as u8,
                crate::copystat::page_faults().saturating_sub(up_flt0),
            );
            drop(_up_scope);
            crate::copystat::submit_step(crate::copystat::SubmitStep::Uploads, up_t0);
            if timeline::active() {
                timeline::event(
                    "uploads",
                    up_t0,
                    if uploads.is_some() { "yes".into() } else { "none".into() },
                );
            }
        }

        let mut lists: Vec<Option<ID3D12CommandList>> =
            Vec::with_capacity(2 * (segments.len() + 1));
        let mut preludes: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(segments.len() + 1);
        let mut batch = Batch::default();
        let mut new_written: Vec<(usize, usize)> = Vec::new();
        let mut new_shadows: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, bool)> = Vec::new();
        let mut new_writes: Vec<(usize, crate::queue::Written, usize)> = Vec::new();
        let has_async = {
            #[cfg(feature = "diagnostics")]
            let tl_def_t0 = Instant::now();
            let runs: Vec<&HostList> = uploads
                .as_ref()
                .map(|u| u.list())
                .into_iter()
                .chain(seg_refs.iter().copied())
                .collect();
            for list in &runs {
                #[cfg(feature = "diagnostics")]
                let _def_scope = crate::copystat::StepScope::enter(
                    crate::copystat::SubmitStep::DeferredBuild as u8,
                );
                #[cfg(feature = "diagnostics")]
                let (def_t0, flush_before, def_flt0, fl_flt0) = (
                    Instant::now(),
                    crate::copystat::batch_flush_us_now(),
                    crate::copystat::page_faults(),
                    crate::copystat::batch_flush_faults_now(),
                );
                list.run_deferred(&mut batch);
                #[cfg(feature = "diagnostics")]
                {
                    let def_us = def_t0.elapsed().as_micros() as u64;
                    let flush_delta = crate::copystat::batch_flush_us_now().saturating_sub(flush_before);
                    let def_flt = crate::copystat::page_faults().saturating_sub(def_flt0);
                    let fl_flt = crate::copystat::batch_flush_faults_now().saturating_sub(fl_flt0);
                    crate::copystat::note_step_faults(
                        crate::copystat::SubmitStep::DeferredBuild as u8,
                        def_flt.saturating_sub(fl_flt),
                    );
                    drop(_def_scope);
                    crate::copystat::submit_step_us(
                        crate::copystat::SubmitStep::DeferredBuild,
                        def_us.saturating_sub(flush_delta),
                    );
                }
                {
                    let d = list.deferred();
                    for step in &d.copies {
                        if let Step::GpuWrite(shadow, address, len, marked, _) = step {
                            let end = address.saturating_add(*len);
                            new_written.push((*address, end));
                            new_shadows.push((
                                shadow.clone(),
                                *address,
                                end,
                                *marked,
                            ));
                        }
                    }
                    new_writes.extend(d.writes.iter().copied());
                }
                #[cfg(feature = "diagnostics")]
                let _pre_scope = crate::copystat::StepScope::enter(
                    crate::copystat::SubmitStep::Prelude as u8,
                );
                #[cfg(feature = "diagnostics")]
                let (pre_t0, pre_flt0) = (Instant::now(), crate::copystat::page_faults());
                #[cfg(feature = "diagnostics")]
                let _timed = crate::watch::Timed(pre_t0, crate::copystat::C::PreludeUs);
                let prelude = list.prelude();
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::note_step_faults(
                        crate::copystat::SubmitStep::Prelude as u8,
                        crate::copystat::page_faults().saturating_sub(pre_flt0),
                    );
                    drop(_pre_scope);
                    crate::copystat::submit_step(crate::copystat::SubmitStep::Prelude, pre_t0);
                }
                if let Some(p) = &prelude {
                    lists.push(Some(p.clone()));
                }
                preludes.push(prelude);
                lists.push(list.list.cast().ok());
            }
            #[cfg(feature = "diagnostics")]
            if timeline::active() {
                timeline::event("deferred", tl_def_t0, format!("runs={}", runs.len()));
            }
            runs.iter().any(|l| l.has_async_steps())
        };
        #[cfg(feature = "diagnostics")]
        let t_fl_final = Instant::now();
        batch.flush();
        #[cfg(feature = "diagnostics")]
        if timeline::active() {
            timeline::event("batch_flush", t_fl_final, String::new());
        }
        #[cfg(feature = "diagnostics")]
        let _sub_scope = crate::copystat::StepScope::enter(
            crate::copystat::SubmitStep::D3dSubmit as u8,
        );
        #[cfg(feature = "diagnostics")]
        let (sub_t0, sub_flt0) = (Instant::now(), crate::copystat::page_faults());
        if vram_shadow_enabled() {
            let vram_uploads = crate::shadow::take_vram_uploads();
            self.upload_vram_copies(&vram_uploads, &mut submitted);
        } else if crate::memory::has_pending_table_copy() {
            self.run_copy_list(|list| crate::memory::record_pending_table_copies(list), None);
        }
        let prepared = Instant::now();
        SUBMISSION_US[0].fetch_add((prepared - started).as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(
            crate::copystat::C::FaultsPrep,
            crate::copystat::page_faults().saturating_sub(faults),
        );
        *submitted += 1;
        let target = *submitted;
        #[cfg(feature = "diagnostics")]
        crate::resource::life::note(0, crate::resource::life::SUBMITTED, target, 0);
        // SAFETY: closed lists; `LateFlight` keeps `segments` and `uploads` alive until settled.
        unsafe {
            if has_async {
                let runs: Vec<&HostList> = uploads
                    .as_ref()
                    .map(|u| u.list())
                    .into_iter()
                    .chain(seg_refs.iter().copied())
                    .collect();
                self.submit_runs_with_async_mesh(&runs, &preludes);
            } else {
                self.queue.ExecuteCommandLists(&lists);
            }
            if let Err(e) = self.queue.Signal(&self.fence, target) {
                tracing::warn!(error = %e, "late_wait signal failed");
            }
        }
        drop(seg_refs);
        self.card_sent();

        let seg_len = segments.len();
        let hit_most = {
            let mut line = LATE_LINE.lock().unwrap_or_else(|e| e.into_inner());
            join_ranges(&mut line.written, new_written);
            join_written_shadows(&mut line.written_shadows, new_shadows);
            line.lists += seg_len;
            line.target = target;
            line.items.push(LateItem::Flight(LateFlight {
                uploads,
                segments,
                batch,
                heaps,
            }));
            line.items
                .extend(new_writes.into_iter().map(|(at, what, bytes)| LateItem::Write(at, what, bytes)));
            LATE_ACTIVE.store(true, Ordering::Release);
            LATE_WATCH_WAKE.notify_one();
            line.lists >= LATE_MAX_LISTS
        };
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::note_step_faults(
                crate::copystat::SubmitStep::D3dSubmit as u8,
                crate::copystat::page_faults().saturating_sub(sub_flt0),
            );
            drop(_sub_scope);
            crate::copystat::submit_step(crate::copystat::SubmitStep::D3dSubmit, sub_t0);
            if timeline::active() {
                timeline::event("d3d_submit", sub_t0, format!("t={target}"));
            }
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        if hit_most {
            self.settle_late_locked(&mut submitted, &mut work, LATE_WHY_MOST, 0, 0);
        }
    }

    /// Executes `segments` and recycles them when done. With `allow_flight` and
    /// `late_wait()`, pipelines multiple submissions on the GPU and settles
    /// together on real CPU-visible hazards. Otherwise with `one_flight()`,
    /// prewarms non-overlapping refreshes while the previous flight finishes.
    pub(crate) fn execute_segments(&self, segments: Vec<std::sync::Arc<HostList>>, allow_flight: bool) {
        #[cfg(feature = "diagnostics")]
        let sync_only = timing() || crate::capture::listed(crate::queue::presented() + 1);
        #[cfg(not(feature = "diagnostics"))]
        let sync_only = false;
        if allow_flight && late_wait() && !sync_only {
            self.execute_segments_late(segments);
            return;
        }
        if late_flying() {
            self.settle_late(LATE_WHY_SYNC, 0, 0);
        }
        if !allow_flight || !one_flight() || sync_only {
            let refs: Vec<&HostList> = segments.iter().map(|s| &**s).collect();
            self.execute(&refs);
            drop(refs);
            segments.into_iter().for_each(crate::list::recycle);
            return;
        }
        if self.has_flight() {
            let (target, writes) = {
                let s = FLIGHT_MU.lock().unwrap_or_else(|e| e.into_inner());
                (s.target, s.writes.clone())
            };
            {
                let _work = WorkGuard::enter();
                prewarm(&segments, &writes);
            }
            // SAFETY: plain fence query.
            if target != 0 && unsafe { self.fence.GetCompletedValue() } >= target {
                ONE_FLIGHT_STATS[1].fetch_add(1, Ordering::Relaxed);
            }
            self.settle_flight();
        }
        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let _work = WorkGuard::enter();
        let started = Instant::now();
        #[cfg(feature = "diagnostics")]
        let faults = crate::copystat::page_faults();
        #[cfg(feature = "diagnostics")]
        crate::live::poll();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        crate::resource::evict_unused();
        crate::shadow::let_go_idle();
        #[cfg(feature = "diagnostics")]
        let syncing = crate::watch::Timed(Instant::now(), crate::copystat::C::SyncHeapsUs);
        crate::descriptor::sync_heaps_for_submission();
        crate::shadow::flush_forgotten();
        #[cfg(feature = "diagnostics")]
        drop(syncing);
        let seg_refs: Vec<&HostList> = segments.iter().map(|s| &**s).collect();
        let heaps: Vec<std::sync::Arc<crate::bindless::Viewed>> = seg_refs
            .iter()
            .flat_map(|l| {
                l.deferred()
                    .copies
                    .iter()
                    .filter_map(|s| match s {
                        Step::Heap(v) => Some(v.clone()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let textures: Vec<_> = seg_refs
            .iter()
            .flat_map(|l| {
                l.deferred()
                    .copies
                    .iter()
                    .filter_map(|s| match s {
                        Step::Texture(staging, copy) => Some((staging.clone(), copy.clone())),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        #[cfg(feature = "diagnostics")]
        let up_t0 = Instant::now();
        #[cfg(feature = "diagnostics")]
        let uploading = crate::watch::Timed(up_t0, crate::copystat::C::UploadsUs);
        let uploads = (!heaps.is_empty() || !textures.is_empty())
            .then(|| crate::bindless::uploads(&heaps, &textures))
            .flatten();
        #[cfg(feature = "diagnostics")]
        {
            drop(uploading);
            crate::copystat::submit_step(crate::copystat::SubmitStep::Uploads, up_t0);
        }
        let mut lists: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(2 * (segments.len() + 1));
        let mut preludes: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(segments.len() + 1);
        let mut batch = Batch::default();
        let mut flight_writes: Vec<(usize, usize, usize)> = Vec::new();
        let has_async = {
            let runs: Vec<&HostList> = uploads
                .as_ref()
                .map(|u| u.list())
                .into_iter()
                .chain(seg_refs.iter().copied())
                .collect();
            for list in &runs {
                #[cfg(feature = "diagnostics")]
                let (def_t0, flush_before) = (Instant::now(), crate::copystat::batch_flush_us_now());
                list.run_deferred(&mut batch);
                #[cfg(feature = "diagnostics")]
                {
                    let def_us = def_t0.elapsed().as_micros() as u64;
                    let flush_delta = crate::copystat::batch_flush_us_now().saturating_sub(flush_before);
                    crate::copystat::submit_step_us(
                        crate::copystat::SubmitStep::DeferredBuild,
                        def_us.saturating_sub(flush_delta),
                    );
                }
                for step in &list.deferred().copies {
                    if let Step::GpuWrite(shadow, address, len, ..) = step {
                        flight_writes.push((
                            std::sync::Arc::as_ptr(shadow) as usize,
                            *address,
                            address.saturating_add(*len),
                        ));
                    }
                }
                #[cfg(feature = "diagnostics")]
                let pre_t0 = Instant::now();
                #[cfg(feature = "diagnostics")]
                let _timed = crate::watch::Timed(pre_t0, crate::copystat::C::PreludeUs);
                let prelude = list.prelude();
                #[cfg(feature = "diagnostics")]
                crate::copystat::submit_step(crate::copystat::SubmitStep::Prelude, pre_t0);
                if let Some(p) = &prelude {
                    lists.push(Some(p.clone()));
                }
                preludes.push(prelude);
                lists.push(list.list.cast().ok());
            }
            runs.iter().any(|l| l.has_async_steps())
        };
        #[cfg(feature = "diagnostics")]
        let t_fl_final = Instant::now();
        batch.flush();
        #[cfg(feature = "diagnostics")]
        if timeline::active() {
            timeline::event("batch_flush", t_fl_final, String::new());
        }
        #[cfg(feature = "diagnostics")]
        let sub_t0 = Instant::now();
        if vram_shadow_enabled() {
            let vram_uploads = crate::shadow::take_vram_uploads();
            self.upload_vram_copies(&vram_uploads, &mut submitted);
        } else if crate::memory::has_pending_table_copy() {
            self.run_copy_list(|list| crate::memory::record_pending_table_copies(list), None);
        }
        let prepared = Instant::now();
        SUBMISSION_US[0].fetch_add((prepared - started).as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(
            crate::copystat::C::FaultsPrep,
            crate::copystat::page_faults().saturating_sub(faults),
        );
        *submitted += 1;
        let target = *submitted;
        #[cfg(feature = "diagnostics")]
        crate::resource::life::note(0, crate::resource::life::SUBMITTED, target, 0);
        // SAFETY: closed lists; `Flight` keeps `segments` and `uploads` alive until GPU finishes.
        unsafe {
            if has_async {
                let runs: Vec<&HostList> = uploads
                    .as_ref()
                    .map(|u| u.list())
                    .into_iter()
                    .chain(seg_refs.iter().copied())
                    .collect();
                self.submit_runs_with_async_mesh(&runs, &preludes);
            } else {
                self.queue.ExecuteCommandLists(&lists);
            }
            if let Err(e) = self.queue.Signal(&self.fence, target) {
                tracing::warn!(error = %e, "one_flight signal failed");
            }
        }
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::submit_step(crate::copystat::SubmitStep::D3dSubmit, sub_t0);
            if timeline::active() {
                timeline::event("d3d_submit", sub_t0, format!("t={target}"));
            }
        }
        drop(seg_refs);
        self.card_sent();
        drop(submitted);
        drop(_work);
        ensure_land_thread();
        {
            let mut s = FLIGHT_MU.lock().unwrap_or_else(|e| e.into_inner());
            s.pending = Some(Flight {
                target,
                sent: prepared,
                uploads,
                segments,
                batch,
                heaps,
            });
            s.target = target;
            s.writes = flight_writes;
            LAND_WAKE.notify_one();
        }
        ONE_FLIGHT_STATS[0].fetch_add(1, Ordering::Relaxed);
    }

    /// Runs closed lists and waits for them.
    pub(crate) fn execute(&self, runs: &[&HostList]) {
        self.settle_flight();
        // One submission at a time from preparation to copy-back: snapshots
        // and the ranges shaders write are per host copy, not per submission.
        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let mut work = WorkGuard::enter();
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let faults = crate::copystat::page_faults();
        #[cfg(feature = "diagnostics")]
        crate::live::poll();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        // Host textures the title has not used for a while (or past the
        // card's budget) are given up first: the last submission has run.
        crate::resource::evict_unused();
        // (rx580) Copies of loose title memory nothing names any more.
        crate::shadow::let_go_idle();
        // Descriptors the title copied into its heaps itself, before the
        // heaps' views are brought up to date below.
        #[cfg(feature = "diagnostics")]
        let syncing = crate::watch::Timed(std::time::Instant::now(), crate::copystat::C::SyncHeapsUs);
        crate::descriptor::sync_heaps_for_submission();
        // Clear read-mark bits for slots forgotten during sync/evict BEFORE
        // the GPU runs, so marks set BY this submission survive to `take_reads`.
        crate::shadow::flush_forgotten();
        #[cfg(feature = "diagnostics")]
        drop(syncing);
        // Textures heap-indexing shaders may read, uploaded first by a list
        // of ours where their title memory changed.
        let heaps: Vec<std::sync::Arc<crate::bindless::Viewed>> = runs
            .iter()
            .flat_map(|l| {
                l.deferred()
                    .copies
                    .iter()
                    .filter_map(|s| match s {
                        Step::Heap(v) => Some(v.clone()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        // And textures read through tables, uploaded by the same list.
        let textures: Vec<_> = runs
            .iter()
            .flat_map(|l| {
                l.deferred()
                    .copies
                    .iter()
                    .filter_map(|s| match s {
                        Step::Texture(staging, copy) => Some((staging.clone(), copy.clone())),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        #[cfg(feature = "diagnostics")]
        let uploading = crate::watch::Timed(std::time::Instant::now(), crate::copystat::C::UploadsUs);
        let uploads = (!heaps.is_empty() || !textures.is_empty())
            .then(|| crate::bindless::uploads(&heaps, &textures))
            .flatten();
        #[cfg(feature = "diagnostics")]
        drop(uploading);
        let runs: Vec<&HostList> = uploads
            .as_ref()
            .map(|u| u.list())
            .into_iter()
            .chain(runs.iter().copied())
            .collect();
        let runs = &runs[..];
        // A frame `crate::capture` lists: every command of every list, in
        // the order the GPU runs them (with `VICTORY_D3D12_DRED`, which
        // notes them).
        #[cfg(feature = "diagnostics")]
        let traced = crate::capture::listed(crate::queue::presented() + 1);
        #[cfg(feature = "diagnostics")]
        if traced {
            for (i, r) in runs.iter().enumerate() {
                let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
                for (k, (note, _)) in notes.iter().enumerate() {
                    tracing::info!(
                        target: "victory_gpu::trace",
                        "s{} l{i}/{} #{k}: {note}",
                        *submitted + 1,
                        runs.len()
                    );
                }
            }
        }
        let mut lists: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(2 * runs.len());
        let mut preludes: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(runs.len());
        // Where each run's lists start in `lists`.
        let mut firsts = Vec::with_capacity(runs.len());
        let mut batch = Batch::default();
        for list in runs {
            list.run_deferred(&mut batch);
            firsts.push(lists.len());
            #[cfg(feature = "diagnostics")]
            let _timed = crate::watch::Timed(std::time::Instant::now(), crate::copystat::C::PreludeUs);
            let prelude = list.prelude();
            if let Some(p) = &prelude {
                lists.push(Some(p.clone()));
            }
            preludes.push(prelude);
            lists.push(list.list.cast().ok());
        }
        batch.flush();
        if vram_shadow_enabled() {
            let vram_uploads = crate::shadow::take_vram_uploads();
            self.upload_vram_copies(&vram_uploads, &mut submitted);
        } else if crate::memory::has_pending_table_copy() {
            self.run_copy_list(|list| crate::memory::record_pending_table_copies(list), None);
        }
        let prepared = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::FaultsPrep, crate::copystat::page_faults().saturating_sub(faults));
        let has_async = !timing_active() && runs.iter().any(|l| l.has_async_steps());
        // Diagnostics: each list on its own, timed (`VICTORY_GPU_TIMING`).
        #[cfg(feature = "diagnostics")]
        let groups: Vec<&[Option<ID3D12CommandList>]> = if timing() && !has_async {
            firsts
                .iter()
                .zip(firsts.iter().skip(1).chain([&lists.len()]))
                .map(|(&a, &b)| &lists[a..b])
                .collect()
        } else {
            vec![&lists[..]]
        };
        #[cfg(not(feature = "diagnostics"))]
        let groups = [&lists[..]];
        let mut removed_in = None;
        for (i, group) in groups.iter().enumerate() {
            *submitted += 1;
            let started = std::time::Instant::now();
            #[cfg(feature = "diagnostics")]
            crate::resource::life::note(0, crate::resource::life::SUBMITTED, *submitted, 0);
            // SAFETY: closed lists; the fence and event are ours.
            unsafe {
                if has_async {
                    self.submit_runs_with_async_mesh(runs, &preludes);
                } else {
                    self.queue.ExecuteCommandLists(group);
                }
                self.card_sent();
                let waited = self
                    .queue
                    .Signal(&self.fence, *submitted)
                    .and_then(|()| self.fence.SetEventOnCompletion(*submitted, self.event));
                match waited {
                    Ok(()) => {
                        work.pause();
                        let wait_at = Instant::now();
                        WaitForSingleObject(self.event, INFINITE);
                        stood(wait_at);
                        work.resume();
                    }
                    Err(e) => tracing::warn!(error = %e, "host submission not waited for"),
                }
            }
            #[cfg(feature = "diagnostics")]
            crate::resource::life::note(0, crate::resource::life::RAN, *submitted, 0);
            #[cfg(feature = "diagnostics")]
            if groups.len() > 1 {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                gpu_times(started.elapsed(), &runs[i].slowest(frequency, usize::MAX));
            }
            #[cfg(feature = "diagnostics")]
            if groups.len() > 1 && started.elapsed() > std::time::Duration::from_millis(50) {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                let commands = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner()).len();
                tracing::warn!(ms = started.elapsed().as_millis(), commands, "slow host list");
                for (ms, op) in runs[i].slowest(frequency, 6) {
                    tracing::warn!("slow list command, {ms:.1} ms: {op}");
                }
            }
            // SAFETY: a plain query.
            if groups.len() > 1 && removed_in.is_none() && unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                removed_in = Some(i);
            }
            let _ = (i, started);
        }
        let _ = &firsts;
        if vram_shadow_enabled() {
            self.readback_vram_for_runs(runs, &mut submitted);
        }
        let gpu = prepared.elapsed();
        SUBMISSION_US[0].fetch_add((prepared - started).as_micros() as u64, Ordering::Relaxed);
        SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
        // The host resets a device whose submission runs for about 2 s.
        if gpu > std::time::Duration::from_millis(250) {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            tracing::warn!(ms = gpu.as_millis(), lists = runs.len(), ?pipelines, "slow host submission");
        }
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            fail(format_args!(
                "host GPU device removed after a submission of {} lists{}{}{}",
                runs.len(),
                self.removal_data(runs),
                last_notes(runs),
                removed_during(runs, removed_in)
            ));
        }
        self.finish_submission(runs, batch, heaps);
        drop(work);
        // A listed frame: what this submission's lists drew, as it is now
        // (the dumps submit lists of their own).
        #[cfg(feature = "diagnostics")]
        if traced {
            let sub = *submitted;
            drop(submitted);
            let mut targets: Vec<(usize, String)> = Vec::new();
            for r in runs {
                for t in r.targets.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                    if !targets.iter().any(|x| x.0 == t.0) {
                        targets.push(t.clone());
                    }
                }
            }
            crate::capture::dump_submission(sub, &targets);
        }
    }

    /// Post-GPU settle phase shared by synchronous [`Host::execute`] and the
    /// `one_flight` landing thread: copy-back of shader writes, read-mark
    /// texture materialization, `show_after` flips, deferred callbacks,
    /// bottom-of-pipe writes, and retirement cleanup.
    fn finish_submission(
        &self,
        runs: &[&HostList],
        batch: Batch,
        heaps: Vec<std::sync::Arc<crate::bindless::Viewed>>,
    ) {
        let copying = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let faults = crate::copystat::page_faults();
        let mut back: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, bool, bool)> = Vec::new();
        let mut index: std::collections::HashMap<(usize, usize, usize), usize> = std::collections::HashMap::new();
        let missed: Vec<bool> = runs
            .iter()
            .map(|list| list.deferred().missed.iter().any(|check| check()))
            .collect();
        crate::memory::note_submission(missed.contains(&true));
        let withholding = crate::memory::withholding();
        for (list, &missed) in runs.iter().zip(&missed) {
            let deferred = list.deferred();
            let missed = missed || withholding && !deferred.missed.is_empty();
            for step in &deferred.copies {
                if let Step::GpuWrite(shadow, address, len, marked, memory) = step {
                    let key = (std::sync::Arc::as_ptr(shadow) as usize, *address, *len);
                    let goes_back = !(missed && *memory);
                    match index.get(&key) {
                        Some(&i) => {
                            back[i].3 &= goes_back;
                            back[i].4 &= *marked;
                        }
                        None => {
                            index.insert(key, back.len());
                            back.push((shadow.clone(), *address, *len, goes_back, *marked));
                        }
                    }
                }
            }
        }
        let held: Vec<(usize, usize, usize)> = back
            .iter()
            .filter(|b| !b.3)
            .map(|(s, a, n, ..)| (std::sync::Arc::as_ptr(s) as usize, *a, *n))
            .collect();
        for b in back.iter_mut().filter(|b| b.3) {
            let copy = std::sync::Arc::as_ptr(&b.0) as usize;
            b.3 = !held.iter().any(|&(c, a, n)| c == copy && a < b.1 + b.2 && b.1 < a + n);
        }
        let withheld: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = back
            .iter()
            .filter(|b| !b.3)
            .map(|(s, a, n, ..)| (s.clone(), *a, *n))
            .collect();
        crate::shadow::copy_back_marks(&withheld, withholding);
        let read = crate::shadow::take_reads();
        if !read.is_empty() {
            crate::descriptor::make_read(&read);
        }
        crate::descriptor::flush_shown();
        let copy_sub = crate::watch::copy_sub();
        for (shadow, address, len, goes_back, all_marked) in &back {
            let (address, len) = (*address, *len);
            if *goes_back {
                let written = shadow.copy_back(address, len);
                COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            } else if copy_sub && *all_marked {
                shadow.keep_writes(address, len);
                crate::memory::note_withheld(len as u64);
            } else if copy_sub {
                shadow.keep_writes_diff_count(address, len, 1);
                crate::memory::note_withheld(len as u64);
            } else {
                shadow.keep_writes(address, len);
                crate::memory::note_withheld(len as u64);
                crate::memory::drop_withheld(address, len);
            }
        }
        for list in runs {
            for work in &list.deferred().after {
                work();
            }
        }
        COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::FaultsBack, crate::copystat::page_faults().saturating_sub(faults));
        for list in runs {
            for &(at, what, bytes) in &list.deferred().writes {
                what.write(at as *mut u8, bytes);
            }
        }
        release_retired();
        release_later(Box::new((batch, back, withheld, heaps)));
        self.log_messages();
    }

    /// With `VICTORY_D3D12_DRED`: the faulting address and the allocations
    /// it lies in (by the names we give them) or the title memory copy just
    /// below it; for each list that did not finish, the command it stopped
    /// at and what the draws and dispatches in flight there run (or, in
    /// lists that never started, the pipelines they bind).
    fn removal_data(&self, runs: &[&HostList]) -> String {
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
            return String::new();
        };
        let mut text = String::new();
        let mut fault_va = None;
        // SAFETY: the outputs are the runtime's, valid while the device
        // lives; nodes are walked as linked, histories have their counts.
        unsafe {
            if let Ok(fault) = dred.GetPageFaultAllocationOutput1()
                && fault.PageFaultVA != 0
            {
                let va = fault.PageFaultVA;
                fault_va = Some(va);
                text.push_str(&format!("; page fault at {va:#x}"));
                for (what, head) in [
                    ("inside", fault.pHeadExistingAllocationNode),
                    ("inside freed", fault.pHeadRecentFreedAllocationNode),
                ] {
                    let mut names = Vec::new();
                    let mut node = head;
                    while let Some(n) = node.as_ref()
                        && names.len() < 8
                    {
                        let name = if n.ObjectNameW.is_null() {
                            "unnamed".to_owned()
                        } else {
                            n.ObjectNameW.to_string().unwrap_or_default()
                        };
                        names.push(format!("{name} (type {})", n.AllocationType.0));
                        node = n.pNext;
                    }
                    if !names.is_empty() {
                        text.push_str(&format!("; {what} {names:?}"));
                    }
                    #[cfg(feature = "diagnostics")]
                    for name in names.iter().filter(|_| what == "inside freed") {
                        text.push_str(&crate::resource::life::of(name));
                    }
                }
                text.push_str(&crate::shadow::near(va));
                text.push_str(&crate::descriptor::host::near_heaps(va));
            }
            // The plain output: the extended one (with marker texts) came
            // back without stopped lists on this host.
            let crumbs = match dred.GetAutoBreadcrumbsOutput() {
                Ok(crumbs) => crumbs,
                Err(e) => {
                    text.push_str(&format!("; no breadcrumbs ({e})"));
                    return text;
                }
            };
            // The nodes, oldest list first, and which run each is.
            let mut nodes = Vec::new();
            let mut node = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = node.as_ref() {
                nodes.push(p);
                node = p.pNext;
            }
            let index: Vec<Option<usize>> = nodes
                .iter()
                .map(|p| runs.iter().position(|r| r.is_node(p)))
                .collect();
            if let Some(last) = nodes.last()
                && index.iter().all(Option::is_none)
            {
                let name = |w: windows::core::PCWSTR, a: *const u8| {
                    let w = (!w.is_null()).then(|| w.to_string().unwrap_or_default());
                    let a = (!a.is_null()).then(|| {
                        std::ffi::CStr::from_ptr(a.cast())
                            .to_string_lossy()
                            .into_owned()
                    });
                    format!("{w:?}/{a:?}")
                };
                tracing::warn!(
                    nodes = nodes.len(),
                    last_pointer = ?last.pCommandList.as_ref().map(|l| l.as_raw()),
                    last_names = %name(last.pCommandListDebugNameW, last.pCommandListDebugNameA),
                    "no breadcrumb node named one of our lists"
                );
            }
            // Every list's progress (done/count), in the runtime's order.
            let progress: Vec<String> = nodes
                .iter()
                .zip(&index)
                .map(|(p, index)| {
                    let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                    format!("{done}/{} {index:?}", p.BreadcrumbCount)
                })
                .collect();
            text.push_str(&format!("; breadcrumbs (done/count, list) {progress:?}"));
            for (p, index) in nodes.iter().zip(&index) {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                    let history =
                        std::slice::from_raw_parts(p.pCommandHistory, p.BreadcrumbCount as usize);
                    text.push_str(&format!(
                        "; a list stopped at command {done} of {} (op {})",
                        p.BreadcrumbCount, history[done as usize].0
                    ));
                    let run = index.map(|i| runs[i]);
                    // The k-th marker command is the k-th note.
                    #[cfg(feature = "diagnostics")]
                    let markers: Vec<(u32, String)> = run.map_or_else(Vec::new, |r| {
                        let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
                        history
                            .iter()
                            .enumerate()
                            .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
                            .zip(notes.iter())
                            .map(|((at, _), (note, range))| {
                                let place = fault_va.zip(*range).map(|(va, r)| fault_in(va, r));
                                (at as u32, format!("{note}{}", place.unwrap_or_default()))
                            })
                            .collect()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    let markers: Vec<(u32, String)> = Vec::new();
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = fault_va;
                    if done > 0 {
                        text.push_str(&in_flight(history, &markers, done as usize));
                    } else if let Some(r) = run {
                        let pipelines = r.pipelines.lock().unwrap_or_else(|e| e.into_inner());
                        text.push_str(&format!(", its pipelines {pipelines:?}"));
                    }
                }
            }
        }
        text
    }

    /// Moves the debug layer's messages into our log; returns the first
    /// error among them.
    pub(crate) fn log_messages(&self) -> Option<String> {
        let Some(queue) = &self.messages else {
            return None;
        };
        let mut first_error = None;
        // SAFETY: each message is read into a buffer of the size the queue
        // reports, then the queue is emptied.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut size = 0;
                if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                    let m = &*message;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    let text = String::from_utf8_lossy(text);
                    let text = text.trim_end_matches('\0');
                    tracing::warn!(id = m.ID.0, severity = m.Severity.0, "D3D12: {text}");
                    if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && first_error.is_none() {
                        first_error = Some(text.to_owned());
                    }
                }
            }
            queue.ClearStoredMessages();
        }
        first_error
    }

    /// A host render target view of `resource`, valid until it is recorded.
    pub(crate) fn rtv(
        &self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_rtv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource.
        unsafe {
            let mut handle = self.rtvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.rtv_size) as usize;
            self.device
                .CreateRenderTargetView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }

    /// A slot of CPU-only views, valid until it is recorded.
    pub(crate) fn cpu_view(&self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_cpu_view.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a live heap.
        let mut handle = unsafe { self.cpu_views.GetCPUDescriptorHandleForHeapStart() };
        handle.ptr += (slot * self.cpu_view_size) as usize;
        handle
    }

    /// A host depth view of `resource`, valid until it is recorded.
    pub(crate) fn dsv(
        &self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_dsv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource.
        unsafe {
            let mut handle = self.dsvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.dsv_size) as usize;
            self.device
                .CreateDepthStencilView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }
}

impl HostList {
    /// The timestamp heap and its read-back buffer (diagnostics, timing on).
    #[cfg(feature = "diagnostics")]
    fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        if !timing() {
            return None;
        }
        self.stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(STAMPS) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: STAMPS, NodeMask: 0 },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// The noted commands that took longest on the GPU, longest first, as
    /// (milliseconds, text) (diagnostics, timing on, after the list ran).
    #[cfg(feature = "diagnostics")]
    fn slowest(&self, frequency: u64, n: usize) -> Vec<(f64, String)> {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((_, back)), count) = (self.stamps(), notes.len().min(STAMPS as usize - 1)) else {
            return Vec::new();
        };
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: (count + 1) * 8 };
        // SAFETY: a read-back buffer the finished list resolved into.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return Vec::new();
            }
            let s = std::slice::from_raw_parts(data.cast::<u64>(), count + 1).to_vec();
            back.Unmap(0, None);
            s
        };
        let mut times: Vec<(f64, String)> = (0..count)
            .map(|i| {
                let ticks = stamps[i + 1].saturating_sub(stamps[i]);
                (ticks as f64 * 1e3 / frequency.max(1) as f64, notes[i].0.chars().take(300).collect())
            })
            .collect();
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        times.truncate(n);
        times
    }

    /// Whether `node` of the device-removed data (its breadcrumbs) is this
    /// list.
    fn is_node(&self, node: &D3D12_AUTO_BREADCRUMB_NODE) -> bool {
        // SAFETY: only the pointer and the name text are read: the pointer is
        // compared, never used, and the name is the runtime's copy.
        let (pointer, wide, ansi) = unsafe {
            (
                node.pCommandList.as_ref().map(|l| l.as_raw() as usize),
                (!node.pCommandListDebugNameW.is_null())
                    .then(|| node.pCommandListDebugNameW.to_string().unwrap_or_default()),
                (!node.pCommandListDebugNameA.is_null()).then(|| {
                    std::ffi::CStr::from_ptr(node.pCommandListDebugNameA.cast())
                        .to_string_lossy()
                        .into_owned()
                }),
            )
        };
        let mut pointers = identities(self.list.raw());
        {
            let steps = self.async_steps.lock().unwrap_or_else(|e| e.into_inner());
            for s in steps.iter() {
                pointers.extend(identities(&s.direct_before.1));
                pointers.extend(identities(&s.compute.1));
            }
        }
        let name = list_name(self.id);
        node_is_list(pointer, wide.as_deref(), &pointers, &name)
            || node_is_list(None, ansi.as_deref(), &pointers, &name)
    }

    pub(crate) fn note_uav_write(&self) {
        self.uav_written.store(true, Ordering::Relaxed);
    }

    pub(crate) fn has_async_steps(&self) -> bool {
        !self
            .async_steps
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
    }

    /// Closes the active `DIRECT` piece onto a fresh `DIRECT` list and opens a
    /// `D3D12_COMMAND_LIST_TYPE_COMPUTE` list for an `async_mesh` sub-batch.
    pub(crate) fn split_for_async_mesh(
        &self,
    ) -> Option<(
        (ID3D12CommandAllocator, ID3D12GraphicsCommandList),
        bool,
        (ID3D12CommandAllocator, ID3D12GraphicsCommandList),
    )> {
        let host = host()?;
        if !host.ensure_async_queues() {
            return None;
        }
        // Return any kept indirect-arguments buffer to COMMON before closing `old_d_list`.
        {
            let mut arguments = self.arguments.lock().unwrap_or_else(|e| e.into_inner());
            if let (true, Some((buffer, _))) =
                (std::mem::take(&mut arguments.readable), &arguments.buffer)
            {
                // SAFETY: an open list and a live buffer in `INDIRECT_ARGUMENT`.
                unsafe {
                    self.list.ResourceBarrier(&[transition(
                        buffer,
                        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                        D3D12_RESOURCE_STATE_COMMON,
                    )])
                };
            }
        }
        let (new_d_alloc, new_d_list) = host.take_async_cmd_list(
            &ASYNC_DIRECT_POOL,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            || list_name(self.id),
        )?;
        let (c_alloc, c_list) = match host.take_async_cmd_list(
            &ASYNC_COMPUTE_POOL,
            D3D12_COMMAND_LIST_TYPE_COMPUTE,
            || format!("{} (async cs)", list_name(self.id)),
        ) {
            Some(pair) => pair,
            None => {
                let _ = unsafe { new_d_list.Close() };
                return None;
            }
        };
        // SAFETY: recording thread of `self`, no live borrow of `self.list`.
        let old_d_list = unsafe { self.list.swap_list(new_d_list) };
        if let Err(e) = unsafe { old_d_list.Close() } {
            fail(format_args!(
                "a host direct list did not close before async_mesh split ({e})"
            ));
        }
        let old_d_alloc = {
            let mut a = self.allocator.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::replace(&mut *a, new_d_alloc)
        };
        let had_uav = self.uav_written.swap(false, Ordering::Relaxed);
        self.kept_pipeline.store(0, Ordering::Relaxed);
        Some(((old_d_alloc, old_d_list), had_uav, (c_alloc, c_list)))
    }

    pub(crate) fn push_async_step(&self, step: AsyncStep) {
        self.async_steps
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(step);
    }

    pub(crate) fn park_unused_async_compute(
        pair: (ID3D12CommandAllocator, ID3D12GraphicsCommandList),
    ) {
        let _ = unsafe { pair.1.Close() };
        let mut c_pool = ASYNC_COMPUTE_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if c_pool.len() < ASYNC_CMD_POOL_CAP {
            c_pool.push(PooledCmdList(pair.0, pair.1));
        }
    }

    fn recycle_async_steps(&self) {
        let steps: Vec<AsyncStep> = std::mem::take(
            &mut *self.async_steps.lock().unwrap_or_else(|e| e.into_inner()),
        );
        if steps.is_empty() {
            return;
        }
        let mut bufs = Vec::new();
        let mut d_ret = Vec::new();
        let mut c_ret = Vec::new();
        for mut s in steps {
            bufs.append(&mut s.bufs);
            d_ret.push(PooledCmdList(s.direct_before.0, s.direct_before.1));
            c_ret.push(PooledCmdList(s.compute.0, s.compute.1));
        }
        give_async_uav_buffers(bufs);
        {
            let mut d_pool = ASYNC_DIRECT_POOL.lock().unwrap_or_else(|e| e.into_inner());
            for item in d_ret {
                if d_pool.len() >= ASYNC_CMD_POOL_CAP {
                    break;
                }
                d_pool.push(item);
            }
        }
        {
            let mut c_pool = ASYNC_COMPUTE_POOL.lock().unwrap_or_else(|e| e.into_inner());
            for item in c_ret {
                if c_pool.len() >= ASYNC_CMD_POOL_CAP {
                    break;
                }
                c_pool.push(item);
            }
        }
    }

    pub(crate) fn close(&self) {
        // The argument buffer left readable as arguments (`VICTORY_INDIRECT_KEEP_READABLE=1`,
        // Marvisak PR #3307): back to COMMON once at list close.
        let mut arguments = self.arguments.lock().unwrap_or_else(|e| e.into_inner());
        if let (true, Some((buffer, _))) =
            (std::mem::take(&mut arguments.readable), &arguments.buffer)
        {
            // SAFETY: an open list and a live buffer, in `INDIRECT_ARGUMENT`.
            unsafe {
                self.list.ResourceBarrier(&[transition(
                    buffer,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_COMMON,
                )])
            };
        }
        drop(arguments);
        #[cfg(feature = "diagnostics")]
        if let Some((heap, back)) = self.stamps() {
            let count = (self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32).min(STAMPS - 1);
            // SAFETY: an open list, our heap and read-back buffer.
            unsafe {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
                self.list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, back, 0);
            }
        }
        // SAFETY: our list.
        if let Err(e) = unsafe { self.list.Close() } {
            fail(format_args!(
                "a host command list did not close ({e}): a command recorded into it was invalid"
            ));
        }
    }

    /// Marks this host list detached from its title `List` (early reset or
    /// release), so `list::recycle` expects to be its sole remaining owner.
    pub(crate) fn mark_detached(&self) {
        self.detached.store(true, Ordering::Relaxed);
    }

    pub(crate) fn is_detached(&self) -> bool {
        self.detached.load(Ordering::Relaxed)
    }

    /// Only after the list's last submission finished (every one is waited
    /// for).
    pub(crate) fn reset(&self) {
        self.reset_inner(false);
    }

    /// As [`HostList::reset`], also forcing allocator renewal (when renewal
    /// is enabled) and freeing upload scratch chunks so idle spare lists hold
    /// minimal memory.
    pub(crate) fn reset_renew(&self) {
        self.reset_inner(true);
    }

    fn reset_inner(&self, force_renew: bool) {
        self.list.clear();
        self.uav_written.store(false, Ordering::Relaxed);
        self.recycle_async_steps();
        self.detached.store(false, Ordering::Relaxed);
        self.state_epoch.fetch_add(1, Ordering::Relaxed);
        self.arguments
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .readable = false;
        self.kept_pipeline.store(0, Ordering::Relaxed);
        *self.deferred() = Deferred::default();
        let states_len = {
            let mut s = self.states.lock().unwrap_or_else(|e| e.into_inner());
            let n = s.len();
            s.clear();
            n
        };
        self.twins.lock().unwrap_or_else(|e| e.into_inner()).clear();
        let pipelines_len = {
            let mut p = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
            let n = p.len();
            p.clear();
            n
        };
        #[cfg(feature = "diagnostics")]
        let notes_len = {
            let mut n = self.notes.lock().unwrap_or_else(|e| e.into_inner());
            let len = n.len();
            n.clear();
            len
        };
        #[cfg(not(feature = "diagnostics"))]
        let notes_len = 0usize;
        #[cfg(feature = "diagnostics")]
        self.targets.lock().unwrap_or_else(|e| e.into_inner()).clear();
        let renew_mb = allocator_renew_mb();
        let scratch_bytes = {
            let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            let bytes: u64 = scratch.chunks.iter().map(|c| c.capacity).sum();
            (scratch.current, scratch.used) = (0, 0);
            if force_renew {
                scratch.chunks.clear();
            } else if renew_mb > 0 && bytes >= (renew_mb << 20) && scratch.chunks.len() > 1 {
                scratch.chunks.truncate(1);
            }
            bytes
        };
        {
            let mut gs = self.gpu_scratch.lock().unwrap_or_else(|e| e.into_inner());
            (gs.current, gs.used) = (0, 0);
            if force_renew {
                gs.chunks.clear();
            } else {
                // Buffers decay to COMMON after `ExecuteCommandLists`.
                for c in &mut gs.chunks {
                    c.state = D3D12_RESOURCE_STATE_COMMON;
                }
            }
        }
        self.mesh_scratch
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pools
            .iter_mut()
            // (rx580) shared with later lists, see `mesh_share`
            .for_each(|pool| if mesh_share() { pool.give_back() } else { pool.reset() });
        let every = allocator_renew_every();
        let count = self.resets.fetch_add(1, Ordering::Relaxed) + 1;
        let big = scratch_bytes >= (renew_mb << 20)
            || states_len >= 256
            || pipelines_len >= 64
            || notes_len >= 2000;
        let renew = renew_mb > 0 && (force_renew || big || (every > 0 && count >= every));
        let mut allocator = self.allocator.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the list is not executing. On renewal we switch the list to
        // the fresh allocator BEFORE dropping the old one so its driver pages
        // are released immediately.
        let reset = unsafe {
            let fresh = if renew {
                host().and_then(|h| h.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok())
            } else {
                None
            };
            if let Some(fresh) = fresh {
                match self.list.raw().Reset(&fresh, None) {
                    Ok(()) => {
                        *allocator = fresh;
                        self.resets.store(0, Ordering::Relaxed);
                        ALLOCATORS_RENEWED.fetch_add(1, Ordering::Relaxed);
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            } else {
                allocator.Reset().and_then(|()| self.list.raw().Reset(&*allocator, None))
            }
        };
        if let Err(e) = reset {
            fail(format_args!("a host command list did not reset ({e})"));
        }
        // When parking into SPARE, also renew a used prelude allocator so the
        // idle list holds no stale prelude command-buffer pages.
        if force_renew && renew_mb > 0 && self.prelude_resets.load(Ordering::Relaxed) > 0 {
            let (prelude_alloc_lock, prelude_list) = &self.prelude;
            let mut prelude_alloc = prelude_alloc_lock.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: the prelude is closed and not executing.
            unsafe {
                if let Some(fresh) = host()
                    .and_then(|h| h.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok())
                    && prelude_list.Reset(&fresh, None).and_then(|()| prelude_list.Close()).is_ok()
                {
                    *prelude_alloc = fresh;
                    self.prelude_resets.store(0, Ordering::Relaxed);
                    PRELUDE_ALLOCATORS_RENEWED.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }

    /// Moves a title texture's host copy to `wanted` (a host state) in this
    /// list: the host texture and the state it leaves, if that is a change.
    /// The list's first use of a texture records nothing: its prelude brings
    /// the texture there at submission.
    /// A depth texture with a writable twin (`crate::twin`) has the side
    /// the use needs brought up to date first; unordered access moves the
    /// twin, not the depth texture (nothing returned).
    pub(crate) fn transition(
        &self,
        resource: crate::object::This,
        wanted: u32,
    ) -> Option<(ID3D12Resource, u32)> {
        // One host texture for the whole move (`crate::resource::evict` may
        // give it up meanwhile; this list then holds it).
        let copy = crate::resource::host_copy(resource)?;
        if let Some(Some(twin)) = copy.twin.get()
            && crate::twin::route(self, &copy, twin, wanted)
        {
            self.state_epoch.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let wanted = legal_for(copy.desc_flags, wanted);
        self.track(&copy, wanted).map(|before| {
            self.state_epoch.fetch_add(1, Ordering::Relaxed);
            (copy.texture.clone(), before)
        })
    }

    /// Ensures host texture `copy` is in `wanted` state in this list, emitting
    /// a barrier only on an actual state change and avoiding `host_copy`,
    /// `GetDesc()`, and `ID3D12Resource::clone()` on the common no-op path.
    /// Returns `false` if the texture has a depth twin (not safe to cache in
    /// `draw::State::readable_seen`).
    pub(crate) fn ensure_state_copy(
        &self,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
        wanted: u32,
    ) -> bool {
        if let Some(Some(twin)) = copy.twin.get() {
            if crate::twin::route(self, copy, twin, wanted) {
                self.state_epoch.fetch_add(1, Ordering::Relaxed);
                return false;
            }
            let legal = legal_for(copy.desc_flags, wanted);
            if let Some(before) = self.track(copy, legal) {
                self.state_epoch.fetch_add(1, Ordering::Relaxed);
                let barrier = transition(
                    &copy.texture,
                    D3D12_RESOURCE_STATES(before as i32),
                    D3D12_RESOURCE_STATES(legal as i32),
                );
                // SAFETY: an open list and a live texture.
                unsafe { self.list.barriers(&[barrier]) };
            }
            return false;
        }
        let legal = legal_for(copy.desc_flags, wanted);
        if let Some(before) = self.track(copy, legal) {
            self.state_epoch.fetch_add(1, Ordering::Relaxed);
            let barrier = transition(
                &copy.texture,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATES(legal as i32),
            );
            // SAFETY: an open list and a live texture.
            unsafe { self.list.barriers(&[barrier]) };
        }
        true
    }

    #[inline]
    pub(crate) fn state_epoch(&self) -> u64 {
        self.state_epoch.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn is_memory_writer(&self) -> bool {
        self.memory_writer.load(Ordering::Relaxed)
    }

    /// The list's state for host texture `copy` becomes `wanted` (a legal
    /// one): the state it leaves, if that is a change. Nothing for the
    /// list's first use (its prelude moves the texture there).
    fn track(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) -> Option<u32> {
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        match states.entry(std::sync::Arc::as_ptr(copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                copy.note_used();
                if !self.ours.load(Ordering::Relaxed) {
                    copy.stamp();
                }
                v.insert((wanted, wanted, copy.clone()));
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                (before != wanted).then_some(before)
            }
        }
    }

    /// [`HostList::transition`] for a host texture of ours (a twin's
    /// plane), without twins: the barrier to record, if one is needed.
    pub(crate) fn move_texture(
        &self,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
        wanted: u32,
    ) -> Option<D3D12_RESOURCE_BARRIER> {
        let wanted = legal_for(copy.desc_flags, wanted);
        let before = self.track(copy, wanted)?;
        self.state_epoch.fetch_add(1, Ordering::Relaxed);
        Some(transition(
            &copy.texture,
            D3D12_RESOURCE_STATES(before as i32),
            D3D12_RESOURCE_STATES(wanted as i32),
        ))
    }

    /// A use of the depth texture `depth` (with a twin) needing `side`
    /// (`crate::twin::DEPTH` or `TWIN`): whether a copy must be recorded
    /// now (true: into the depth texture). The list's first use is the
    /// prelude's to prepare.
    pub(crate) fn twin_use(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        side: u8,
        writes: bool,
    ) -> Option<bool> {
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        match twins.entry(std::sync::Arc::as_ptr(depth) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(crate::twin::Use::new(depth, side, writes));
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => o.get_mut().again(side, writes),
        }
    }

    /// The list is one of ours (uploads): what it uses is no use of the
    /// title's.
    pub(crate) fn set_ours(&self) {
        self.ours.store(true, Ordering::Relaxed);
    }

    /// What the list's shaders write from now until the guard goes is
    /// written by a program using title memory (`uses`) or not.
    pub(crate) fn writer_uses_memory(&self, uses: bool) -> impl Drop + '_ {
        struct Reset<'a>(&'a std::sync::atomic::AtomicBool);
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Relaxed);
            }
        }
        self.memory_writer.store(uses, Ordering::Relaxed);
        Reset(&self.memory_writer)
    }

    /// A copy of ours replaced the compute root signature and pipeline.
    pub(crate) fn need_rebind(&self) {
        self.rebind.store(true, Ordering::Relaxed);
    }

    /// Whether the list's compute root signature and pipeline must be set
    /// again (once).
    pub(crate) fn take_rebind(&self) -> bool {
        self.rebind.swap(false, Ordering::Relaxed)
    }

    /// At submission: the list that moves each texture this list uses from
    /// its real state to the one the list starts with; the textures' real
    /// states become those the list ends with.
    fn prelude(&self) -> Option<ID3D12CommandList> {
        // Depth textures and their twins first, from their real states and
        // back: the side each first use needs, made newer.
        let twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let copies = crate::twin::at_submission(twins.values());
        drop(twins);
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        // The copies start from the real states, then the list's moves from
        // them; only after both do they become the states the list leaves.
        let moves = || -> Vec<D3D12_RESOURCE_BARRIER> {
            states
                .values()
                .filter_map(|(first, _, copy)| {
                    let real = copy.state.load(Ordering::Relaxed);
                    (real != *first).then(|| {
                        transition(&copy.texture, D3D12_RESOURCE_STATES(real as i32), D3D12_RESOURCE_STATES(*first as i32))
                    })
                })
                .collect()
        };
        let left = || {
            for (_, last, copy) in states.values() {
                copy.state.store(*last, Ordering::Relaxed);
            }
        };
        if copies.is_empty() && states.values().all(|(first, _, copy)| copy.state.load(Ordering::Relaxed) == *first) {
            left();
            return None;
        }
        let (allocator_lock, list) = &self.prelude;
        let mut allocator = allocator_lock.lock().unwrap_or_else(|e| e.into_inner());
        let renew_mb = allocator_renew_mb();
        let every = allocator_renew_every();
        let count = self.prelude_resets.fetch_add(1, Ordering::Relaxed) + 1;
        let renew = renew_mb > 0 && (states.len() >= 256 || (every > 0 && count >= every));
        // SAFETY: the prelude is not executing (every submission is waited
        // for); the textures are live.
        let recorded = unsafe {
            let fresh = if renew {
                host().and_then(|h| h.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok())
            } else {
                None
            };
            let reset = if let Some(fresh) = fresh {
                list.Reset(&fresh, None).map(|()| {
                    *allocator = fresh;
                    self.prelude_resets.store(0, Ordering::Relaxed);
                    PRELUDE_ALLOCATORS_RENEWED.fetch_add(1, Ordering::Relaxed);
                })
            } else {
                allocator.Reset().and_then(|()| list.Reset(&*allocator, None))
            };
            reset.and_then(|()| {
                for (depth, to_depth) in &copies {
                    let Some(Some(twin)) = depth.twin.get() else { continue };
                    // From each texture's real state to the copy's and back.
                    let mut back = Vec::new();
                    twin.copy(list, depth, *to_depth, &mut |t, wanted| {
                        let real = t.state.load(Ordering::Relaxed);
                        let wanted = legal_state(&t.texture, wanted);
                        (real != wanted).then(|| {
                            let there = transition(&t.texture, D3D12_RESOURCE_STATES(real as i32), D3D12_RESOURCE_STATES(wanted as i32));
                            back.push(transition(
                                &t.texture,
                                D3D12_RESOURCE_STATES(wanted as i32),
                                D3D12_RESOURCE_STATES(real as i32),
                            ));
                            there
                        })
                    });
                    if !back.is_empty() {
                        list.ResourceBarrier(&back);
                    }
                }
                let barriers = moves();
                if !barriers.is_empty() {
                    list.ResourceBarrier(&barriers);
                }
                list.Close()
            })
        };
        left();
        if let Err(e) = recorded {
            fail(format_args!("a host state prelude did not record ({e})"));
        }
        list.cast().ok()
    }

    /// Notes what the command about to be recorded does, as a marker
    /// command whose text the list keeps (diagnostics, with device-removed
    /// data on): the report pairs the breadcrumbs' marker commands with the
    /// texts in order and names the commands a fault stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, what: impl FnOnce() -> String) {
        self.note(what, None);
    }

    /// As [`HostList::note_op`], for a copy that reads the host GPU range
    /// `(address, bytes)`: the report places the faulting address in it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, what: impl FnOnce() -> String, range: (u64, u64)) {
        self.note(what, Some(range));
    }

    #[cfg(feature = "diagnostics")]
    fn note(&self, what: impl FnOnce() -> String, range: Option<(u64, u64)>) {
        if dred_on() || timing() {
            let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
            if let Some((heap, _)) = self.stamps() && at < STAMPS - 1 {
                // SAFETY: an open list and our query heap.
                unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
            }
            let what = what();
            traced(&what);
            let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
            const UNICODE: u32 = 0;
            // SAFETY: an open list; the marker is copied when recorded.
            unsafe {
                self.list.SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
            };
            self.notes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((what, range));
        }
    }

    /// Notes a texture the list renders to or writes, in a listed frame.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_target(&self, resource: usize, by: &str) {
        let mut targets = self.targets.lock().unwrap_or_else(|e| e.into_inner());
        if !targets.iter().any(|t| t.0 == resource) {
            targets.push((resource, by.to_owned()));
        }
    }

    /// Notes a pipeline the list binds.
    pub(crate) fn used_pipeline(&self, name: &str) {
        let mut pipelines = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if !pipelines.contains(name) {
            pipelines.insert(name.to_owned());
        }
    }

    fn deferred(&self) -> std::sync::MutexGuard<'_, Deferred> {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize) {
        let mut deferred = self.deferred();
        deferred
            .copies
            .push(Step::Copy(dst as usize, src as usize, len));
        deferred.refreshed.clear();
        deferred.gpu_written.clear();
        self.state_epoch.fetch_add(1, Ordering::Relaxed);
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted.
    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize) {
        self.deferred()
            .copies
            .push(Step::Fill(dst as usize, src as usize, len));
    }

    /// Brings `[address, address + len)` of a buffer's host copy up to date
    /// when the list is submitted (once per range until a title copy
    /// intervenes), keeping the copy alive until the list is reset.
    pub(crate) fn defer_refresh(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if deferred.refreshed.insert(key) {
            deferred
                .copies
                .push(Step::Refresh(shadow.clone(), address, len));
        }
    }

    /// Shaders of the list write `[address, address + len)` of a buffer's
    /// host copy: copied back into title memory once the list has run
    /// (`marked`: the pages they mark).
    pub(crate) fn defer_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
        marked: bool,
    ) {
        self.uav_written.store(true, Ordering::Relaxed);
        let memory = self.memory_writer.load(Ordering::Relaxed);
        let mut deferred = self.deferred();
        if declare_once() {
            let key = (
                std::sync::Arc::as_ptr(shadow) as usize,
                address,
                len,
                marked,
                memory,
            );
            if !deferred.gpu_written.insert(key) {
                return;
            }
        }
        deferred
            .copies
            .push(Step::GpuWrite(shadow.clone(), address, len, marked, memory));
    }

    /// Shaders of the list take views from the heap itself
    /// (`crate::bindless`): what the heap's views reach is brought up to
    /// date at submission (once until a title copy intervenes).
    pub(crate) fn defer_heap(&self, viewed: &std::sync::Arc<crate::bindless::Viewed>) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(viewed) as usize, usize::MAX, 0);
        if deferred.refreshed.insert(key) {
            deferred.copies.push(Step::Heap(viewed.clone()));
        }
    }

    /// Shaders of the list read title memory through the page table of
    /// view heap `heap` (`crate::memory::prepare` at submission).
    pub(crate) fn defer_memory(&self, heap: usize) {
        self.deferred().copies.push(Step::Memory(heap));
    }

    /// After the list has run, before its writes go back: `check` says
    /// whether its shaders read title memory with no copy.
    pub(crate) fn defer_missed(&self, check: impl Fn() -> bool + Send + 'static) {
        self.deferred().missed.push(Box::new(check));
    }

    /// Runs `work` once the list has run (each submission), before its
    /// bottom-of-pipe writes.
    pub(crate) fn defer_after(&self, work: impl Fn() + Send + 'static) {
        self.deferred().after.push(Box::new(work));
    }

    /// Stores `what` (`bytes` of it) at `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.deferred().writes.push((dst as usize, what, bytes));
    }

    /// A memory value the list waits for before it starts.
    pub(crate) fn defer_wait(&self, wait: crate::hold::ValueWait) {
        self.deferred().waits.push(wait);
    }

    /// The memory values the list waits for before it starts.
    pub(crate) fn waits(&self) -> Vec<crate::hold::ValueWait> {
        self.deferred().waits.clone()
    }

    /// Whether nothing has been recorded since the list was made or reset
    /// that a wait recorded now would have to follow: no work, texture
    /// use, bottom-of-pipe write or pipeline (state settings alone carry
    /// over).
    pub(crate) fn is_empty(&self) -> bool {
        let d = self.deferred();
        let deferred_empty = d.copies.is_empty() && d.uploads.is_empty() && d.writes.is_empty() && d.after.is_empty() && d.missed.is_empty();
        drop(d);
        deferred_empty
            && self.states.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            && self.twins.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            && self.pipelines.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// A mapped upload buffer of `size` bytes, alive until the list is
    /// reset.
    ///
    /// shortcut: one buffer per copy; pool them once uploads are frequent.
    pub(crate) fn upload(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let (buffer, data) = host.upload_buffer(size)?;
        name(&buffer, || format!("list upload {size:#x}"));
        self.deferred().uploads.push(buffer.clone());
        Some((buffer, data))
    }

    /// A mapped readback buffer of `size` bytes, alive until the list is
    /// reset.
    pub(crate) fn readback(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let (buffer, data) = host.mapped_buffer(size, true)?;
        name(&buffer, || format!("list readback {size:#x}"));
        self.deferred().uploads.push(buffer.clone());
        Some((buffer, data))
    }

    /// `len` bytes of upload memory (256-byte aligned) until the list is
    /// reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        let host = host()?;
        let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let len = len.max(1).checked_next_multiple_of(256)?;
        if len > SCRATCH_CHUNK {
            let (buffer, data) = host.upload_buffer(len)?;
            name(&buffer, || format!("list scratch {len:#x}"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            self.deferred().uploads.push(buffer);
            return Some((gpu, data));
        }
        while let Some(chunk) = s.chunks.get(s.current) {
            if len <= chunk.capacity - s.used {
                break;
            }
            (s.current, s.used) = (s.current + 1, 0);
        }
        if s.current == s.chunks.len() {
            let next = s.chunks.last().map_or(FIRST_SCRATCH_CHUNK, |c| 2 * c.capacity);
            let capacity = len.next_multiple_of(FIRST_SCRATCH_CHUNK).max(next).min(SCRATCH_CHUNK);
            let (buffer, data) = host.upload_buffer(capacity)?;
            name(&buffer, || format!("list scratch {capacity:#x}"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            #[cfg(feature = "diagnostics")]
            tracing::debug!(target: "victory_gpu::scratch", list = ?std::ptr::from_ref(self),
                chunk = s.current, requested = len, capacity, "allocated list scratch");
            s.chunks.push(ScratchChunk { _buffer: buffer, mapped: data as usize, gpu, capacity });
            s.used = 0;
        }
        let chunk = &s.chunks[s.current];
        let at = s.used;
        let result = (chunk.gpu + at, (chunk.mapped + at as usize) as *mut u8);
        s.used += len;
        Some(result)
    }

    /// Task H (`gpu_root_cbv=1`): copies an unaligned root CBV (`len` bytes at
    /// `address` in `shadow`) on the GPU into a 256-byte-aligned `DEFAULT`
    /// scratch slice on this list, avoiding CPU `Step::Fill` and `late_wait`
    /// `read_fl` settles.
    pub(crate) fn gpu_cbv_copy(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: u64,
        len: u64,
    ) -> Option<u64> {
        let host = host()?;
        let aligned = len.max(1).checked_next_multiple_of(256)?;
        let mut gs = self.gpu_scratch.lock().unwrap_or_else(|e| e.into_inner());
        let (buf, off, dst_gpu, prev_state, chunk_idx) = if aligned > SCRATCH_CHUNK {
            let buffer = host.default_buffer_with(
                aligned,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COMMON,
            )?;
            name(&buffer, || format!("list gpu_cbv {aligned:#x}"));
            // SAFETY: live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            self.deferred().uploads.push(buffer.clone());
            (buffer, 0u64, gpu, D3D12_RESOURCE_STATE_COMMON, None)
        } else {
            while let Some(chunk) = gs.chunks.get(gs.current) {
                if aligned <= chunk.capacity - gs.used {
                    break;
                }
                (gs.current, gs.used) = (gs.current + 1, 0);
            }
            if gs.current == gs.chunks.len() {
                let next = gs
                    .chunks
                    .last()
                    .map_or(FIRST_SCRATCH_CHUNK, |c| 2 * c.capacity);
                let capacity = aligned
                    .next_multiple_of(FIRST_SCRATCH_CHUNK)
                    .max(next)
                    .min(SCRATCH_CHUNK);
                let buffer = host.default_buffer_with(
                    capacity,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_COMMON,
                )?;
                name(&buffer, || format!("list gpu_cbv {capacity:#x}"));
                // SAFETY: live buffer.
                let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                gs.chunks.push(GpuScratchChunk {
                    buffer,
                    gpu,
                    capacity,
                    state: D3D12_RESOURCE_STATE_COMMON,
                });
                gs.used = 0;
            }
            let idx = gs.current;
            let at = gs.used;
            gs.used += aligned;
            let chunk = &gs.chunks[idx];
            (chunk.buffer.clone(), at, chunk.gpu + at, chunk.state, Some(idx))
        };
        if let Some(idx) = chunk_idx {
            gs.chunks[idx].state = D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER;
        }
        drop(gs);

        shadow.refresh(self, address, len);
        self.keep(&shadow.buffer);
        let src_off = shadow.offset(address);
        // SAFETY: open command list; live source shadow and destination scratch.
        unsafe {
            let mut pre: Vec<D3D12_RESOURCE_BARRIER> = Vec::with_capacity(2);
            if self.uav_written.load(Ordering::Relaxed) {
                pre.push(D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                            pResource: std::mem::ManuallyDrop::new(None),
                        }),
                    },
                });
            }
            if prev_state != D3D12_RESOURCE_STATE_COMMON
                && prev_state != D3D12_RESOURCE_STATE_COPY_DEST
            {
                pre.push(transition(&buf, prev_state, D3D12_RESOURCE_STATE_COPY_DEST));
            }
            if !pre.is_empty() {
                self.list.ResourceBarrier(&pre);
            }
            self.list.CopyBufferRegion(&buf, off, &shadow.buffer, src_off, len);
            self.list.ResourceBarrier(&[transition(
                &buf,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
            )]);
        }
        GPU_ROOT_CBV_STATS[0].fetch_add(1, Ordering::Relaxed);
        GPU_ROOT_CBV_STATS[1].fetch_add(len, Ordering::Relaxed);
        Some(dst_gpu)
    }

    /// Task H (`gpu_buf_copy=1`): copies `len` bytes from `src_shadow` into
    /// `dst_shadow` on the GPU instead of CPU `Step::Copy`, avoiding
    /// `late_wait` `read_cp` settles when a shader wrote `src_shadow`.
    pub(crate) fn gpu_copy_buffer(
        &self,
        dst_shadow: &std::sync::Arc<crate::shadow::Shadow>,
        dst_addr: u64,
        src_shadow: &std::sync::Arc<crate::shadow::Shadow>,
        src_addr: u64,
        len: u64,
    ) -> bool {
        let dst_off = dst_shadow.offset(dst_addr);
        let src_off = src_shadow.offset(src_addr);
        if dst_off.saturating_add(len) > dst_shadow.buffer_width()
            || src_off.saturating_add(len) > src_shadow.buffer_width()
        {
            return false;
        }
        src_shadow.refresh(self, src_addr, len);
        dst_shadow.gpu_writes(self, dst_addr, len, false);
        self.keep(&src_shadow.buffer);
        self.keep(&dst_shadow.buffer);
        // SAFETY: open command list; validated non-overlapping offsets inside
        // live shadow buffers.
        unsafe {
            if self.uav_written.load(Ordering::Relaxed) {
                self.list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                            pResource: std::mem::ManuallyDrop::new(None),
                        }),
                    },
                }]);
            }
            self.list.CopyBufferRegion(
                &dst_shadow.buffer,
                dst_off,
                &src_shadow.buffer,
                src_off,
                len,
            );
            self.list.ResourceBarrier(&[transition(
                &dst_shadow.buffer,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
        GPU_BUF_COPY_STATS[0].fetch_add(1, Ordering::Relaxed);
        GPU_BUF_COPY_STATS[1].fetch_add(len, Ordering::Relaxed);
        true
    }

    /// A region of at least `len` bytes (256-byte aligned) of the list's
    /// shader-writable mesh fallback memory in `pool`, for one draw, which no
    /// other draw of the list gets until the list is reset.
    ///
    /// The chunks of a pool stay in UNORDERED_ACCESS between draws: the
    /// draw moves its chunk out of it for its reads and back after them
    /// (first from COMMON, when [`ScratchRegion::first`]). A chunk's
    /// transitions cover the whole chunk; regions of earlier draws are only
    /// read by those draws, which the transitions order before later writes.
    /// After the list runs the chunks decay to COMMON, as buffers do.
    pub(crate) fn mesh_scratch(&self, len: u64, pool: ScratchPool) -> Option<ScratchRegion> {
        self.mesh_scratch_inner(len, pool, true, None)
    }

    /// As [`HostList::mesh_scratch`], returning `None` instead of wrapping to
    /// offset 0 when the pool budget is full (so pending batched mesh draws
    /// can flush before their offsets are reused).
    pub(crate) fn mesh_scratch_no_wrap(&self, len: u64, pool: ScratchPool) -> Option<ScratchRegion> {
        self.mesh_scratch_inner(len, pool, false, None)
    }

    /// As [`HostList::mesh_scratch`], allowing a larger shared pool cap for
    /// batched full-size indirect mesh regions (shared via `MESH_SPARE`).
    pub(crate) fn mesh_scratch_batch(
        &self,
        len: u64,
        pool: ScratchPool,
        budget_cap: u64,
        allow_wrap: bool,
    ) -> Option<ScratchRegion> {
        self.mesh_scratch_inner(len, pool, allow_wrap, Some(budget_cap))
    }

    fn mesh_scratch_inner(
        &self,
        len: u64,
        pool: ScratchPool,
        allow_wrap: bool,
        budget_override: Option<u64>,
    ) -> Option<ScratchRegion> {
        let mut s = self.mesh_scratch.lock().unwrap_or_else(|e| e.into_inner());
        s.pools[pool as usize].region(len, allow_wrap, budget_override, |size| {
            let buffer = host()?.uav_buffer(size)?;
            name(&buffer, || format!("mesh fallback {pool:?} {size:#x}"));
            Some(buffer)
        })
    }

    /// The host address of the list's indirect-work budget, zeroed at each
    /// submission of the list from the first use after a reset on.
    /// Words: [0] used budget, [1] max mesh groups, [2] sum mesh groups,
    /// [3] clamp budget-refused records, [4] max record cost (>= 2^22),
    /// [5] mesh_indirect capacity-refused records.
    pub(crate) fn budget(&self) -> Option<u64> {
        let (buffer, data) = self
            .budget
            .get_or_init(|| {
                let (b, d) = host()?.shared_buffer(256)?;
                Some((b, d as usize))
            })
            .as_ref()?;
        let mut deferred = self.deferred();
        if !deferred.budget_zeroed {
            deferred.budget_zeroed = true;
            let at = *data;
            // SAFETY: the list's own mapped 256-byte buffer, zeroed before it runs
            // and read back once the submission finishes.
            deferred.copies.push(Step::Host(Box::new(move || unsafe {
                let words = at as *mut u32;
                for i in 0..8 {
                    words.add(i).write_volatile(0);
                }
            })));
            deferred.after.push(Box::new(move || unsafe {
                let words = at as *const u32;
                let refused = words.add(3).read_volatile();
                let biggest = words.add(4).read_volatile();
                let mesh_cap = words.add(5).read_volatile();
                if refused > 0 {
                    INDIRECT_BUDGET_REFUSED.fetch_add(u64::from(refused), Ordering::Relaxed);
                    INDIRECT_LISTS_OVER_BUDGET.fetch_add(1, Ordering::Relaxed);
                }
                if biggest > 0 {
                    INDIRECT_BUDGET_BIGGEST.fetch_max(u64::from(biggest), Ordering::Relaxed);
                }
                if mesh_cap > 0 {
                    INDIRECT_MESH_CAP_REFUSED.fetch_add(u64::from(mesh_cap), Ordering::Relaxed);
                }
                MESH_GROUPS.fetch_add(u64::from(words.add(6).read_volatile()), Ordering::Relaxed);
                MESH_RECORDS.fetch_add(u64::from(words.add(7).read_volatile()), Ordering::Relaxed);
            }));
        }
        // SAFETY: a live buffer.
        Some(unsafe { buffer.GetGPUVirtualAddress() })
    }

    /// Separate indirect-work budget buffer for `COMPUTE`-queue `async_mesh` passes.
    pub(crate) fn async_budget(&self) -> Option<u64> {
        let (buffer, data) = self
            .async_budget
            .get_or_init(|| {
                let (b, d) = host()?.shared_buffer(256)?;
                Some((b, d as usize))
            })
            .as_ref()?;
        let mut deferred = self.deferred();
        if !deferred.async_budget_zeroed {
            deferred.async_budget_zeroed = true;
            let at = *data;
            // SAFETY: this list's own mapped 256-byte async budget buffer.
            deferred.copies.push(Step::Host(Box::new(move || unsafe {
                let words = at as *mut u32;
                for i in 0..6 {
                    words.add(i).write_volatile(0);
                }
            })));
            deferred.after.push(Box::new(move || unsafe {
                let words = at as *const u32;
                let refused = words.add(3).read_volatile();
                let biggest = words.add(4).read_volatile();
                let mesh_cap = words.add(5).read_volatile();
                if refused > 0 {
                    INDIRECT_BUDGET_REFUSED.fetch_add(u64::from(refused), Ordering::Relaxed);
                    INDIRECT_LISTS_OVER_BUDGET.fetch_add(1, Ordering::Relaxed);
                }
                if biggest > 0 {
                    INDIRECT_BUDGET_BIGGEST.fetch_max(u64::from(biggest), Ordering::Relaxed);
                }
                if mesh_cap > 0 {
                    INDIRECT_MESH_CAP_REFUSED.fetch_add(u64::from(mesh_cap), Ordering::Relaxed);
                }
            }));
        }
        // SAFETY: a live buffer.
        Some(unsafe { buffer.GetGPUVirtualAddress() })
    }

    /// The list's argument buffer, at least `bytes` long, and the state it is
    /// in (`COMMON`, or `INDIRECT_ARGUMENT` when `keep_readable` left it
    /// readable from the execution before; Marvisak PR #3307).
    pub(crate) fn arguments(
        &self,
        bytes: u64,
        keep_readable: bool,
    ) -> Option<(ID3D12Resource, D3D12_RESOURCE_STATES)> {
        let mut arguments = self.arguments.lock().unwrap_or_else(|e| e.into_inner());
        let state = if arguments.readable {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        } else {
            D3D12_RESOURCE_STATE_COMMON
        };
        if let Some((b, _)) = arguments
            .buffer
            .as_ref()
            .filter(|(_, width)| *width >= bytes)
        {
            let b = b.clone();
            arguments.readable = keep_readable;
            return Some((b, state));
        }
        let width = bytes.next_power_of_two().max(1 << 16);
        let (made, _) = host()?.shared_buffer(width)?;
        name(&made, || "indirect arguments".into());
        // Commands recorded earlier may still name the smaller one: transition
        // it back to COMMON before retiring it.
        if let Some((old, _)) = arguments.buffer.replace((made.clone(), width)) {
            if arguments.readable {
                // SAFETY: an open list and a live buffer in `INDIRECT_ARGUMENT`.
                unsafe {
                    self.list.ResourceBarrier(&[transition(
                        &old,
                        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                        D3D12_RESOURCE_STATE_COMMON,
                    )])
                };
            }
            self.keep(&old);
        }
        arguments.readable = keep_readable;
        Some((made, D3D12_RESOURCE_STATE_COMMON))
    }

    /// Whether this list already kept `pipeline` since its reset (Marvisak PR #3307).
    pub(crate) fn holds_pipeline(&self, pipeline: usize) -> bool {
        self.kept_pipeline.swap(pipeline, Ordering::Relaxed) == pipeline
    }

    /// Keeps `object` alive until the list is reset (deduplicated per raw
    /// pointer so repeated draws skip COM `QueryInterface`/`AddRef`/`Release`).
    pub(crate) fn keep(&self, object: &impl Interface) {
        let ptr = object.as_raw() as usize;
        let mut deferred = self.deferred();
        if !deferred.kept_ptrs.insert(ptr) {
            return;
        }
        if let Ok(object) = object.cast::<windows::core::IUnknown>() {
            deferred.kept.push(object);
        }
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    /// Runs `work` when the list is submitted, in order with its copies.
    /// `work` may write title memory (refreshes after it copy again).
    pub(crate) fn defer(&self, work: impl Fn() + Send + 'static) {
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Run(Box::new(work)));
        deferred.refreshed.clear();
        deferred.gpu_written.clear();
        self.state_epoch.fetch_add(1, Ordering::Relaxed);
    }

    /// As [`HostList::defer`], for work that writes only host memory.
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work)));
    }

    /// Brings a texture's staging buffer and host texture `copy` up to date
    /// when the list is submitted (`crate::bindless::uploads`), keeping
    /// both alive until the list is reset.
    pub(crate) fn defer_texture(
        &self,
        staging: std::sync::Arc<crate::texture::Staging>,
        copy: std::sync::Arc<crate::resource::HostTexture>,
    ) {
        self.deferred().copies.push(Step::Texture(staging, copy));
    }

    /// Runs the list's submission-time steps; refreshes go into `batch`
    /// (the title's big buffers, a 174 MB one among them, are read by most
    /// lists of a submission, through many ranges).
    fn run_deferred(&self, batch: &mut Batch) {
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        for step in &self.deferred().copies {
            let started = std::time::Instant::now();
            #[cfg(feature = "diagnostics")]
            let _timed = crate::watch::Timed(
                started,
                match step {
                    Step::Refresh(..) => C::StepRefreshUs,
                    Step::Copy(..) | Step::Fill(..) => C::StepCopyUs,
                    Step::Run(_) | Step::Host(_) => C::StepWorkUs,
                    Step::GpuWrite(..) => C::StepGpuWriteUs,
                    Step::Texture(..) => C::StepTextureUs,
                    Step::Heap(_) => C::StepHeapUs,
                    Step::Memory(_) => C::StepMemoryUs,
                },
            );
            let copied = match step {
                &Step::Copy(dst, src, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, len as u64);
                    }
                    batch.title_written();
                    crate::descriptor::prep_wrote_heap(dst, len);
                    copy_mapped(dst as *mut u8, src as *const u8, len, true);
                    len
                }
                &Step::Fill(dst, src, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, len as u64);
                    }
                    crate::descriptor::prep_wrote_heap(dst, len);
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                    len
                }
                Step::Refresh(shadow, address, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Refreshes, 1);
                        add(C::RefreshBytes, *len as u64);
                    }
                    batch.add(shadow, *address, *len);
                    continue;
                }
                Step::Run(work) | Step::Host(work) => {
                    if matches!(step, Step::Run(_)) {
                        batch.title_written();
                        crate::descriptor::prep_wrote_any();
                    }
                    work();
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Runs, 1);
                        add(C::RunUs, started.elapsed().as_micros() as u64);
                    }
                    continue;
                }
                Step::GpuWrite(shadow, address, len, marked, _) => {
                    // The shaders start from the title's data, which a
                    // snapshot must hold (marked ranges keep none).
                    if !marked {
                        batch.flush();
                    }
                    shadow.writing(*address, *len, *marked);
                    continue;
                }
                // Brought up to date before the submission's lists were made.
                Step::Texture(..) => continue,
                Step::Heap(viewed) => {
                    crate::bindless::refresh(viewed, |s, a, l| batch.add(s, a, l));
                    continue;
                }
                &Step::Memory(heap) => {
                    crate::memory::prepare(heap, |s, a, l| batch.add(s, a, l));
                    continue;
                }
            };
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
        }
    }
}

/// A submission's refreshes not done yet, merged per buffer copy into the
/// range that covers them: done before a step that writes title memory or
/// gives a range to shaders, and before the lists run.
///
/// Also the textures brought up to date in the submission so far: most
/// lists of a world submission sample the same textures, and a texture in
/// physical-page memory is hashed whole each time it is checked. Checked
/// once, it is checked again only after a step that writes title memory.
///
/// A copy's range brought up to date is not copied again in the submission
/// until a step writes title memory: every list of a world submission using
/// title memory asks for every copy whole. What the title's threads write
/// meanwhile is for later submissions (on the console it would race the
/// GPU).
/// Group 2 `Batch::flush` counters: `[parallel_flushes, total_flush_us]`.
static G2_FLUSH_STATS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

fn parallel_flush_on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::parallel_flush()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_PARALLEL_FLUSH").is_some_and(|v| v == "1"))
    }
}

/// Startup-only VRAM shadow budget in MiB (`VICTORY_VRAM_SHADOW_MB`, default 0 = off).
pub(crate) fn vram_shadow_mb() -> u64 {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::vram_shadow_mb()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static MB: OnceLock<u64> = OnceLock::new();
        *MB.get_or_init(|| {
            std::env::var("VICTORY_VRAM_SHADOW_MB")
                .ok()
                .and_then(|v| match v.trim().to_ascii_lowercase().as_str() {
                    "0" | "off" | "false" => Some(0),
                    "1" | "on" | "true" => Some(512),
                    s => s.parse::<u64>().ok().filter(|&n| n <= 65_536),
                })
                .unwrap_or(0)
        })
    }
}

pub(crate) fn vram_shadow_enabled() -> bool {
    vram_shadow_mb() > 0
}

/// Live-safe local VRAM admission reserve in MiB (`VICTORY_VRAM_GATE`, default 0 = off).
pub(crate) fn vram_gate_mb() -> u64 {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::vram_gate_mb()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static MB: OnceLock<u64> = OnceLock::new();
        *MB.get_or_init(|| {
            std::env::var("VICTORY_VRAM_GATE")
                .ok()
                .and_then(|v| match v.trim().to_ascii_lowercase().as_str() {
                    "0" | "off" | "false" => Some(0),
                    "1" | "on" | "true" => Some(1024),
                    s => s.parse::<u64>().ok().filter(|&n| n <= 65_536),
                })
                .unwrap_or(0)
        })
    }
}

/// Group 3 VRAM shadow & gate counters:
/// 0: upload bytes, 1: readback bytes, 2: upload us, 3: readback us, 4: gate denied.
static G3_VRAM_STATS: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Gates optional local VRAM growth against `budget - reserve` (`VICTORY_VRAM_GATE`,
/// adapted from iLucasRT/VInAMD PR #1). Always returns `true` when disabled (`0`).
pub(crate) fn admit_local_vram(bytes: u64, speculative: bool) -> bool {
    let reserve_mb = vram_gate_mb();
    if reserve_mb == 0 {
        return true;
    }
    let Some([(used_mb, budget_mb), _]) = video_memory() else {
        return true;
    };
    if budget_mb <= 0.0 {
        return true;
    }
    let budget = (budget_mb * 1e6) as u64;
    let used = (used_mb * 1e6) as u64;
    let reserve = reserve_mb << 20;
    let ceiling = budget.saturating_sub(reserve);
    let extra = if speculative && reserve_mb >= 1024 {
        512 << 20
    } else {
        0
    };
    let limit = ceiling.saturating_sub(extra);
    let ok = used.saturating_add(bytes) <= limit;
    if !ok {
        G3_VRAM_STATS[4].fetch_add(1, Ordering::Relaxed);
    }
    ok
}

/// Merges `[from, to)` into sorted disjoint `ranges`, bridging gaps `<= gap` bytes.
fn merge_range_into(ranges: &mut Vec<(usize, usize)>, mut from: usize, mut to: usize, gap: usize) {
    if from >= to {
        return;
    }
    let pos = ranges.partition_point(|&(_, b)| b.saturating_add(gap) < from);
    let mut end_idx = pos;
    while end_idx < ranges.len() && ranges[end_idx].0 <= to.saturating_add(gap) {
        from = from.min(ranges[end_idx].0);
        to = to.max(ranges[end_idx].1);
        end_idx += 1;
    }
    if pos == end_idx {
        ranges.insert(pos, (from, to));
    } else {
        ranges[pos] = (from, to);
        if end_idx > pos + 1 {
            ranges.drain(pos + 1..end_idx);
        }
    }
}

#[derive(Default)]
struct Batch {
    refreshes: Vec<(std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>,
    /// Where each copy's refresh is in `refreshes`, by copy.
    pending: std::collections::HashMap<usize, usize>,
    /// The ranges of each copy brought up to date since the last title
    /// write, by copy (held, so that its address names no other).
    current: std::collections::HashMap<usize, (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>,
}

impl Batch {
    fn add(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        // Nothing to copy: a world submission asks for every copy its heaps'
        // views and page tables reach (~9,000), a few of them written.
        if len == 0 || shadow.clean() {
            return;
        }
        let (key, end) = (std::sync::Arc::as_ptr(shadow) as usize, address.saturating_add(len));
        if self
            .current
            .get(&key)
            .is_some_and(|(_, cur)| cur.iter().any(|&(a, b)| a <= address && end <= b))
        {
            return;
        }
        // Task L (`copy_sub=1`): keep disjoint sub-ranges separate when >256 KiB apart
        // so touching two ends of a 50-174 MB buffer never copies the untouched middle.
        let gap = if crate::watch::copy_sub() {
            4 * crate::watch::PAGE
        } else {
            usize::MAX
        };
        match self.pending.get(&key) {
            Some(&i) => {
                merge_range_into(&mut self.refreshes[i].1, address, end, gap);
            }
            None => {
                self.pending.insert(key, self.refreshes.len());
                self.refreshes.push((shadow.clone(), vec![(address, end)]));
            }
        }
    }

    /// Before a step that writes title memory: pending refreshes are done
    /// first, and textures are checked again after it.
    fn title_written(&mut self) {
        self.flush();
        self.current.clear();
    }

    /// Does the refreshes; returns the bytes copied.
    fn flush(&mut self) -> usize {
        self.pending.clear();
        let mut items: Vec<_> = self.refreshes.drain(..).collect();
        if items.is_empty() {
            return 0;
        }
        let flush_started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let _timed = crate::watch::Timed(flush_started, crate::copystat::C::FlushUs);
        #[cfg(feature = "diagnostics")]
        let _fl_scope = crate::copystat::StepScope::enter(
            crate::copystat::SubmitStep::BatchFlush as u8,
        );
        #[cfg(feature = "diagnostics")]
        let ((vp0, gw0), flt0) = (
            crate::copystat::step_kern_mono(crate::copystat::SubmitStep::BatchFlush as u8),
            crate::copystat::page_faults(),
        );
        let item_span = |ranges: &[(usize, usize)]| -> usize {
            ranges.iter().map(|&(f, t)| t.saturating_sub(f)).sum()
        };
        let total_span: usize = items.iter().map(|(_, r)| item_span(r)).sum();
        let wp_threads = crate::texture::work_pool_threads();
        let run_par = if wp_threads >= 2 {
            items.len() >= 2
        } else if parallel_flush_on() {
            items.len() >= 2
        } else {
            items.len() >= 4 && total_span >= (256 << 10)
        };
        let update_one = |shadow: &crate::shadow::Shadow, ranges: &[(usize, usize)]| -> (usize, u64) {
            let started = std::time::Instant::now();
            let mut copied = 0usize;
            for &(from, to) in ranges {
                copied += shadow.update(from, to.saturating_sub(from));
            }
            (copied, started.elapsed().as_micros() as u64)
        };
        let (results, used_threads): (Vec<(usize, u64)>, usize) = if run_par && wp_threads >= 2 {
            G2_FLUSH_STATS[0].fetch_add(1, Ordering::Relaxed);
            // Sort largest span first so stragglers start immediately on worker 0.
            items.sort_unstable_by_key(|(_, r)| std::cmp::Reverse(item_span(r)));
            let copied_out: Vec<std::sync::atomic::AtomicUsize> =
                (0..items.len()).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect();
            let us_out: Vec<std::sync::atomic::AtomicU64> =
                (0..items.len()).map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
            let used = crate::texture::in_parallel_work(items.len(), 1, |i| {
                let (ref shadow, ref ranges) = items[i];
                let (copied, us) = update_one(shadow, ranges);
                copied_out[i].store(copied, Ordering::Relaxed);
                us_out[i].store(us, Ordering::Relaxed);
            });
            let res = copied_out
                .into_iter()
                .zip(us_out)
                .map(|(c, u)| (c.into_inner(), u.into_inner()))
                .collect();
            (res, used)
        } else if run_par {
            G2_FLUSH_STATS[0].fetch_add(1, Ordering::Relaxed);
            // Every item names a distinct `Arc<Shadow>` (merged by `pending`),
            // so their host mappings and per-shadow state are strictly disjoint.
            let out: Vec<Mutex<(usize, u64)>> =
                (0..items.len()).map(|_| Mutex::new((0, 0))).collect();
            crate::texture::in_parallel(items.len(), |i| {
                let (ref shadow, ref ranges) = items[i];
                *out[i].lock().unwrap_or_else(|e| e.into_inner()) = update_one(shadow, ranges);
            });
            let res = out
                .into_iter()
                .map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner()))
                .collect();
            let legacy_t = std::thread::available_parallelism()
                .map_or(4, |n| n.get() / 4)
                .clamp(1, 4)
                .min(items.len());
            (res, legacy_t)
        } else {
            let res = items
                .iter()
                .map(|(shadow, ranges)| update_one(shadow, ranges))
                .collect();
            (res, 1)
        };
        let flush_us = flush_started.elapsed().as_micros() as u64;
        G2_FLUSH_STATS[1].fetch_add(flush_us, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            let ((vp1, gw1), flt1) = (
                crate::copystat::step_kern_mono(crate::copystat::SubmitStep::BatchFlush as u8),
                crate::copystat::page_faults(),
            );
            let flt_d = flt1.saturating_sub(flt0);
            crate::copystat::note_step_faults(crate::copystat::SubmitStep::BatchFlush as u8, flt_d);
            crate::copystat::submit_step_us(crate::copystat::SubmitStep::BatchFlush, flush_us);
            let mut total_copied = 0u64;
            let mut top = (0usize, 0usize, 0usize, 0u64);
            for ((_, ranges), &(copied, us)) in items.iter().zip(&results) {
                total_copied += copied as u64;
                if us > top.3 {
                    let from = ranges.first().map_or(0, |&(a, _)| a);
                    top = (from, item_span(ranges), copied, us);
                }
            }
            crate::copystat::note_slow_flush(crate::copystat::SlowFlush {
                us: flush_us,
                items: items.len() as u32,
                span_bytes: total_span as u64,
                copied_bytes: total_copied,
                threads: used_threads as u32,
                vp_calls: vp1.saturating_sub(vp0),
                gw_us: gw1.saturating_sub(gw0),
                faults: flt_d,
                top_addr: top.0,
                top_span: top.1,
                top_copied: top.2,
                top_us: top.3,
            });
            drop(_fl_scope);
        }
        let _ = used_threads;
        let mut total = 0;
        for ((shadow, ranges), (copied, us)) in items.into_iter().zip(results) {
            let span = item_span(&ranges);
            let first_from = ranges.first().map_or(0, |&(a, _)| a);
            #[cfg(feature = "diagnostics")]
            crate::copystat::range(first_from, span, copied, us, 0);
            let _ = first_from;
            PREPARING[0].fetch_add(us, Ordering::Relaxed);
            PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
            total += copied;
            let key = std::sync::Arc::as_ptr(&shadow) as usize;
            let (_, cur) = self.current.entry(key).or_insert_with(|| (shadow, Vec::new()));
            for (from, to) in ranges {
                merge_range_into(cur, from, to, 0);
            }
        }
        total
    }
}

/// Copies title memory at submission. The ranges were checked against their
/// resources when recorded, but the title may since have unmapped pages of
/// them (tiled memory, page mappings), which read as zeros here; a title
/// destination (`title_dst`) that is not all mapped takes nothing from its
/// first unmapped page on.
///
/// The copy runs in the kernel (`ReadProcessMemory`), which reports an
/// unmapped page of the source, or of the destination it writes, instead of
/// faulting. Asking `VirtualQuery` first cost about 2 ms per copy in the
/// title's big pools (it walks the page tables to the region's end), which
/// made copies run at 100-200 MB/s; a title destination is asked only once
/// its copy has failed (asked before each, the world's 80 copies per frame
/// cost 60 ms).
pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) {
    #[cfg(feature = "diagnostics")]
    match crate::copystat::mode() {
        1 => {
            // SAFETY: timing only: the caller vouches for the source.
            unsafe { std::ptr::copy(src, dst, len) };
            return;
        }
        2 => return,
        _ => {}
    }
    if len == 0 {
        return;
    }
    // The kernel writes the destination: it must not be guarded meanwhile.
    let _writing = title_dst.then(|| crate::watch::writing(dst as usize, len));
    #[cfg(feature = "diagnostics")]
    let moved = std::time::Instant::now();
    let whole = read(src, dst, len);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::MoveUs, moved.elapsed().as_micros() as u64);
    if whole {
        return;
    }
    // The copy stopped at an unmapped page. One of a title destination ends
    // it: the retries below write the destination themselves (zeros for
    // what cannot be read), and would fault there.
    if title_dst && !crate::texture::committed(dst, len) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::Fallbacks, 1);
    #[cfg(feature = "diagnostics")]
    let _timed = crate::watch::Timed(std::time::Instant::now(), crate::copystat::C::FallbackUs);
    // Something is unmapped: page by page (64 KiB, then 4 KiB in a piece
    // that fails), zeros for what cannot be read.
    for_pieces(src as usize, len, 64 << 10, |at, n| {
        let to = dst.wrapping_add(at - src as usize);
        if !read(at as *const u8, to, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                let to = dst.wrapping_add(at - src as usize);
                if !read(at as *const u8, to, n) {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
                    // SAFETY: inside the destination, which is mapped.
                    unsafe { to.write_bytes(0, n) };
                }
            });
        }
    });
}

/// Reads title memory at `src` into `dst`; false if a page of it is not
/// readable.
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    read(src, dst.as_mut_ptr(), dst.len())
}

/// Copies `len` bytes from `src` to `dst`: via user-space `rep movsb` when
/// `VICTORY_SAFE_COPY` / live `safe_copy` is on, else in the kernel via
/// `ReadProcessMemory`. Returns false if a source page is not readable or a
/// destination page not writable (bytes before that page may have been copied).
fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    if crate::safecopy::on() {
        // SAFETY: `safecopy::on()` ensured the VEH handler is installed; any
        // unmapped/unwritable page redirects to the failing exit.
        return unsafe { crate::safecopy::copy(dst, src, len) };
    }
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut done = 0;
    // SAFETY: the destination is `len` bytes the caller may write, host
    // memory or title memory; the kernel checks both ranges, and a page it
    // cannot read or write fails the call instead of faulting.
    unsafe { ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, &mut done) != 0 }
}

/// Copies host memory into title memory after a submission (what shaders
/// wrote), leaving pages that are not mapped alone.
///
/// Through [`read`]: the kernel refuses an unmapped destination page as it
/// does a source page. `WriteProcessMemory` makes the same copy, but asks
/// for the destination's region first, at `VirtualQuery`'s cost (see
/// [`copy_mapped`]): 0.35 ms for each piece of the world's copy-back, 39 ms
/// per frame.
pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) {
    let write = |at: usize, n: usize| read(src.wrapping_add(at - dst as usize), at as *mut u8, n);
    if len == 0 || write(dst as usize, len) {
        return;
    }
    for_pieces(dst as usize, len, 64 << 10, |at, n| {
        if !write(at, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                write(at, n);
            });
        }
    });
}

/// Calls `f` with the pieces of `[start, start + len)` cut at multiples of
/// `step`.
fn for_pieces(start: usize, len: usize, step: usize, mut f: impl FnMut(usize, usize)) {
    let end = start + len;
    let mut at = start;
    while at < end {
        let next = ((at / step + 1) * step).min(end);
        f(at, next - at);
        at = next;
    }
}

#[cfg(test)]
mod title_copies {
    use super::{copy_mapped, write_mapped};
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
        VirtualAlloc, VirtualFree, VirtualProtect,
    };

    const BLOCK: usize = 64 << 10;

    /// Three reserved blocks, the first and the last committed and filled
    /// with `fill`: title memory with an unmapped block in it.
    fn holed(fill: u8) -> *mut u8 {
        // SAFETY: a fresh reservation; the committed blocks are ours to fill.
        unsafe {
            let base =
                VirtualAlloc(std::ptr::null(), 3 * BLOCK, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            for block in [0, 2] {
                let at = base.add(block * BLOCK);
                assert!(!VirtualAlloc(at.cast(), BLOCK, MEM_COMMIT, PAGE_READWRITE).is_null());
                at.write_bytes(fill, BLOCK);
            }
            base
        }
    }

    fn block<'a>(base: *const u8, n: usize) -> &'a [u8] {
        // SAFETY: tests ask for committed blocks only.
        unsafe { std::slice::from_raw_parts(base.add(n * BLOCK), BLOCK) }
    }

    fn release(base: *mut u8) {
        // SAFETY: a reservation of `holed`.
        assert_ne!(unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) }, 0);
    }

    fn pattern() -> Vec<u8> {
        (0..3 * BLOCK).map(|i| (i % 251) as u8 + 1).collect()
    }

    #[test]
    fn title_copies_reach_mapped_destinations_and_stop_at_unmapped_pages() {
        let from = pattern();
        // All mapped: copied, through a destination that was never asked.
        let to = holed(0xee);
        copy_mapped(to, from.as_ptr(), BLOCK, true);
        assert_eq!(block(to, 0), &from[..BLOCK]);
        release(to);
        // An unmapped block in the destination: nothing faults, and nothing
        // arrives from that block on.
        let to = holed(0xee);
        copy_mapped(to, from.as_ptr(), 3 * BLOCK, true);
        assert!(block(to, 2).iter().all(|&b| b == 0xee));
        release(to);
        // An unmapped block in the source reads as zeros.
        let holes = holed(7);
        let mut to = vec![0xeeu8; 3 * BLOCK];
        copy_mapped(to.as_mut_ptr(), holes, 3 * BLOCK, true);
        assert!(to[..BLOCK].iter().all(|&b| b == 7));
        assert!(to[BLOCK..2 * BLOCK].iter().all(|&b| b == 0));
        assert!(to[2 * BLOCK..].iter().all(|&b| b == 7));
        release(holes);
    }

    #[test]
    fn copy_back_writes_mapped_pages_only() {
        let from = pattern();
        let to = holed(0xee);
        write_mapped(to, from.as_ptr(), 3 * BLOCK);
        assert_eq!(block(to, 0), &from[..BLOCK]);
        assert_eq!(block(to, 2), &from[2 * BLOCK..]);
        release(to);
        // Neither aligned nor whole: the bytes around the range stay.
        let to = holed(0xee);
        // SAFETY: inside the first block.
        write_mapped(unsafe { to.add(100) }, from.as_ptr(), BLOCK - 300);
        let first = block(to, 0);
        assert_eq!(first[100..BLOCK - 200], from[..BLOCK - 300]);
        let around = first[..100].iter().chain(&first[BLOCK - 200..]);
        assert!(around.into_iter().all(|&b| b == 0xee));
        // A page that is mapped but not writable is not written either
        // (guarded title blocks are opened before they are copied back).
        let mut old = 0;
        // SAFETY: a committed block of ours.
        let protected =
            unsafe { VirtualProtect(to.add(2 * BLOCK).cast(), BLOCK, PAGE_READONLY, &mut old) };
        assert_ne!(protected, 0);
        // SAFETY: the third block.
        write_mapped(unsafe { to.add(2 * BLOCK) }, from.as_ptr(), BLOCK);
        assert!(block(to, 2).iter().all(|&b| b == 0xee));
        release(to);
    }
}

impl Host {
    /// A buffer in the default heap that shaders may write, in COMMON state
    /// (buffers are promoted from there on first use).
    pub(crate) fn uav_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        };
        if let Err(e) = made {
            tracing::warn!(size, error = %e, "no shader-writable buffer");
            return None;
        }
        buffer
    }

    /// Whether the host adapter uses unified memory architecture (APUs, WARP).
    pub(crate) fn is_uma(&self) -> bool {
        static UMA: OnceLock<bool> = OnceLock::new();
        *UMA.get_or_init(|| {
            let mut arch = D3D12_FEATURE_DATA_ARCHITECTURE::default();
            // SAFETY: valid D3D12 feature query.
            unsafe {
                self.device.CheckFeatureSupport(
                    D3D12_FEATURE_ARCHITECTURE,
                    (&raw mut arch).cast(),
                    size_of_val(&arch) as u32,
                )
            }
            .is_ok()
                && arch.UMA.as_bool()
        })
    }

    /// Configured VRAM budget (bytes) for hot shadow buffers on discrete GPUs
    /// (`VICTORY_VRAM_SHADOW_MB`, default `0` = off; Marvisak PR #3312 + cap).
    pub(crate) fn vram_shadow_budget(&self) -> u64 {
        let cap_mb = vram_shadow_mb();
        if cap_mb == 0 || self.is_uma() {
            return 0;
        }
        let cap = cap_mb << 20;
        if let Some([(_, budget_mb), _]) = video_memory()
            && budget_mb > 0.0
        {
            let quarter = ((budget_mb * 1_000_000.0) as u64) / 4;
            return cap.min(quarter.max(64 << 20));
        }
        cap
    }

    /// A GPU-only buffer of `size` bytes in the copy-destination state.
    pub(crate) fn default_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        self.default_buffer_with(size, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST)
    }

    /// A GPU-only buffer of `size` bytes with unordered-access support in the
    /// common state (Marvisak PR #3312).
    pub(crate) fn default_uav_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        self.default_buffer_with(
            size,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )
    }

    fn default_buffer_with(
        &self,
        size: u64,
        flags: D3D12_RESOURCE_FLAGS,
        state: D3D12_RESOURCE_STATES,
    ) -> Option<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                state,
                None,
                &mut buffer,
            )
        };
        made.ok().and(buffer)
    }

    /// Streams dirty CPU shadow ranges into VRAM via a reusable 64 MiB upload ring
    /// and syncs dirty page-table/bitmap metadata before GPU lists run (PR #3312).
    fn upload_vram_copies(&self, uploads: &[crate::shadow::VramCopy], submitted: &mut u64) {
        if uploads.is_empty() && !crate::memory::needs_vram_pre() && !crate::shadow::has_vram_bitmaps() {
            return;
        }
        let t0 = Instant::now();
        const RING_BYTES: u64 = 64 << 20;
        static RING: Mutex<Option<(ID3D12Resource, usize)>> = Mutex::new(None);
        let (ring_buf, ring_ptr) = {
            let mut guard = RING.lock().unwrap_or_else(|e| e.into_inner());
            let (buf, ptr) = guard.get_or_insert_with(|| {
                let (b, p) = self.upload_buffer(RING_BYTES).expect("vram upload ring");
                (b, p as usize)
            });
            (buf.clone(), *ptr as *mut u8)
        };
        let mut offset = 0u64;
        let mut bytes_total = 0u64;
        let mut batch: Vec<(ID3D12Resource, u64, u64, u64)> = Vec::new();
        let flush = |batch: &mut Vec<(ID3D12Resource, u64, u64, u64)>, submitted: &mut u64, sync_meta: bool, wait: bool| {
            if batch.is_empty() && !sync_meta {
                return;
            }
            let fence_val = wait.then(|| {
                *submitted += 1;
                *submitted
            });
            self.run_copy_list(
                |list| {
                    for (dst, dst_off, src_off, len) in batch.iter() {
                        // SAFETY: valid upload ring and destination VRAM buffer regions.
                        unsafe { list.CopyBufferRegion(dst, *dst_off, &ring_buf, *src_off, *len) };
                    }
                    if sync_meta {
                        crate::memory::sync_vram_pre(list);
                        crate::shadow::sync_bitmaps_pre(list);
                    }
                },
                fence_val,
            );
            batch.clear();
        };
        for u in uploads {
            bytes_total += u.len;
            let mut done = 0u64;
            while done < u.len {
                let mut avail = RING_BYTES - offset;
                if avail == 0 {
                    flush(&mut batch, submitted, false, true);
                    offset = 0;
                    avail = RING_BYTES;
                }
                let chunk = (u.len - done).min(avail);
                // SAFETY: `u.src_ptr + done` kept live by `u._cpu`; `ring_ptr + offset` mapped.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        (u.src_ptr as *const u8).add(done as usize),
                        ring_ptr.add(offset as usize),
                        chunk as usize,
                    );
                }
                batch.push((u.dst.clone(), u.dst_off + done, offset, chunk));
                offset = (offset + chunk).next_multiple_of(16).min(RING_BYTES);
                done += chunk;
            }
        }
        flush(&mut batch, submitted, true, false);
        G3_VRAM_STATS[0].fetch_add(bytes_total, Ordering::Relaxed);
        G3_VRAM_STATS[2].fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    /// Gathers GPU-written VRAM shadow ranges for `runs` and copies them plus
    /// VRAM dirty bitmaps back to CPU backing via a reusable 32 MiB readback ring.
    fn readback_vram_for_runs(&self, runs: &[&HostList], submitted: &mut u64) {
        let mut seen = std::collections::HashSet::new();
        let mut reads = Vec::new();
        for list in runs {
            for step in &list.deferred().copies {
                if let Step::GpuWrite(shadow, address, len, _, _) = step
                    && seen.insert((std::sync::Arc::as_ptr(shadow) as usize, *address, *len))
                    && let Some((cpu_ptr, base, start, buf_len)) = shadow.vram_readback()
                {
                    let s = (*address as u64).max(start);
                    let e = ((*address + *len) as u64).min(start + buf_len);
                    if e > s {
                        let off_in_shadow = s - start;
                        reads.push((
                            shadow.buffer.clone(),
                            base + off_in_shadow,
                            cpu_ptr + off_in_shadow as usize,
                            e - s,
                        ));
                    }
                }
            }
        }
        if reads.is_empty() && !crate::memory::needs_vram_post() && !crate::shadow::has_vram_bitmaps() {
            return;
        }
        let t0 = Instant::now();
        const RING_BYTES: u64 = 32 << 20;
        static RING: Mutex<Option<(ID3D12Resource, usize)>> = Mutex::new(None);
        let (ring_buf, ring_ptr) = {
            let mut guard = RING.lock().unwrap_or_else(|e| e.into_inner());
            let (buf, ptr) = guard.get_or_insert_with(|| {
                let (b, p) = self.mapped_buffer(RING_BYTES, true).expect("vram readback ring");
                (b, p as usize)
            });
            (buf.clone(), *ptr as *mut u8)
        };
        let mut offset = 0u64;
        let mut bytes_total = 0u64;
        let mut batch: Vec<(ID3D12Resource, u64, u64, usize, u64)> = Vec::new();
        let flush = |batch: &mut Vec<(ID3D12Resource, u64, u64, usize, u64)>, submitted: &mut u64, sync_meta: bool| {
            *submitted += 1;
            let fence_val = *submitted;
            self.run_copy_list(
                |list| {
                    for (src, src_off, dst_off, _, len) in batch.iter() {
                        // SAFETY: valid VRAM buffer and readback ring regions.
                        unsafe { list.CopyBufferRegion(&ring_buf, *dst_off, src, *src_off, *len) };
                    }
                    if sync_meta {
                        crate::memory::sync_vram_post(list);
                        crate::shadow::sync_bitmaps_post(list);
                    }
                },
                Some(fence_val),
            );
            for (_, _, ring_off, cpu_ptr, len) in batch.drain(..) {
                // SAFETY: GPU finished writing `ring_buf`; `cpu_ptr` valid for `len` bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        ring_ptr.add(ring_off as usize),
                        cpu_ptr as *mut u8,
                        len as usize,
                    );
                }
            }
        };
        for (src, src_off, cpu_ptr, total_len) in &reads {
            bytes_total += *total_len;
            let mut done = 0u64;
            while done < *total_len {
                let mut avail = RING_BYTES - offset;
                if avail == 0 {
                    flush(&mut batch, submitted, false);
                    offset = 0;
                    avail = RING_BYTES;
                }
                let chunk = (*total_len - done).min(avail);
                batch.push((src.clone(), *src_off + done, offset, *cpu_ptr + done as usize, chunk));
                offset = (offset + chunk).next_multiple_of(16).min(RING_BYTES);
                done += chunk;
            }
        }
        flush(&mut batch, submitted, true);
        G3_VRAM_STATS[1].fetch_add(bytes_total, Ordering::Relaxed);
        G3_VRAM_STATS[3].fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    fn run_copy_list<F: FnOnce(&ID3D12GraphicsCommandList)>(&self, record: F, wait_fence: Option<u64>) {
        static CMD: Mutex<Option<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)>> = Mutex::new(None);
        let mut guard = CMD.lock().unwrap_or_else(|e| e.into_inner());
        let (alloc, list) = guard.get_or_insert_with(|| {
            // SAFETY: valid D3D12 device creating a direct allocator and closed command list.
            unsafe {
                let alloc: ID3D12CommandAllocator = self
                    .device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .unwrap();
                let list: ID3D12GraphicsCommandList = self
                    .device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                    .unwrap();
                let _ = list.Close();
                (alloc, list)
            }
        });
        // SAFETY: `alloc` and `list` are exclusively held under `CMD`.
        unsafe {
            let _ = alloc.Reset();
            let _ = list.Reset(&*alloc, None);
            record(list);
            let _ = list.Close();
            let cmd: Option<ID3D12CommandList> = list.cast().ok();
            self.queue.ExecuteCommandLists(&[cmd]);
            if let Some(fence_val) = wait_fence
                && self.queue.Signal(&self.fence, fence_val).is_ok()
                && self.fence.SetEventOnCompletion(fence_val, self.event).is_ok()
            {
                WaitForSingleObject(self.event, INFINITE);
            }
        }
    }

    #[cfg(test)]
    fn run_test_copy_sync<F: FnOnce(&ID3D12GraphicsCommandList)>(&self, record: F) {
        // SAFETY: valid D3D12 device creating a test fence.
        let Ok(fence): windows::core::Result<ID3D12Fence> =
            (unsafe { self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) })
        else {
            return;
        };
        self.run_copy_list(record, None);
        // SAFETY: valid test fence and host event/queue.
        unsafe {
            if self.queue.Signal(&fence, 1).is_ok()
                && fence.SetEventOnCompletion(1, self.event).is_ok()
            {
                WaitForSingleObject(self.event, INFINITE);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn test_upload_buffer(&self, dst: &ID3D12Resource, dst_off: u64, src: *const u8, len: u64) {
        let Some((up, ptr)) = self.upload_buffer(len.max(1)) else { return };
        // SAFETY: `src` valid for `len` bytes; `ptr` mapped.
        unsafe { std::ptr::copy_nonoverlapping(src, ptr, len as usize) };
        self.run_test_copy_sync(|list| {
            // SAFETY: valid test buffer regions.
            unsafe { list.CopyBufferRegion(dst, dst_off, &up, 0, len) };
        });
    }

    #[cfg(test)]
    pub(crate) fn flush_test_vram_uploads(&self) {
        let uploads = crate::shadow::take_vram_uploads();
        if !uploads.is_empty() {
            let mut dummy = 0u64;
            if let Ok(mut guard) = self.submitted.try_lock() {
                self.upload_vram_copies(&uploads, &mut guard);
            } else {
                self.upload_vram_copies(&uploads, &mut dummy);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn test_readback_buffer(&self, src: &ID3D12Resource, src_off: u64, dst: *mut u8, len: u64) {
        let Some((rb, ptr)) = self.mapped_buffer(len.max(1), true) else { return };
        self.run_test_copy_sync(|list| {
            // SAFETY: valid test buffer regions.
            unsafe { list.CopyBufferRegion(&rb, 0, src, src_off, len) };
        });
        // SAFETY: GPU copy finished before fence wait returned.
        unsafe { std::ptr::copy_nonoverlapping(ptr, dst, len as usize) };
    }

    pub(crate) fn upload_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        // (rx580) Counted in `mapped_buffer` (MADE_BYTES).
        self.mapped_buffer(size, false)
    }

    /// A mapped buffer of `size` bytes: upload memory, or (`readback`)
    /// readback memory in the copy-destination state.
    fn mapped_buffer(&self, size: u64, readback: bool) -> Option<(ID3D12Resource, *mut u8)> {
        MADE_BYTES[usize::from(readback)].fetch_add(size, std::sync::atomic::Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: if readback { D3D12_HEAP_TYPE_READBACK } else { D3D12_HEAP_TYPE_UPLOAD },
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of an upload buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    if readback { D3D12_RESOURCE_STATE_COPY_DEST } else { D3D12_RESOURCE_STATE_GENERIC_READ },
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, readback, "no mapped buffer");
                None
            }
        }
    }
}

/// The swap chain formats a presented texture can be copied into: its own
/// family's.
fn swap_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format.0 {
        27..=32 => DXGI_FORMAT_R8G8B8A8_UNORM,
        87 | 90 | 91 => DXGI_FORMAT_B8G8R8A8_UNORM,
        23..=25 => DXGI_FORMAT_R10G10B10A2_UNORM,
        9..=14 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

const BUFFERS: u32 = 2;
const MAX_PLANES: u32 = 8;

/// Built-in fullscreen-triangle compositor for multi-plane `PresentX` calls
/// (e.g. Series S presenting a 1080p scene plane with a 4K UI overlay plane).
struct Compositor {
    format: DXGI_FORMAT,
    root: ID3D12RootSignature,
    opaque: ID3D12PipelineState,
    overlay: ID3D12PipelineState,
    rtv_heap: ID3D12DescriptorHeap,
    srv_heap: ID3D12DescriptorHeap,
    srv_stride: u32,
}

impl Compositor {
    fn new(device: &ID3D12Device, format: DXGI_FORMAT) -> windows::core::Result<Self> {
        const SOURCE: &str = r#"
            Texture2D tex : register(t0);
            SamplerState smp : register(s0);
            void vs(uint id : SV_VertexID, out float4 pos : SV_Position, out float2 uv : TEXCOORD) {
                uv = float2((id << 1) & 2, id & 2);
                pos = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
            }
            float4 ps(float4 pos : SV_Position, float2 uv : TEXCOORD) : SV_Target {
                return tex.Sample(smp, uv);
            }
        "#;
        let compile = |entry: PCSTR, target: PCSTR| -> windows::core::Result<ID3DBlob> {
            let mut code: Option<ID3DBlob> = None;
            let mut errors: Option<ID3DBlob> = None;
            // SAFETY: static source and entry/target strings; out pointers ours.
            let res = unsafe {
                D3DCompile(
                    SOURCE.as_ptr().cast(),
                    SOURCE.len(),
                    s!("present_composite"),
                    None,
                    None,
                    entry,
                    target,
                    0,
                    0,
                    &mut code,
                    Some(&mut errors),
                )
            };
            if let Err(e) = res {
                if let Some(errors) = errors {
                    // SAFETY: the blob's own bytes.
                    let text = unsafe {
                        std::slice::from_raw_parts(
                            errors.GetBufferPointer().cast::<u8>(),
                            errors.GetBufferSize(),
                        )
                    };
                    tracing::warn!("present compositor: {}", String::from_utf8_lossy(text));
                }
                return Err(e);
            }
            code.ok_or_else(windows::core::Error::empty)
        };
        let vs = compile(s!("vs"), s!("vs_5_1"))?;
        let ps = compile(s!("ps"), s!("ps_5_1"))?;
        // SAFETY: compiled shader blobs live through PSO creation.
        unsafe {
            let vs_bytes =
                std::slice::from_raw_parts(vs.GetBufferPointer().cast::<u8>(), vs.GetBufferSize());
            let ps_bytes =
                std::slice::from_raw_parts(ps.GetBufferPointer().cast::<u8>(), ps.GetBufferSize());
            // Wine's D3DCompile does not embed a root signature in the shader blobs.
            let range = D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 1,
                OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
                ..Default::default()
            };
            let parameter = D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: 1,
                        pDescriptorRanges: &range,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            };
            let sampler = D3D12_STATIC_SAMPLER_DESC {
                Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                MaxAnisotropy: 16,
                ComparisonFunc: D3D12_COMPARISON_FUNC_LESS_EQUAL,
                BorderColor: D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE,
                MaxLOD: f32::MAX,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
                ..Default::default()
            };
            let desc = D3D12_ROOT_SIGNATURE_DESC {
                NumParameters: 1,
                pParameters: &parameter,
                NumStaticSamplers: 1,
                pStaticSamplers: &sampler,
                ..Default::default()
            };
            let mut signature = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut signature, None)?;
            let signature = signature.ok_or_else(windows::core::Error::empty)?;
            let signature = std::slice::from_raw_parts(
                signature.GetBufferPointer().cast::<u8>(),
                signature.GetBufferSize(),
            );
            let root: ID3D12RootSignature = device.CreateRootSignature(0, signature)?;
            let make_pso = |blend: bool| -> windows::core::Result<ID3D12PipelineState> {
                let mut rt_blend = D3D12_RENDER_TARGET_BLEND_DESC {
                    RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
                    ..Default::default()
                };
                if blend {
                    rt_blend.BlendEnable = true.into();
                    rt_blend.SrcBlend = D3D12_BLEND_ONE;
                    rt_blend.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
                    rt_blend.BlendOp = D3D12_BLEND_OP_ADD;
                    rt_blend.SrcBlendAlpha = D3D12_BLEND_ONE;
                    rt_blend.DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA;
                    rt_blend.BlendOpAlpha = D3D12_BLEND_OP_ADD;
                }
                let mut blend_desc = D3D12_BLEND_DESC::default();
                blend_desc.RenderTarget[0] = rt_blend;
                let mut rtv_formats = [DXGI_FORMAT_UNKNOWN; 8];
                rtv_formats[0] = format;
                let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
                    VS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: vs_bytes.as_ptr().cast(),
                        BytecodeLength: vs_bytes.len(),
                    },
                    PS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: ps_bytes.as_ptr().cast(),
                        BytecodeLength: ps_bytes.len(),
                    },
                    BlendState: blend_desc,
                    SampleMask: u32::MAX,
                    RasterizerState: D3D12_RASTERIZER_DESC {
                        FillMode: D3D12_FILL_MODE_SOLID,
                        CullMode: D3D12_CULL_MODE_NONE,
                        DepthClipEnable: false.into(),
                        ..Default::default()
                    },
                    PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                    NumRenderTargets: 1,
                    RTVFormats: rtv_formats,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    ..Default::default()
                };
                let pso = device.CreateGraphicsPipelineState(&desc);
                let _ = std::mem::ManuallyDrop::into_inner(desc.pRootSignature);
                pso
            };
            let opaque = make_pso(false)?;
            let overlay = make_pso(true)?;
            let rtv_heap: ID3D12DescriptorHeap =
                device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })?;
            let srv_heap: ID3D12DescriptorHeap =
                device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: MAX_PLANES,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })?;
            let srv_stride =
                device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            Ok(Compositor {
                format,
                root,
                opaque,
                overlay,
                rtv_heap,
                srv_heap,
                srv_stride,
            })
        }
    }
}

#[derive(Default)]
struct Presentation {
    presenter: Option<Presenter>,
    retry: SwapChainRetry,
}

#[derive(Default)]
struct SwapChainRetry {
    next_attempt: Option<Instant>,
}

impl SwapChainRetry {
    /// A desktop can become presentable again. Keep retrying while limiting
    /// the DXGI calls and warnings during the outage.
    fn attempt<T, E>(
        &mut self,
        now: Instant,
        operation: impl FnOnce() -> Result<T, E>,
    ) -> Option<Result<T, E>> {
        if self.next_attempt.is_some_and(|next| now < next) {
            return None;
        }
        let result = operation();
        self.next_attempt = result.is_err().then(|| now + Duration::from_secs(1));
        Some(result)
    }
}

struct Presenter {
    swap_chain: IDXGISwapChain3,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    copy: HostList,
    hwnd: HWND,
    meter: Meter,
    compositor: Option<Compositor>,
    /// AMD frame generation, when on: `swap_chain` is then its proxy
    /// (`crate::framegen`).
    #[cfg(feature = "diagnostics")]
    framegen: Option<crate::framegen::Presentation>,
}

/// The frame rate, shown in the window's caption every second and logged
/// every few seconds.
struct Meter {
    since: std::time::Instant,
    frames: u32,
    #[cfg(feature = "diagnostics")]
    copy_stats_frames: u64,
    #[cfg(feature = "diagnostics")]
    worked_at_log: u64,
    drawn: u64,
    logged: std::time::Instant,
    /// The caption the window had, once read.
    caption: Option<Vec<u16>>,
}

impl Meter {
    fn new() -> Self {
        let now = std::time::Instant::now();
        Meter {
            since: now,
            frames: 0,
            #[cfg(feature = "diagnostics")]
            copy_stats_frames: 0,
            #[cfg(feature = "diagnostics")]
            worked_at_log: worked(),
            drawn: crate::draw::drawn(),
            logged: now,
            caption: None,
        }
    }

    /// Counts a presented frame.
    fn frame(&mut self, hwnd: HWND) {
        #[cfg(feature = "diagnostics")]
        tracing::debug!(target: "victory_gpu::frame", token = crate::frame::current(), "present");
        self.frames += 1;
        #[cfg(feature = "diagnostics")]
        crate::live::poll();
        crate::memory::log_frame();
        crate::watch::on_frame_present();
        #[cfg(feature = "diagnostics")]
        crate::watch::frame_done();
        #[cfg(feature = "diagnostics")]
        {
            self.copy_stats_frames += 1;
        }
        let elapsed = self.since.elapsed();
        if elapsed < std::time::Duration::from_secs(1) {
            return;
        }
        let drawn = crate::draw::drawn();
        let frames = f64::from(self.frames);
        let fps = frames / elapsed.as_secs_f64();
        let ms = elapsed.as_secs_f64() * 1000.0 / frames;
        let draws = (drawn - self.drawn) as f64 / frames;
        (self.since, self.frames, self.drawn) = (std::time::Instant::now(), 0, drawn);
        // Of a frame, ms preparing submissions and ms waiting for the GPU.
        let [cpu, gpu] = [0, 1].map(|i| {
            SUBMISSION_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames
        });
        let [copy_ms, copy_mb, texture_ms, texture_mb] = [0, 1, 2, 3].map(|i| {
            let scale = if i % 2 == 0 { 1e3 } else { 1e6 };
            PREPARING[i].swap(0, Ordering::Relaxed) as f64 / scale / frames
        });
        let [back_ms, back_mb] = [0, 1].map(|i| {
            COPY_BACK[i].swap(0, Ordering::Relaxed) as f64 / [1e3, 1e6][i] / frames
        });
        let dropped = crate::draw::take_dropped() as f64 / frames;
        let indirect = crate::list::take_indirect() as f64 / frames;
        let root_views = crate::draw::take_root_view_slots() as f64 / frames;
        let ind_refused = INDIRECT_BUDGET_REFUSED.swap(0, Ordering::Relaxed) as f64 / frames;
        let ind_mesh_cap = INDIRECT_MESH_CAP_REFUSED.swap(0, Ordering::Relaxed) as f64 / frames;
        let ind_lists_over = INDIRECT_LISTS_OVER_BUDGET.swap(0, Ordering::Relaxed);
        let ind_biggest = INDIRECT_BUDGET_BIGGEST.swap(0, Ordering::Relaxed);
        // Over the same frames as the counts above.
        #[cfg(feature = "diagnostics")]
        let drops = crate::pipeline::take_drops();
        #[cfg(feature = "diagnostics")]
        let live_skipped = crate::live::take_skipped_commands() as f64 / frames;
        let (mb_items, mb_flushes) = crate::draw::take_mesh_batch_stats();
        if self.logged.elapsed() >= std::time::Duration::from_secs(5) {
            self.logged = std::time::Instant::now();
            tracing::info!(
                "{fps:.1} fps, {ms:.1} ms/frame ({cpu:.1} preparing: copies {copy_ms:.1} ms \
                 {copy_mb:.1} MB, textures {texture_ms:.1} ms {texture_mb:.1} MB; {gpu:.1} on the \
                 GPU; {back_ms:.1} copying back {back_mb:.1} MB), {draws:.0} draws/frame, \
                 dropped {dropped:.0} without a host pipeline ({making} being made) and \
                 {indirect:.0} indirect; {root_views:.0} root-view slots/frame; \
                 indirect clamped: budget_refused {ind_refused:.1}/frame (lists_over {ind_lists_over}, max_cost {ind_biggest}), \
                 mesh_cap_refused {ind_mesh_cap:.1}/frame",
                making = crate::pipeline::making()
            );
            {
                let groups = MESH_GROUPS.swap(0, Ordering::Relaxed);
                let records = MESH_RECORDS.swap(0, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                let g1 = crate::live::mesh_g1();
                #[cfg(not(feature = "diagnostics"))]
                let g1 = false;
                tracing::info!(
                    "mesh_groups (5 s): {groups} groups in {records} records, {:.1} groups/record, mesh_g1={g1}",
                    if records > 0 { groups as f64 / records as f64 } else { 0.0 },
                );
            }
            let (textures, bytes, used, shared, saved, replaced) = crate::resource::texture_counts();
            let (heaps, heap_used, heap_free) = crate::placement::stats();
            let (rebound, sa_held, sa_shown, rebind_stamped) =
                crate::descriptor::host::take_show_stats();
            tracing::info!(
                "host textures: {textures} ({:.0} MB, {:.0} MB of them used by lists), title textures sharing one {shared} (saving {:.0} MB), replacing one {replaced}; \
                 heaps of textures {heaps} ({:.0} MB used, {:.0} MB free); \
                 copies between textures of one memory {:.1}/frame, depth twin copies {:.1}/frame; \
                 placed rebound {:.1}/frame (stamped {:.1}/frame), show_after held/shown {sa_held}/{sa_shown}",
                bytes as f64 / 1e6,
                used as f64 / 1e6,
                saved as f64 / 1e6,
                heap_used as f64 / 1e6,
                heap_free as f64 / 1e6,
                crate::texture::ALIAS_COPIES.swap(0, Ordering::Relaxed) as f64 / frames,
                crate::twin::COPIES.swap(0, Ordering::Relaxed) as f64 / frames,
                rebound as f64 / frames,
                rebind_stamped as f64 / frames,
            );
            {
                let [ev_n, ev_b, ev_rem, ev_soon, sp_n, sp_b] = crate::resource::take_eviction_log();
                let floor = crate::resource::evict_floor_frames();
                if ev_n > 0 || ev_rem > 0 || sp_n > 0 || texture_mb > 0.1 {
                    tracing::info!(
                        "evictions (5 s, floor={floor}): evicted {ev_n} ({:.0} MB), remade {ev_rem} (soon {ev_soon}), \
                         tex_uploaded {:.0} MB ({texture_mb:.1} MB/f), floor_spared {sp_n} ({:.0} MB)",
                        ev_b as f64 / 1e6,
                        texture_mb * frames,
                        sp_b as f64 / 1e6,
                    );
                }
            }
            #[cfg(feature = "diagnostics")]
            {
                let cap = crate::live::tex_cap();
                let aux = crate::live::effective_tex_cap_aux();
                let press = crate::live::tex_cap_pressure();
                let (n_capped, saved_bytes) = crate::resource::tex_cap_stats();
                if cap > 0 || n_capped > 0 {
                    let vram = crate::resource::cached_vram_mb().map_or_else(
                        || "-/-".to_string(),
                        |(used, budget)| format!("{:.1}/{:.1}G", used / 1e3, budget / 1e3),
                    );
                    tracing::info!(
                        "tex_cap({cap}/{aux}, pressure={}): {n_capped} capped, saved {:.0} MB, VRAM {vram}",
                        u8::from(press),
                        saved_bytes as f64 / (1024.0 * 1024.0),
                    );
                }
            }
            #[cfg(feature = "diagnostics")]
            {
                if crate::live::skip_shaders_active() || live_skipped > 0.0 {
                    tracing::info!(
                        "live skip_shaders: {live_skipped:.1} commands/frame ({})",
                        crate::live::skip_shaders_summary()
                    );
                }
                if crate::live::mesh_batch() > 0 || mb_items > 0 {
                    let avg = if mb_flushes > 0 {
                        mb_items as f64 / mb_flushes as f64
                    } else {
                        0.0
                    };
                    tracing::info!(
                        "mesh_batch (max={}): {:.0} calls/frame in {:.0} batches/frame (avg {:.1}/batch)",
                        crate::live::mesh_batch(),
                        mb_items as f64 / frames,
                        mb_flushes as f64 / frames,
                        avg
                    );
                }
                let [em_calls, em_eis, em_pipe, em_direct] = crate::draw::take_ei_merge_log();
                if crate::live::ei_merge() > 0 || em_calls > 0 {
                    tracing::info!(
                        "ei_merge (mode={}): {:.0} calls/frame -> {:.0} EIs/frame (pipe_runs {:.0}/frame, direct {:.0}/frame)",
                        crate::live::ei_merge(),
                        em_calls as f64 / frames,
                        em_eis as f64 / frames,
                        em_pipe as f64 / frames,
                        em_direct as f64 / frames,
                    );
                }
                let [am_batches, am_overlapped, am_sync_fb] = crate::draw::take_async_mesh_log();
                if crate::live::async_mesh() || am_batches > 0 || am_sync_fb > 0 {
                    tracing::info!(
                        "async_mesh: {:.1} batches/frame ({:.1} overlapped/frame, {:.1} sync_fallback/frame)",
                        am_batches as f64 / frames,
                        am_overlapped as f64 / frames,
                        am_sync_fb as f64 / frames,
                    );
                }
                let [mv_vs, mv_fb] = crate::draw::take_ms_vs_log();
                let mv_making = crate::pipeline::host::ms_vs_making();
                if crate::live::ms_vs() || mv_vs + mv_fb > 0 || mv_making > 0 {
                    tracing::info!(
                        "ms_vs: {:.0} direct_vs/frame, {:.0} fallback/frame ({mv_making} making)",
                        mv_vs as f64 / frames,
                        mv_fb as f64 / frames,
                    );
                }
                let (jb_in, jb_out) = rec::take_stats();
                let (sip_changed, sip_scanned) = crate::descriptor::host::take_sync_in_place_stats();
                let skip_tabled = crate::descriptor::host::take_skip_tabled();
                let [of_sent, of_done, of_prewarms, of_prewarm_us] =
                    [0, 1, 2, 3].map(|i| ONE_FLIGHT_STATS[i].swap(0, Ordering::Relaxed));
                let copy_frames = std::mem::take(&mut self.copy_stats_frames).max(1) as f64;
                let [fl_runs, fl_recs, fl_fb] = crate::draw::take_ei_flat_run_log();
                let fl_making = crate::pipeline::host::flat_making();
                if crate::live::ei_flat() > 0 || fl_runs > 0 || fl_making > 0 {
                    tracing::info!(
                        "ei_flat (mode={}): {:.0} recs/f -> {:.0} flat EIs/f ({:.2} recs/EI), {:.0} fallback recs/f ({fl_making} making)",
                        crate::live::ei_flat(),
                        fl_recs as f64 / copy_frames,
                        fl_runs as f64 / copy_frames,
                        if fl_runs > 0 { fl_recs as f64 / fl_runs as f64 } else { 0.0 },
                        fl_fb as f64 / copy_frames,
                    );
                }
                let fs = crate::draw::take_ei_flat_sort_log();
                if crate::live::ei_flat_sort() > 0 || fs.runs_before > 0 {
                    tracing::info!(
                        "ei_flat_sort (mode={}): runs {:.0} -> {:.0}/f ({:.2} recs/flat_EI), recs64 {:.0}/f | \
                         kept: blend {:.0}, depth {:.0} (le {:.0}, ro_eq {:.0}), stencil {:.0}, \
                         uav {:.0} (root {:.0}, heap {:.0}, mem {:.0}, used {:.0}, rov {:.0}), vm_ok {:.0}, \
                         query {:.0}, rt {:.0}, notflat {:.0}",
                        crate::live::ei_flat_sort(),
                        fs.runs_before as f64 / copy_frames,
                        fs.runs_after as f64 / copy_frames,
                        if fs.flat_runs > 0 { fs.flat_recs as f64 / fs.flat_runs as f64 } else { 0.0 },
                        fs.recs64_breaks as f64 / copy_frames,
                        fs.kept_blend as f64 / copy_frames,
                        fs.kept_depth as f64 / copy_frames,
                        fs.kept_depth_le as f64 / copy_frames,
                        fs.kept_depth_ro_eq as f64 / copy_frames,
                        fs.kept_stencil as f64 / copy_frames,
                        fs.kept_uav as f64 / copy_frames,
                        fs.kept_uav_root as f64 / copy_frames,
                        fs.kept_uav_heap as f64 / copy_frames,
                        fs.kept_uav_mem as f64 / copy_frames,
                        fs.kept_uav_used as f64 / copy_frames,
                        fs.kept_uav_rov as f64 / copy_frames,
                        fs.allowed_view_marks as f64 / copy_frames,
                        fs.kept_query as f64 / copy_frames,
                        fs.kept_rt as f64 / copy_frames,
                        fs.kept_notflat as f64 / copy_frames,
                    );
                }
                let ef = crate::draw::take_ei_flat_log();
                if ef.runs > 0 {
                    let rf = ef.runs as f64;
                    let recf = ef.records as f64;
                    let pct = |n: u64| if ef.records > 0 { 100.0 * n as f64 / recf } else { 0.0 };
                    tracing::info!(
                        "ei_flat census (mode={}, ei_merge={}): {:.0} runs/f, {:.0} recs/f ({:.2} recs/run, {:.0} calls/f, direct {:.0}, multi_rec {:.0}, exp {:.0}) | \
                         distinct/run: cs_ud {:.2}, gfx_ud {:.2}, state {:.2} | \
                         subruns/f: cs {:.0}, gfx+st {:.0} ({:.2} recs/gfx_sub)",
                        crate::live::ei_flat(),
                        crate::live::ei_merge(),
                        rf / copy_frames,
                        recf / copy_frames,
                        recf / rf,
                        ef.calls as f64 / copy_frames,
                        ef.direct_recs as f64 / copy_frames,
                        ef.multi_rec_calls as f64 / copy_frames,
                        ef.expanded_recs as f64 / copy_frames,
                        ef.distinct_cs_ud as f64 / rf,
                        ef.distinct_gfx_ud as f64 / rf,
                        ef.distinct_state as f64 / rf,
                        ef.cs_subruns as f64 / copy_frames,
                        ef.gfx_subruns as f64 / copy_frames,
                        if ef.gfx_subruns > 0 { recf / ef.gfx_subruns as f64 } else { 0.0 },
                    );
                    tracing::info!(
                        "ei_flat census detail: const_cs {:.0} runs/f ({:.1}% recs), const_gfx {:.0} runs/f ({:.1}% recs), gfx_ud=0 {:.1}% recs | \
                         breaks/f: non_ud_cs {:.0}, non_ud_gfx {:.0}, bufs {:.0}, recs64 {:.0} | \
                         pipe_runs {:.0} vs unique_pipes {:.0} | \
                         ud_diff(C/T/D)/f: cs {:.0}/{:.0}/{:.0}, gfx {:.0}/{:.0}/{:.0} | \
                         max_dw: cs {}, gfx {}",
                        ef.const_cs_runs as f64 / copy_frames,
                        pct(ef.const_cs_recs),
                        ef.const_gfx_runs as f64 / copy_frames,
                        pct(ef.const_gfx_recs),
                        pct(ef.gfx_ud_zero_recs),
                        ef.non_ud_breaks_cs as f64 / copy_frames,
                        ef.non_ud_breaks_gfx as f64 / copy_frames,
                        ef.buf_cap_breaks as f64 / copy_frames,
                        ef.rec_cap_breaks as f64 / copy_frames,
                        ef.batch_pipe_runs as f64 / copy_frames,
                        ef.batch_unique_pipes as f64 / copy_frames,
                        ef.cs_diff_const as f64 / copy_frames,
                        ef.cs_diff_table as f64 / copy_frames,
                        ef.cs_diff_desc as f64 / copy_frames,
                        ef.gfx_diff_const as f64 / copy_frames,
                        ef.gfx_diff_table as f64 / copy_frames,
                        ef.gfx_diff_desc as f64 / copy_frames,
                        ef.cs_ud_max_dw,
                        ef.gfx_ud_max_dw,
                    );
                }
                let now_worked = worked();
                let submit_busy_ms =
                    now_worked.saturating_sub(self.worked_at_log) as f64 / 1000.0 / copy_frames;
                self.worked_at_log = now_worked;
                let [idle_ms, behind_ms, wait_gpu_ms] = [0, 1, 2]
                    .map(|i| CARD_CLOCK_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / copy_frames);
                let (rec_calls, rec_ns) = crate::copystat::take_recording();
                let gpu_busy_ms = (ms - idle_ms.min(ms)).max(0.0);
                let gpu_pct = if ms > 0.0 {
                    (100.0 * gpu_busy_ms / ms).clamp(0.0, 100.0)
                } else {
                    0.0
                };
                tracing::info!(
                    "panel: frame {ms:.1} ms | submit_busy {submit_busy_ms:.1} ms | waits_for_gpu {wait_gpu_ms:.1} ms | \
                     gpu_busy {gpu_busy_ms:.1} ms ({gpu_pct:.0}%) | idle_behind_us {behind_ms:.1} ms | \
                     recording {:.1} ms ({:.0} calls) | copy_back {back_ms:.1} ms",
                    rec_ns as f64 / 1e6 / copy_frames,
                    rec_calls as f64 / copy_frames,
                );
                let sub_steps = crate::copystat::take_submit_steps();
                {
                    let mut sorted: Vec<(&'static str, u64, u64)> = sub_steps
                        .iter()
                        .copied()
                        .filter(|&(_, c, us)| c > 0 || us > 0)
                        .collect();
                    sorted.sort_by(|a, b| b.2.cmp(&a.2));
                    if !sorted.is_empty() {
                        let accounted_ms: f64 =
                            sorted.iter().map(|&(_, _, us)| us as f64 / 1000.0 / copy_frames).sum();
                        let parts: Vec<String> = sorted
                            .iter()
                            .map(|&(name, calls, us)| {
                                format!(
                                    "{name} {:.1}ms ({:.0}x)",
                                    us as f64 / 1000.0 / copy_frames,
                                    calls as f64 / copy_frames,
                                )
                            })
                            .collect();
                        tracing::info!(
                            "submit_ops (busy {submit_busy_ms:.1}ms, steps {accounted_ms:.1}ms): {}",
                            parts.join(" | ")
                        );
                    }
                    let (idle_us, idle_calls, wakes) = crate::copystat::take_async_idle();
                    if idle_calls > 0 {
                        tracing::info!(
                            "async_idle: {:.1}ms/f ({:.0}x, wakes sub={:.0} sig={:.0} wait={:.0} fence={:.0} pres={:.0} tmr={:.0})",
                            idle_us as f64 / 1000.0 / copy_frames,
                            idle_calls as f64 / copy_frames,
                            wakes[0] as f64 / copy_frames,
                            wakes[1] as f64 / copy_frames,
                            wakes[2] as f64 / copy_frames,
                            wakes[3] as f64 / copy_frames,
                            wakes[4] as f64 / copy_frames,
                            wakes[5] as f64 / copy_frames,
                        );
                    }
                }
                let rec_ops = crate::copystat::take_recording_ops();
                if !rec_ops.is_empty() {
                    let top: Vec<String> = rec_ops
                        .iter()
                        .take(10)
                        .map(|op| {
                            let avg_us = if op.calls > 0 {
                                op.ns as f64 / 1e3 / op.calls as f64
                            } else {
                                0.0
                            };
                            let max_us = op.max_ns as f64 / 1e3;
                            format!(
                                "{} {:.0}x {:.1}ms (avg {avg_us:.1}us max {max_us:.0}us)",
                                op.name,
                                op.calls as f64 / copy_frames,
                                op.ns as f64 / 1e6 / copy_frames,
                            )
                        })
                        .collect();
                    tracing::info!("recording_ops (top 10): {}", top.join(" | "));
                    let hist: Vec<String> = rec_ops
                        .iter()
                        .take(5)
                        .map(|op| {
                            let h = op.hist.map(|n| n as f64 / copy_frames);
                            format!(
                                "{}[{:.0}/{:.0}/{:.0}/{:.0}/{:.0}]",
                                op.name, h[0], h[1], h[2], h[3], h[4]
                            )
                        })
                        .collect();
                    tracing::info!(
                        "recording_hist (<1/1-10/10-50/50-200/>200us, /f): {}",
                        hist.join(" | ")
                    );
                }
                let state_subs = crate::copystat::take_state_subs();
                if !state_subs.is_empty() {
                    let parts: Vec<String> = state_subs
                        .iter()
                        .map(|&(name, calls, ns, max_ns)| {
                            let avg_us = if calls > 0 { ns as f64 / 1e3 / calls as f64 } else { 0.0 };
                            format!(
                                "{name} {:.0}x {:.1}ms (avg {avg_us:.1}us max {:.0}us)",
                                calls as f64 / copy_frames,
                                ns as f64 / 1e6 / copy_frames,
                                max_ns as f64 / 1e3,
                            )
                        })
                        .collect();
                    tracing::info!("state_ops: {}", parts.join(" | "));
                }
                let di_subs = crate::copystat::take_di_subs();
                if di_subs.iter().any(|&(_, c, _, _)| c > 0) {
                    let parts: Vec<String> = di_subs
                        .iter()
                        .filter(|&&(_, c, _, _)| c > 0)
                        .map(|&(name, calls, ns, max_ns)| {
                            let avg_us = if calls > 0 { ns as f64 / 1e3 / calls as f64 } else { 0.0 };
                            format!(
                                "{name} {:.0}x {:.1}ms (avg {avg_us:.1}us max {:.0}us)",
                                calls as f64 / copy_frames,
                                ns as f64 / 1e6 / copy_frames,
                                max_ns as f64 / 1e3,
                            )
                        })
                        .collect();
                    tracing::info!("di_ops: {}", parts.join(" | "));
                }
                let spikes = crate::copystat::take_rec_spikes();
                if !spikes.is_empty() {
                    let parts: Vec<String> = spikes
                        .iter()
                        .take(5)
                        .map(|s| {
                            format!(
                                "{} {:.1}ms (flush={:.1}ms batch={})",
                                s.label,
                                s.total_us as f64 / 1000.0,
                                s.flush_us as f64 / 1000.0,
                                s.batch_len,
                            )
                        })
                        .collect();
                    tracing::info!("rec_spikes (>2ms, top 5): {}", parts.join(" | "));
                }
                let (sync_subs, sync_aux) = crate::copystat::take_sync_subs();
                if sync_subs.iter().any(|&(_, us)| us > 0) || sync_aux[0] > 0 {
                    tracing::info!(
                        "sync_ops: take_pages {:.1}ms | avx2_scan {:.1}ms | mirror_stale {:.1}ms | \
                         empty_rounds {:.1}/f | dirty_pages {:.0}/f | stale_slots {:.0}/f",
                        sync_subs[0].1 as f64 / 1000.0 / copy_frames,
                        sync_subs[1].1 as f64 / 1000.0 / copy_frames,
                        sync_subs[2].1 as f64 / 1000.0 / copy_frames,
                        sync_aux[0] as f64 / copy_frames,
                        sync_aux[1] as f64 / copy_frames,
                        sync_aux[2] as f64 / copy_frames,
                    );
                }
                let (fm_ops, fm_aux) = crate::copystat::take_flush_mesh_ops();
                if !fm_ops.is_empty() {
                    let parts: Vec<String> = fm_ops
                        .iter()
                        .map(|&(name, calls, ns)| {
                            format!(
                                "{name} {:.1}ms ({:.0}x)",
                                ns as f64 / 1e6 / copy_frames,
                                calls as f64 / copy_frames,
                            )
                        })
                        .collect();
                    tracing::info!(
                        "flush_mesh_ops (fl={:.0}/f it={:.0}/f runs={:.0}/f ud={:.0}/f reuse={:.0}/f): {}",
                        fm_aux[0] as f64 / copy_frames,
                        fm_aux[1] as f64 / copy_frames,
                        fm_aux[2] as f64 / copy_frames,
                        fm_aux[3] as f64 / copy_frames,
                        fm_aux[4] as f64 / copy_frames,
                        parts.join(" | "),
                    );
                }
                let (st_k, st_ns) = crate::copystat::take_stale_diag();
                if st_k.iter().any(|&v| v > 0) || st_ns.iter().any(|&v| v > 0) {
                    tracing::info!(
                        "mirror_stale_diag: kinds[non_tag={:.0} dead={:.0} pl_later={:.0} pl_made={:.0} tex={:.0} cbv={:.0} buf={:.0} dup_key={:.0}] \
                         sub_ms[view_at={:.1} has_pl={:.1} prep={:.1} make={:.1} viewed={:.1} keep={:.1}]",
                        st_k[0] as f64 / copy_frames,
                        st_k[1] as f64 / copy_frames,
                        st_k[2] as f64 / copy_frames,
                        st_k[3] as f64 / copy_frames,
                        st_k[4] as f64 / copy_frames,
                        st_k[5] as f64 / copy_frames,
                        st_k[6] as f64 / copy_frames,
                        st_k[7] as f64 / copy_frames,
                        st_ns[0] as f64 / 1e6 / copy_frames,
                        st_ns[1] as f64 / 1e6 / copy_frames,
                        st_ns[2] as f64 / 1e6 / copy_frames,
                        st_ns[3] as f64 / 1e6 / copy_frames,
                        st_ns[4] as f64 / 1e6 / copy_frames,
                        st_ns[5] as f64 / 1e6 / copy_frames,
                    );
                }
                // Feed concise CPU prep & recording breakdown rows to the in-game overlay.
                {
                    let ms_of = |idx: usize| sub_steps[idx].2 as f64 / 1000.0 / copy_frames;
                    let prep_row = format!(
                        "{submit_busy_ms:.0}ms (syn{:.0} fl{:.0} df{:.0} up{:.0} cb{:.0} ck{:.0})",
                        ms_of(0),
                        ms_of(6),
                        ms_of(5),
                        ms_of(4),
                        ms_of(2),
                        ms_of(1),
                    );
                    let mut top_rec = String::new();
                    for op in rec_ops.iter().take(3) {
                        if !top_rec.is_empty() {
                            top_rec.push(' ');
                        }
                        let short: String = op.name.chars().take(4).collect();
                        top_rec.push_str(&format!(
                            "{short}:{:.0}",
                            op.ns as f64 / 1e6 / copy_frames
                        ));
                    }
                    let rec_row = format!(
                        "{:.0}ms ({top_rec}) [tr{} lf{} lv{}]",
                        rec_ns as f64 / 1e6 / copy_frames,
                        u8::from(crate::live::table_ring()),
                        u8::from(crate::live::late_fast()),
                        u8::from(crate::live::list_views()),
                    );
                    crate::overlay::set_cpu_panel(prep_row, rec_row);
                }
                let ind_steps = crate::copystat::take_indirect_steps();
                if !ind_steps.is_empty() {
                    let parts: Vec<String> = ind_steps
                        .iter()
                        .map(|&(name, calls, ns)| {
                            let us = if calls > 0 { ns as f64 / 1e3 / calls as f64 } else { 0.0 };
                            format!(
                                "{name} {:.0}x {:.1}ms ({us:.1}us)",
                                calls as f64 / copy_frames,
                                ns as f64 / 1e6 / copy_frames
                            )
                        })
                        .collect();
                    tracing::info!("indirect_ops: {}", parts.join(" | "));
                }
                let (m_miss, m_ns) = crate::descriptor::host::take_mirror_diag();
                if m_miss.iter().any(|&c| c > 0) || m_ns.iter().any(|&t| t > 0) {
                    tracing::info!(
                        "mirror_diag: miss[no_tag={:.0} key_chg={:.0} lazy_tex={:.0} neutral={:.0} failed={:.0} up_to_date={:.0}] \
                         sub_ms[view_at={:.1} prepare={:.1} make={:.1} viewed={:.1} keep={:.1} readable={:.1}]",
                        m_miss[0] as f64 / copy_frames,
                        m_miss[1] as f64 / copy_frames,
                        m_miss[2] as f64 / copy_frames,
                        m_miss[3] as f64 / copy_frames,
                        m_miss[4] as f64 / copy_frames,
                        m_miss[5] as f64 / copy_frames,
                        m_ns[0] as f64 / 1e6 / copy_frames,
                        m_ns[1] as f64 / 1e6 / copy_frames,
                        m_ns[2] as f64 / 1e6 / copy_frames,
                        m_ns[3] as f64 / 1e6 / copy_frames,
                        m_ns[4] as f64 / 1e6 / copy_frames,
                        m_ns[5] as f64 / 1e6 / copy_frames,
                    );
                }
                let (p_cnt, p_ns) = crate::descriptor::host::take_prepare_diag();
                let pc_st = crate::descriptor::host::take_prep_cache_stats();
                let f_st = crate::shadow::take_find_stats();
                let ff_st = crate::shadow::take_find_fix_stats();
                let e_st = crate::shadow::take_exact_stats();
                let pc_keep = u8::from(crate::live::prep_cache_keep());
                let ff_on = u8::from(crate::live::find_fix());
                if p_cnt.iter().any(|&c| c > 0) || f_st.iter().any(|&c| c > 0) {
                    tracing::info!(
                        "prepare_diag: const={:.0}({:.1}ms) placed={:.0}({:.1}ms) tex={:.0}({:.1}ms) buf={:.0}({:.1}ms) \
                         own={:.0} buf_cache[hit={:.0} miss={:.0}] prep_cache[keep={} gen_clr={:.1} full_clr={:.1} evict={:.0} all_hit={:.0} all_miss={:.0}] \
                         find[tls={:.0} map={:.0} loose={:.0} fix={} cap64_miss={:.0} cap64_saved={:.0} fc_clr={:.1}] exact[hit={:.0} alloc={:.0}]",
                        p_cnt[0] as f64 / copy_frames,
                        p_ns[0] as f64 / 1e6 / copy_frames,
                        p_cnt[1] as f64 / copy_frames,
                        p_ns[1] as f64 / 1e6 / copy_frames,
                        p_cnt[2] as f64 / copy_frames,
                        p_ns[2] as f64 / 1e6 / copy_frames,
                        p_cnt[3] as f64 / copy_frames,
                        p_ns[3] as f64 / 1e6 / copy_frames,
                        p_cnt[4] as f64 / copy_frames,
                        p_cnt[5] as f64 / copy_frames,
                        p_cnt[6] as f64 / copy_frames,
                        pc_keep,
                        pc_st[0] as f64 / copy_frames,
                        pc_st[1] as f64 / copy_frames,
                        pc_st[2] as f64 / copy_frames,
                        pc_st[3] as f64 / copy_frames,
                        pc_st[4] as f64 / copy_frames,
                        f_st[0] as f64 / copy_frames,
                        f_st[1] as f64 / copy_frames,
                        f_st[2] as f64 / copy_frames,
                        ff_on,
                        ff_st[0] as f64 / copy_frames,
                        ff_st[1] as f64 / copy_frames,
                        ff_st[2] as f64 / copy_frames,
                        e_st[0] as f64 / copy_frames,
                        e_st[1] as f64 / copy_frames,
                    );
                } else if pc_keep != 0
                    || pc_st[0] > 0
                    || pc_st[1] > 0
                    || pc_st[2] > 0
                    || ff_on != 0
                    || ff_st.iter().any(|&c| c > 0)
                {
                    tracing::info!(
                        "prep_cache: keep={} gen_clr={:.1}/f full_clr={:.1}/f evict={:.0}/f | \
                         find_fix: on={} cap64_miss={:.0}/f cap64_saved={:.0}/f fc_clr={:.1}/f",
                        pc_keep,
                        pc_st[0] as f64 / copy_frames,
                        pc_st[1] as f64 / copy_frames,
                        pc_st[2] as f64 / copy_frames,
                        ff_on,
                        ff_st[0] as f64 / copy_frames,
                        ff_st[1] as f64 / copy_frames,
                        ff_st[2] as f64 / copy_frames,
                    );
                }
                let mirror_fast = crate::descriptor::host::take_mirror_fast();
                let (readable_fast, window_hits, window_fills) = crate::draw::take_fast_stats();
                crate::list::thin::line(copy_frames);
                // main33 per-group telemetry lines (Group 1 guard, Group 2 submit/prepare, Group 3 RAM/VRAM).
                crate::watch::log_guard_line(copy_frames);
                {
                    let f = copy_frames.max(1.0);
                    let wf_on = crate::live::watch_fast();
                    let hr_ms = crate::live::hot_rest_ms();
                    let cd_on = crate::live::copy_diff();
                    let lf_on = crate::live::land_fast();
                    let tf_w = crate::watch::take_taskf_watch_stats();
                    let tf_cd = crate::shadow::take_copy_diff_stats();
                    let tf_lf = crate::shadow::take_land_fast_stats();
                    if wf_on
                        || hr_ms > 0
                        || cd_on
                        || lf_on
                        || tf_w.iter().any(|&v| v > 0)
                        || tf_cd[2] > 0
                        || tf_lf[2] > 0
                    {
                        let saved_pct = if tf_cd[0] > 0 {
                            100.0 * (tf_cd[0].saturating_sub(tf_cd[1])) as f64 / tf_cd[0] as f64
                        } else {
                            0.0
                        };
                        tracing::info!(
                            "taskf_cpu: watch_fast={} (already_guarded={:.0}/f rest_skip={:.0}/f alias_skip={:.0}/f save_pool={:.0}/f) \
                             hot_rest={}ms (kept={:.0}/f) \
                             copy_diff={} (chk={:.1}MB/f wr={:.1}MB/f saved={:.1}% {:.2}ms) \
                             land_fast={} (cmp={:.0}/f wr={:.0}/f batches={:.1}/f {:.2}ms)",
                            u8::from(wf_on),
                            tf_w[0] as f64 / f,
                            tf_w[1] as f64 / f,
                            tf_w[2] as f64 / f,
                            tf_w[3] as f64 / f,
                            hr_ms,
                            tf_w[4] as f64 / f,
                            u8::from(cd_on),
                            tf_cd[0] as f64 / 1e6 / f,
                            tf_cd[1] as f64 / 1e6 / f,
                            saved_pct,
                            tf_cd[3] as f64 / 1e3 / f,
                            u8::from(lf_on),
                            tf_lf[0] as f64 / f,
                            tf_lf[1] as f64 / f,
                            tf_lf[2] as f64 / f,
                            tf_lf[3] as f64 / 1e3 / f,
                        );
                    }
                    let sn_on = crate::live::sync_needed();
                    let gr_on = crate::live::gpu_root_cbv();
                    let gb_on = crate::live::gpu_buf_copy();
                    let et_on = crate::live::evict_throttle();
                    let sn_s = [
                        SYNC_NEEDED_STATS[0].swap(0, Ordering::Relaxed),
                        SYNC_NEEDED_STATS[1].swap(0, Ordering::Relaxed),
                    ];
                    let gr_s = [
                        GPU_ROOT_CBV_STATS[0].swap(0, Ordering::Relaxed),
                        GPU_ROOT_CBV_STATS[1].swap(0, Ordering::Relaxed),
                    ];
                    let gb_s = [
                        GPU_BUF_COPY_STATS[0].swap(0, Ordering::Relaxed),
                        GPU_BUF_COPY_STATS[1].swap(0, Ordering::Relaxed),
                    ];
                    let et_s = crate::resource::take_evict_throttle_stats();
                    if sn_on || gr_on || gb_on || et_on || sn_s[0] > 0 || gr_s[0] > 0 || gb_s[0] > 0 || et_s[0] > 0 {
                        tracing::info!(
                            "taskh_cpu: sync_needed={} (skip={:.1}/f ran={:.1}/f) \
                             gpu_root_cbv={} (cp={:.0}/f {:.1}KB/f) \
                             gpu_buf_copy={} (cp={:.0}/f {:.1}KB/f) \
                             evict_throttle={} (skip={:.1}/f ran={:.1}/f)",
                            u8::from(sn_on),
                            sn_s[0] as f64 / f,
                            sn_s[1] as f64 / f,
                            u8::from(gr_on),
                            gr_s[0] as f64 / f,
                            gr_s[1] as f64 / 1e3 / f,
                            u8::from(gb_on),
                            gb_s[0] as f64 / f,
                            gb_s[1] as f64 / 1e3 / f,
                            u8::from(et_on),
                            et_s[0] as f64 / f,
                            et_s[1] as f64 / f,
                        );
                    }
                    let lw_on = crate::live::late_wait();
                    let tr_on = crate::live::table_ring();
                    let lfast_on = crate::live::late_fast();
                    let lv_on = crate::live::list_views();
                    let tr_s = crate::memory::take_table_ring_stats();
                    let lfast_s: [u64; 3] =
                        std::array::from_fn(|i| LATE_FAST_STATS[i].swap(0, Ordering::Relaxed));
                    let lv_s = crate::descriptor::host::take_list_views_stats();
                    if tr_on
                        || lfast_on
                        || lv_on
                        || tr_s.iter().any(|&v| v > 0)
                        || lfast_s.iter().any(|&v| v > 0)
                        || lv_s.iter().any(|&v| v > 0)
                    {
                        tracing::info!(
                            "taskg_cpu: table_ring={} (avoided={:.1}/f ring_cp={:.1}/f full={:.1}/f freed={:.1}/f) \
                             late_fast={} (skipped={:.1}/f stale={:.1}/f clean={:.1}/f) \
                             list_views={} (draw_hit={:.0}/f miss={:.0}/f sync_hit={:.0}/f miss={:.0}/f rd_skip={:.0}/f)",
                            u8::from(tr_on),
                            tr_s[0] as f64 / f,
                            tr_s[1] as f64 / f,
                            tr_s[2] as f64 / f,
                            tr_s[3] as f64 / f,
                            u8::from(lfast_on),
                            lfast_s[0] as f64 / f,
                            lfast_s[1] as f64 / f,
                            lfast_s[2] as f64 / f,
                            u8::from(lv_on),
                            lv_s[0] as f64 / f,
                            lv_s[1] as f64 / f,
                            lv_s[2] as f64 / f,
                            lv_s[3] as f64 / f,
                            lv_s[4] as f64 / f,
                        );
                    }
                    let lw_s: [u64; 5] =
                        std::array::from_fn(|i| LATE_STATS[i].swap(0, Ordering::Relaxed));
                    let lw_c: [u64; LATE_WHY_N] =
                        std::array::from_fn(|i| LATE_WHY_COUNT[i].swap(0, Ordering::Relaxed));
                    let lw_u: [u64; LATE_WHY_N] =
                        std::array::from_fn(|i| LATE_WHY_US[i].swap(0, Ordering::Relaxed));
                    let blockers = LATE_BLOCKERS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take()
                        .unwrap_or_default();
                    if lw_on || lw_s[0] > 0 || lw_s[1] > 0 {
                        let total_wait_ms: f64 = lw_u.iter().sum::<u64>() as f64 / 1e3 / f;
                        let avg_fl = if lw_s[1] > 0 {
                            lw_s[2] as f64 / lw_s[1] as f64
                        } else {
                            0.0
                        };
                        let reasons: Vec<String> = (0..LATE_WHY_N)
                            .filter(|&i| lw_c[i] > 0 || lw_u[i] > 0)
                            .map(|i| {
                                format!(
                                    "{} {:.1}ms/{:.1}x",
                                    LATE_WHY_NAMES[i],
                                    lw_u[i] as f64 / 1e3 / f,
                                    lw_c[i] as f64 / f
                                )
                            })
                            .collect();
                        let mut top: Vec<((usize, usize, usize), (u64, u64))> =
                            blockers.into_iter().collect();
                        top.sort_unstable_by_key(|&(_, (_, us))| std::cmp::Reverse(us));
                        let top_str: Vec<String> = top
                            .into_iter()
                            .take(3)
                            .map(|((why, addr, len), (n, us))| {
                                format!(
                                    "{}@{:#x}+{:#x} {:.1}ms/{:.1}x",
                                    LATE_WHY_NAMES[why.min(LATE_WHY_N - 1)],
                                    addr,
                                    len,
                                    us as f64 / 1e3 / f,
                                    n as f64 / f
                                )
                            })
                            .collect();
                        tracing::info!(
                            "late_wait (on={}): flights {:.1}/f, settles {:.1}/f ({:.1} fl/settle), waits_met_ahead {:.1}/f, sigs_deferred {:.1}/f | wait_ms {:.1} ({}) | top_blockers: {}",
                            u8::from(lw_on),
                            lw_s[0] as f64 / f,
                            lw_s[1] as f64 / f,
                            avg_fl,
                            lw_s[3] as f64 / f,
                            lw_s[4] as f64 / f,
                            total_wait_ms,
                            reasons.join(", "),
                            if top_str.is_empty() {
                                "none".to_string()
                            } else {
                                top_str.join(", ")
                            },
                        );
                    }
                }
                {
                    let f = copy_frames.max(1.0);
                    let pf_cnt = G2_FLUSH_STATS[0].swap(0, Ordering::Relaxed);
                    let pf_us = G2_FLUSH_STATS[1].swap(0, Ordering::Relaxed);
                    let g2 = crate::descriptor::take_g2_sync_stats();
                    let mf_short = crate::descriptor::host::take_mirror_short_hits();
                    let ind_saved = crate::draw::take_indirect_barriers_saved();
                    let pf_on = crate::live::parallel_flush();
                    let pj_on = crate::live::port_journal();
                    let mf_mode = crate::live::mirror_fast();
                    let ikr_on = crate::live::indirect_keep_readable();
                    if pf_on || pj_on || mf_mode != 0 || ikr_on || g2[0] > 0 || mf_short > 0 || ind_saved > 0 {
                        tracing::info!(
                            "main33_g2_submit: parallel_flush={} ({:.1}/f {:.2}ms) port_journal={} (wait={:.2}ms early={:.1}/f late={:.1}/f asked={:.1}/f) \
                             mirror_fast={} (heaps_par={:.1}/f short_hits={:.0}/f sync={:.2}ms) indirect_keep_readable={} (barriers_saved={:.0}/f)",
                            u8::from(pf_on),
                            pf_cnt as f64 / f,
                            pf_us as f64 / 1e3 / f,
                            u8::from(pj_on),
                            g2[0] as f64 / 1e6 / f,
                            g2[1] as f64 / f,
                            g2[2] as f64 / f,
                            g2[3] as f64 / f,
                            crate::live::format_mirror_fast(mf_mode),
                            g2[4] as f64 / f,
                            mf_short as f64 / f,
                            g2[5] as f64 / 1e3 / f,
                            u8::from(ikr_on),
                            ind_saved as f64 / f,
                        );
                    }
                    // Task J: per-step kernel costs (`submit_kern:`), top-3 slow sync/flush (`slow_sync:`, `slow_flush:`),
                    // and idle-core worker pool + late_prewarm telemetry (`taskj_cpu:`).
                    let skern = crate::copystat::take_submit_kern();
                    if !skern.is_empty() {
                        let parts: Vec<String> = skern
                            .iter()
                            .map(|k| {
                                format!(
                                    "{}[vp={:.0}({:.1}ms) gw={:.1}ms flt={:.0}]",
                                    k.name,
                                    k.vp_calls as f64 / f,
                                    k.vp_us as f64 / 1e3 / f,
                                    k.gw_us as f64 / 1e3 / f,
                                    k.faults as f64 / f,
                                )
                            })
                            .collect();
                        tracing::info!("submit_kern: {}", parts.join(" | "));
                    }
                    let ssync = crate::copystat::take_slow_sync();
                    if !ssync.is_empty() {
                        let parts: Vec<String> = ssync
                            .iter()
                            .map(|s| {
                                if s.is_wait {
                                    format!("wait={:.1}ms", s.us as f64 / 1e3)
                                } else {
                                    format!(
                                        "{:.1}ms(h={} dp={} chg={} stale={} take={:.1}ms vp={} gw={:.1}ms flt={} top={}s/{}dp)",
                                        s.us as f64 / 1e3,
                                        s.heaps,
                                        s.dirty_pages,
                                        s.changed_slots,
                                        s.stale_slots,
                                        s.take_us as f64 / 1e3,
                                        s.vp_calls,
                                        s.gw_us as f64 / 1e3,
                                        s.faults,
                                        s.top_heap_slots,
                                        s.top_heap_dirty,
                                    )
                                }
                            })
                            .collect();
                        tracing::info!("slow_sync (top3): {}", parts.join(" | "));
                    }
                    let sfl = crate::copystat::take_slow_flush();
                    if !sfl.is_empty() {
                        let parts: Vec<String> = sfl
                            .iter()
                            .map(|fl| {
                                format!(
                                    "{:.1}ms(n={} span={:.1}MB cp={:.1}MB t={} vp={} gw={:.1}ms flt={} top={:#x}+{}KB->{}KB/{:.1}ms)",
                                    fl.us as f64 / 1e3,
                                    fl.items,
                                    fl.span_bytes as f64 / (1 << 20) as f64,
                                    fl.copied_bytes as f64 / (1 << 20) as f64,
                                    fl.threads,
                                    fl.vp_calls,
                                    fl.gw_us as f64 / 1e3,
                                    fl.faults,
                                    fl.top_addr,
                                    fl.top_span >> 10,
                                    fl.top_copied >> 10,
                                    fl.top_us as f64 / 1e3,
                                )
                            })
                            .collect();
                        tracing::info!("slow_flush (top3): {}", parts.join(" | "));
                    }
                    let wp_mode = crate::live::work_pool();
                    let wp_t = crate::texture::work_pool_threads();
                    let wp_calls = crate::texture::take_work_pool_calls();
                    let lp_on = crate::live::late_prewarm();
                    let lp_s = [
                        LATE_PREWARM_STATS[0].swap(0, Ordering::Relaxed),
                        LATE_PREWARM_STATS[1].swap(0, Ordering::Relaxed),
                        LATE_PREWARM_STATS[2].swap(0, Ordering::Relaxed),
                    ];
                    if wp_mode != 0 || wp_calls > 0 || lp_on || lp_s[0] > 0 {
                        tracing::info!(
                            "taskj_cpu: work_pool={}(t={} calls={:.1}/f) late_prewarm={} (runs={:.1}/f {:.1}ms {:.1}MB/f)",
                            wp_mode,
                            wp_t,
                            wp_calls as f64 / f,
                            u8::from(lp_on),
                            lp_s[0] as f64 / f,
                            lp_s[1] as f64 / 1e3 / f,
                            lp_s[2] as f64 / (1 << 20) as f64 / f,
                        );
                    }
                    let vs_mb = vram_shadow_mb();
                    let pr_on = crate::live::pool_reclaim();
                    let vg_mb = vram_gate_mb();
                    let swept = crate::placement::take_swept_heaps();
                    let g3: [u64; 5] = std::array::from_fn(|i| G3_VRAM_STATS[i].swap(0, Ordering::Relaxed));
                    if vs_mb > 0 || pr_on || vg_mb > 0 || swept > 0 || g3.iter().any(|&v| v > 0) {
                        let (vs_used, vs_cnt) = crate::shadow::vram_shadow_usage();
                        tracing::info!(
                            "main33_g3_ram: vram_shadow={:.0}/{vs_mb}MB (copies={vs_cnt} up={:.1}MB/f {:.2}ms rb={:.1}MB/f {:.2}ms) \
                             pool_reclaim={} (swept={:.1}/f) vram_gate={vg_mb}MB (denied={:.1}/f)",
                            vs_used as f64 / 1e6,
                            g3[0] as f64 / 1e6 / f,
                            g3[2] as f64 / 1e3 / f,
                            g3[1] as f64 / 1e6 / f,
                            g3[3] as f64 / 1e3 / f,
                            u8::from(pr_on),
                            swept as f64 / f,
                            g3[4] as f64 / f,
                        );
                    }
                }
                if jb_in > 0
                    || sip_scanned > 0
                    || skip_tabled > 0
                    || of_sent > 0
                    || mirror_fast > 0
                    || readable_fast > 0
                    || window_hits > 0
                    || crate::live::safe_copy()
                    || crate::live::async_submit()
                    || crate::live::skip_draw_tables()
                    || crate::live::one_flight()
                    || crate::live::present_queue()
                    || crate::live::fast_record()
                    || !crate::live::indirect_clamp()
                    || crate::live::indirect_window()
                    || crate::live::thin()
                {
                    tracing::info!(
                        "fps4: safe_copy={} sync_in_place={} ({:.0}/{:.0} slots/f) skip_draw_tables={} ({:.0}/f) \
                         join_barriers={} ({:.0}->{:.0}/f) async_submit={} one_flight={} (sent {:.1}/f done {:.1}/f prewarm {:.1}/f {:.1}ms) present_queue={} fast_record={} (mirror_fast {:.0}/f readable_fast {:.0}/f) indirect_clamp={} indirect_window={} ({:.0}/{:.0}/f) thin={}",
                        u8::from(crate::live::safe_copy()),
                        u8::from(crate::live::sync_in_place()),
                        sip_changed as f64 / copy_frames,
                        sip_scanned as f64 / copy_frames,
                        u8::from(crate::live::skip_draw_tables()),
                        skip_tabled as f64 / copy_frames,
                        u8::from(crate::live::join_barriers()),
                        jb_in as f64 / copy_frames,
                        jb_out as f64 / copy_frames,
                        u8::from(crate::live::async_submit()),
                        u8::from(crate::live::one_flight()),
                        of_sent as f64 / copy_frames,
                        of_done as f64 / copy_frames,
                        of_prewarms as f64 / copy_frames,
                        of_prewarm_us as f64 / 1000.0 / copy_frames,
                        u8::from(crate::live::present_queue()),
                        u8::from(crate::live::fast_record()),
                        mirror_fast as f64 / copy_frames,
                        readable_fast as f64 / copy_frames,
                        u8::from(crate::live::indirect_clamp()),
                        u8::from(crate::live::indirect_window()),
                        window_hits as f64 / copy_frames,
                        window_fills as f64 / copy_frames,
                        u8::from(crate::live::thin()),
                    );
                }
                if let Some([(local, budget), (system, system_budget)]) = video_memory() {
                    let (commit, working_set) = process_memory();
                    let (rec_kept, rec_drop, rec_shared) = crate::list::recycle_counts();
                    tracing::info!(
                        "video memory: {local:.0} MB of a {budget:.0} MB budget on the card, \
                         {system:.0} MB of {system_budget:.0} MB in system memory; process commit {:.0} MB, \
                         working set {:.0} MB; Rust heap {:.0} MB; placed textures made {:.0} MB; list upload memory {} blocks {:.0} MB;                          title memory copies {:.0} MB in {} (loose windows {:.0} MB in {});                          made so far: upload {:.0} MB, readback {:.0} MB, shared {:.0} MB; title view heaps made {} released {}, host heaps made {}, page tables alive {} let go {}; host lists alive {} (made {}, spare {}, early resets {}, recycle kept/drop/shared {}/{}/{}, allocators renewed {}+{})",
                        commit as f64 / 1e6,
                        working_set as f64 / 1e6,
                        crate::copystat::HEAP_BYTES.load(Ordering::Relaxed) as f64 / 1e6,
                        crate::resource::PLACED_BYTES.load(Ordering::Relaxed) as f64 / 1e6,
                        crate::list::UPLOADS[0].load(Ordering::Relaxed),
                        crate::list::UPLOADS[1].load(Ordering::Relaxed) as f64 / 1e6,
                        crate::shadow::LIVE[0].load(Ordering::Relaxed) as f64 / 1e6,
                        crate::shadow::LIVE[1].load(Ordering::Relaxed),
                        crate::shadow::LIVE[2].load(Ordering::Relaxed) as f64 / 1e6,
                        crate::shadow::LIVE[3].load(Ordering::Relaxed),
                        MADE_BYTES[0].load(Ordering::Relaxed) as f64 / 1e6,
                        MADE_BYTES[1].load(Ordering::Relaxed) as f64 / 1e6,
                        MADE_BYTES[2].load(Ordering::Relaxed) as f64 / 1e6,
                        crate::descriptor::HEAPS_MADE.load(Ordering::Relaxed),
                        crate::descriptor::HEAPS_RELEASED.load(Ordering::Relaxed),
                        crate::descriptor::host::HOST_HEAPS_MADE.load(Ordering::Relaxed),
                        crate::memory::tables_alive(),
                        crate::memory::TABLES_GONE.load(Ordering::Relaxed),
                        LISTS_ALIVE.load(Ordering::Relaxed),
                        LISTS_MADE.load(Ordering::Relaxed),
                        crate::list::spare_len(),
                        crate::list::early_resets_total(),
                        rec_kept,
                        rec_drop,
                        rec_shared,
                        ALLOCATORS_RENEWED.load(Ordering::Relaxed),
                        PRELUDE_ALLOCATORS_RENEWED.load(Ordering::Relaxed),
                    );
                    crate::copystat::maybe_log_memory_map();
                }
                let [gpu, title] = crate::resource::texture_census().map(|r| r.map(|b| b as f64 / 1e6));
                tracing::info!(
                    "host texture MB (used by lists, viewed by heap slots only, neither): GPU-written {:.0} {:.0} {:.0}, \
                     from title memory {:.0} {:.0} {:.0}",
                    gpu[0], gpu[1], gpu[2], title[0], title[1], title[2]
                );
                crate::frame::log();
                log_gpu_times(copy_frames);
                crate::copystat::log(copy_frames);
                crate::bindless::log(copy_frames);
                crate::shadow::log_views(copy_frames);
                let [n, bytes] = [0, 1].map(|i| crate::list::READ_BACKS[i].swap(0, Ordering::Relaxed));
                if n > 0 {
                    tracing::info!(
                        "texture read backs: {:.1}/frame, {:.1} KB/frame",
                        n as f64 / frames,
                        bytes as f64 / frames / 1e3
                    );
                }
                for (why, n) in drops.iter().take(40) {
                    tracing::info!(
                        "dropped {:.1}/frame without a host pipeline: {why}",
                        *n as f64 / frames
                    );
                }
            }
        }
        if self.caption.is_none() {
            // The window's own text, read without a message.
            let mut buffer = vec![0u16; 512];
            // SAFETY: a window handle and a buffer of that length.
            let n = unsafe { InternalGetWindowText(hwnd, &mut buffer) };
            buffer.truncate(n.max(0) as usize);
            self.caption = Some(buffer);
        }
        let Some(caption) = &self.caption else { return };
        let mut text = format!(" | VIctory {fps:.0} fps {ms:.1} ms/frame {draws:.0} draws/frame");
        #[cfg(feature = "diagnostics")]
        let overlay_head = format!("{fps:.1} fps  {ms:.0} ms  {draws:.0} draws");
        {
            // rx580: the process's committed memory and the card's memory in
            // the caption, to watch them against the RAM guard while playing.
            use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            let mut c = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
            // SAFETY: our own process and a sized structure.
            if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } != 0 {
                text.push_str(&format!(" | RAM {:.1} GB", c.PagefileUsage as f64 / (1u64 << 30) as f64));
            }
            if let Some([(own, _), (shared, _)]) = video_memory() {
                text.push_str(&format!(" | VRAM {:.1} + shared {:.1} GB", own / 1e3, shared / 1e3));
            }
        }
        #[cfg(feature = "diagnostics")]
        {
            let tail = text.split_once("draws/frame").map_or("", |(_, t)| t);
            crate::overlay::status(&format!("{overlay_head} | {}", tail.trim_start_matches(" | ")));
        }
        let mut text: Vec<u16> = caption.iter().copied().chain(text.encode_utf16()).collect();
        text.push(0);
        // Setting the text waits for the window's thread (a title thread,
        // which may not pump for a while), so a thread of ours does it and
        // presenting never waits; it takes the newest text when free.
        static PENDING: Mutex<Option<(usize, Vec<u16>)>> = Mutex::new(None);
        static SETTER: std::sync::Once = std::sync::Once::new();
        *PENDING.lock().unwrap_or_else(|e| e.into_inner()) = Some((hwnd.0 as usize, text));
        SETTER.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("victory-caption".into())
                .spawn(|| {
                    loop {
                        let next = PENDING.lock().unwrap_or_else(|e| e.into_inner()).take();
                        match next {
                            // SAFETY: a window handle and a NUL-terminated text.
                            Some((hwnd, text)) => unsafe {
                                let _ = SetWindowTextW(HWND(hwnd as *mut _), PCWSTR(text.as_ptr()));
                            },
                            None => std::thread::sleep(std::time::Duration::from_millis(100)),
                        }
                    }
                });
        });
    }
}

impl Host {
    /// Shows one or more `planes` (each a live host texture and its current
    /// host state, kept in that state), compositing planes 1.. on top of
    /// plane 0 when multiple planes are presented, as frame `frame` (saved if
    /// captures are on). `None` if nothing was shown; else, in diagnostics
    /// builds, whether the frame was black.
    pub(crate) fn present(&self, planes: &[(&ID3D12Resource, u32)], frame: u64) -> Option<bool> {
        self.present_with_compositor(planes, frame, Compositor::new)
    }

    fn present_with_compositor(
        &self,
        planes: &[(&ID3D12Resource, u32)],
        frame: u64,
        create_compositor: impl FnOnce(&ID3D12Device, DXGI_FORMAT) -> windows::core::Result<Compositor>,
    ) -> Option<bool> {
        let &(primary, _) = planes.first()?;
        // SAFETY: live resources.
        let primary_desc = unsafe { primary.GetDesc() };
        let Some(format) = swap_format(primary_desc.Format) else {
            tracing::warn!(format = primary_desc.Format.0, "cannot present this format");
            return None;
        };
        let (mut width, mut height) = (primary_desc.Width as u32, primary_desc.Height);
        for &(tex, _) in &planes[1..] {
            // SAFETY: live resource.
            let d = unsafe { tex.GetDesc() };
            width = width.max(d.Width as u32);
            height = height.max(d.Height);
        }
        // (rx580-main-fps) Optional cap on host swapchain/compositor/FrameGen
        // resolution (`VICTORY_SWAPCHAIN_MAX=WIDTHxHEIGHT`, e.g. `1280x720`) so
        // a 4K UI overlay plane does not force 4K Frame Generation on an 8 GB GPU.
        static SWAP_MAX: OnceLock<Option<(u32, u32)>> = OnceLock::new();
        if let Some((mw, mh)) = *SWAP_MAX.get_or_init(|| {
            let raw = std::env::var("VICTORY_SWAPCHAIN_MAX").ok()?;
            let (w, h) = raw.trim().split_once(['x', 'X'])?;
            let (w, h) = (w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?);
            (w >= 320 && h >= 240).then_some((w, h))
        }) {
            width = width.min(mw);
            height = height.min(mh);
        }
        let need_compositor =
            planes.len() > 1 || width != primary_desc.Width as u32 || height != primary_desc.Height;
        let mut presentation = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        let Presentation { presenter, retry } = &mut *presentation;
        if presenter.is_none() {
            *presenter = match retry
                .attempt(Instant::now(), || self.presenter(width, height, format))?
            {
                Ok(p) => Some(p),
                Err((step, e)) => {
                    tracing::warn!(error = %e, step, width, height, format = format.0, "no swap chain");
                    return None;
                }
            };
        }
        let p = presenter.as_mut()?;
        if (p.width, p.height, p.format) != (width, height, format) {
            #[cfg(feature = "diagnostics")]
            if let Some(fg) = &mut p.framegen {
                fg.disable(&p.swap_chain);
            }
            self.settle_flight();
            let resized = retry.attempt(Instant::now(), || {
                // SAFETY: no back buffer is held; every submission was waited for.
                unsafe {
                    p.swap_chain.ResizeBuffers(
                        BUFFERS,
                        width,
                        height,
                        format,
                        DXGI_SWAP_CHAIN_FLAG(0),
                    )
                }
            })?;
            match resized {
                Ok(()) => (p.width, p.height, p.format) = (width, height, format),
                Err(e) => {
                    tracing::warn!(error = %e, width, height, format = format.0, "swap chain not resized");
                    return None;
                }
            }
        }
        // Leave the copy list closed if compositor initialization fails.
        let compositor = if need_compositor {
            if p.compositor.as_ref().is_none_or(|c| c.format != format) {
                match create_compositor(&self.device, format) {
                    Ok(c) => p.compositor = Some(c),
                    Err(e) => {
                        tracing::warn!(error = %e, "no present compositor");
                        return None;
                    }
                }
            }
            Some(p.compositor.as_ref()?)
        } else {
            None
        };
        // SAFETY: our swap chain, list and live source textures.
        unsafe {
            let index = p.swap_chain.GetCurrentBackBufferIndex();
            let Ok(back) = p.swap_chain.GetBuffer::<ID3D12Resource>(index) else {
                return None;
            };
            p.copy.reset();
            let list = &p.copy.list;
            #[cfg(feature = "diagnostics")]
            let live_shot = crate::live::take_shot_name();
            #[cfg(feature = "diagnostics")]
            let want_frame = crate::capture::wanted(frame);
            let (capture, probe) = if !need_compositor {
                let (texture, state) = planes[0];
                let state = D3D12_RESOURCE_STATES(state as i32);
                let mut before = Vec::with_capacity(2);
                if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                    before.push(transition(texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE));
                }
                before.push(transition(
                    &back,
                    D3D12_RESOURCE_STATE_PRESENT,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ));
                list.ResourceBarrier(&before);
                list.CopyResource(&back, texture);
                #[cfg(feature = "diagnostics")]
                let capture = (want_frame || live_shot.is_some())
                    .then(|| crate::capture::read_back(&self.device, list, texture))
                    .flatten();
                #[cfg(feature = "diagnostics")]
                let probe = crate::capture::probe(&self.device, list, texture);
                #[cfg(not(feature = "diagnostics"))]
                let (capture, probe) = {
                    let _ = frame;
                    (None::<()>, None::<()>)
                };
                let mut after = Vec::with_capacity(2);
                if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                    after.push(transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state));
                }
                after.push(transition(
                    &back,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PRESENT,
                ));
                list.ResourceBarrier(&after);
                (capture, probe)
            } else {
                let comp = compositor.expect("compositor was created for multiple planes");
                let rtv = comp.rtv_heap.GetCPUDescriptorHandleForHeapStart();
                self.device.CreateRenderTargetView(
                    &back,
                    Some(&D3D12_RENDER_TARGET_VIEW_DESC {
                        Format: format,
                        ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
                        Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_RTV {
                                MipSlice: 0,
                                PlaneSlice: 0,
                            },
                        },
                    }),
                    rtv,
                );
                let srv_cpu_base = comp.srv_heap.GetCPUDescriptorHandleForHeapStart();
                let srv_gpu_base = comp.srv_heap.GetGPUDescriptorHandleForHeapStart();
                let count = planes.len().min(MAX_PLANES as usize);
                let mut before = Vec::with_capacity(count + 1);
                for (i, &(tex, state)) in planes[..count].iter().enumerate() {
                    let d = tex.GetDesc();
                    let srv_fmt = swap_format(d.Format).unwrap_or(d.Format);
                    let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: srv_cpu_base.ptr + i * comp.srv_stride as usize,
                    };
                    self.device.CreateShaderResourceView(
                        tex,
                        Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                            Format: srv_fmt,
                            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Texture2D: D3D12_TEX2D_SRV {
                                    MostDetailedMip: 0,
                                    MipLevels: 1,
                                    PlaneSlice: 0,
                                    ResourceMinLODClamp: 0.0,
                                },
                            },
                        }),
                        handle,
                    );
                    let state = D3D12_RESOURCE_STATES(state as i32);
                    let first_use = planes[..i]
                        .iter()
                        .all(|&(other, _)| other.as_raw() != tex.as_raw());
                    if first_use && state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        before.push(transition(
                            tex,
                            state,
                            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                        ));
                    }
                }
                before.push(transition(
                    &back,
                    D3D12_RESOURCE_STATE_PRESENT,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                ));
                list.ResourceBarrier(&before);
                list.SetDescriptorHeaps(&[Some(comp.srv_heap.clone())]);
                list.SetGraphicsRootSignature(&comp.root);
                list.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: width as f32,
                    Height: height as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]);
                list.RSSetScissorRects(&[RECT {
                    left: 0,
                    top: 0,
                    right: width as i32,
                    bottom: height as i32,
                }]);
                list.OMSetRenderTargets(1, Some(&rtv), false, None);
                list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                for i in 0..count {
                    list.SetPipelineState(if i == 0 { &comp.opaque } else { &comp.overlay });
                    list.SetGraphicsRootDescriptorTable(
                        0,
                        D3D12_GPU_DESCRIPTOR_HANDLE {
                            ptr: srv_gpu_base.ptr + (i as u64) * u64::from(comp.srv_stride),
                        },
                    );
                    list.DrawInstanced(3, 1, 0, 0);
                }
                #[cfg(feature = "diagnostics")]
                let (capture, probe) = {
                    list.ResourceBarrier(&[transition(
                        &back,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                    let capture = (want_frame || live_shot.is_some())
                        .then(|| crate::capture::read_back(&self.device, list, &back))
                        .flatten();
                    let probe = crate::capture::probe(&self.device, list, &back);
                    list.ResourceBarrier(&[transition(
                        &back,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_PRESENT,
                    )]);
                    (capture, probe)
                };
                #[cfg(not(feature = "diagnostics"))]
                let (capture, probe) = {
                    let _ = frame;
                    list.ResourceBarrier(&[transition(
                        &back,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        D3D12_RESOURCE_STATE_PRESENT,
                    )]);
                    (None::<()>, None::<()>)
                };
                let mut after = Vec::with_capacity(count);
                for (i, &(tex, state)) in planes[..count].iter().enumerate() {
                    let state = D3D12_RESOURCE_STATES(state as i32);
                    let first_use = planes[..i]
                        .iter()
                        .all(|&(other, _)| other.as_raw() != tex.as_raw());
                    if first_use && state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        after.push(transition(
                            tex,
                            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                            state,
                        ));
                    }
                }
                if !after.is_empty() {
                    list.ResourceBarrier(&after);
                }
                (capture, probe)
            };
            // (rx580-main-fps) The in-game switch box, after the screenshot
            // read-back so shots stay clean.
            #[cfg(feature = "diagnostics")]
            if crate::overlay::wanted() {
                list.ResourceBarrier(&[transition(
                    &back,
                    D3D12_RESOURCE_STATE_PRESENT,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
                crate::overlay::draw(&self.device, list, &back, format, width, height, p.hwnd);
                list.ResourceBarrier(&[transition(
                    &back,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PRESENT,
                )]);
            }
            // Frame generation reads the last submitted upscale's depth and
            // motion in this list, before the present inserts its frames.
            #[cfg(feature = "diagnostics")]
            let generated = match &mut p.framegen {
                Some(fg) => {
                    self.settle_flight();
                    fg.prepare(&p.swap_chain, &self.device, &p.copy, [width, height], frame)
                }
                None => false,
            };
            #[cfg(not(feature = "diagnostics"))]
            let generated = false;
            p.copy.close();
            self.execute(&[&p.copy]);
            #[cfg(feature = "diagnostics")]
            if let Some((buffer, footprint)) = capture {
                if want_frame {
                    crate::capture::save_read_back(frame, &buffer, &footprint);
                }
                if let Some((name, fallback_dir)) = live_shot {
                    crate::capture::save_read_back_as(&name, &fallback_dir, &buffer, &footprint);
                }
            }
            // The proxy paces generated frames against the display.
            let presented = p.swap_chain.Present(u32::from(generated), DXGI_PRESENT(0));
            #[cfg(feature = "diagnostics")]
            if generated && let Some(fg) = &mut p.framegen {
                if presented.is_ok() {
                    fg.presented(&p.swap_chain, frame);
                } else {
                    tracing::warn!(?presented, frame, "FidelityFX frame generation: present failed; off");
                    fg.disable(&p.swap_chain);
                }
            }
            let _ = presented;
            p.meter.frame(p.hwnd);
            #[cfg(feature = "diagnostics")]
            return Some(probe.is_some_and(|b| crate::capture::black(&b)));
            #[cfg(not(feature = "diagnostics"))]
            {
                let _ = (capture, probe);
                Some(false)
            }
        }
    }

    fn presenter(
        &self,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> Result<Presenter, (&'static str, windows::core::Error)> {
        let hwnd = match title_window() {
            Some(hwnd) => hwnd,
            None => window(width, height).map_err(|e| ("window", e))?,
        };
        // SAFETY: plain object creation for our window.
        unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))
                .map_err(|e| ("DXGI factory", e))?;
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: BUFFERS,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                ..Default::default()
            };
            #[cfg(feature = "diagnostics")]
            let (swap_chain, framegen) = match crate::framegen::enabled()
                .then(|| crate::framegen::Presentation::create(&factory, &self.queue, hwnd, &desc))
                .flatten()
            {
                Some((swap_chain, fg)) => (swap_chain, Some(fg)),
                None => (
                    factory
                        .CreateSwapChainForHwnd(&self.queue, hwnd, &desc, None, None)
                        .and_then(|chain| chain.cast::<IDXGISwapChain3>())
                        .map_err(|e| ("swap chain", e))?,
                    None,
                ),
            };
            #[cfg(not(feature = "diagnostics"))]
            let swap_chain = factory
                .CreateSwapChainForHwnd(&self.queue, hwnd, &desc, None, None)
                .and_then(|chain| chain.cast::<IDXGISwapChain3>())
                .map_err(|e| ("swap chain", e))?;
            let copy = self.new_list().map_err(|e| ("copy list", e))?;
            copy.close();
            tracing::info!(width, height, format = format.0, "presenting to a window");
            Ok(Presenter {
                swap_chain,
                width,
                height,
                format,
                copy,
                hwnd,
                meter: Meter::new(),
                compositor: None,
                #[cfg(feature = "diagnostics")]
                framegen,
            })
        }
    }
}

/// A visible top-level window of this process: the one the title made, if
/// it made one.
fn title_window() -> Option<HWND> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> windows::core::BOOL {
        let mut process = 0;
        // SAFETY: a window handle from the enumeration; `found` is ours.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            if process == windows::Win32::System::Threading::GetCurrentProcessId()
                && IsWindowVisible(hwnd).as_bool()
            {
                *(found.0 as *mut Option<HWND>) = Some(hwnd);
                return false.into();
            }
        }
        true.into()
    }
    let mut found: Option<HWND> = None;
    // SAFETY: the callback only writes `found`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    found
}

/// `state` without the bits the host texture's flags forbid: the console
/// lets the title name states its own resources allow (unordered access on
/// a depth target, whose host copy cannot have both).
pub(crate) fn legal_state(texture: &ID3D12Resource, state: u32) -> u32 {
    // SAFETY: a plain query.
    legal_for(unsafe { texture.GetDesc() }.Flags.0 as u32, state)
}

/// [`legal_state`] for a texture with resource flags `flags`.
pub(crate) fn legal_for(flags: u32, state: u32) -> u32 {
    // (flag, set or clear forbids, state bits): render target, unordered
    // access, depth, denied shader resource.
    const FORBIDDEN: [(u32, bool, u32); 4] = [
        (0x1, false, 0x4),
        (0x4, false, 0x8),
        (0x2, false, 0x10 | 0x20),
        (0x8, true, 0x40 | 0x80),
    ];
    FORBIDDEN
        .iter()
        .filter(|&&(flag, deny, _)| (flags & flag != 0) == deny)
        .fold(state, |s, &(_, _, bits)| s & !bits)
}

impl Host {
    /// Diagnostics, `VICTORY_COPIES_IN_VIDEO_MEMORY`: [`Host::shared_buffer`]s
    /// (host copies of title memory among them) in video memory the CPU maps
    /// (a GPU upload heap, where the host has one), to measure how much of
    /// the GPU's time is shaders reading the copies over the bus. CPU reads
    /// of them (snapshots, copy-backs) become slow: for that measurement only.
    #[cfg(feature = "diagnostics")]
    fn copies_in_video_memory(&self) -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            if !crate::switch::on("VICTORY_COPIES_IN_VIDEO_MEMORY") {
                return false;
            }
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
            // SAFETY: the query writes its own structure of the given size.
            let ok = unsafe {
                self.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS16,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                )
            }
            .is_ok()
                && options.GPUUploadHeapSupported.as_bool();
            tracing::warn!(on = ok, "host copies of title memory in video memory (diagnostics)");
            ok
        })
    }

    /// A buffer in system memory that the CPU maps (write-back, so reading
    /// it is fast too) and shaders read and write: for host copies of title
    /// memory that shaders write, which upload memory cannot be. Starts in
    /// the common state (buffers move out of it implicitly).
    /// Whether `shared_buffer` mappings are CPU-cached (`WRITE_BACK` L0 RAM) rather than
    /// uncached `GPU_UPLOAD` memory, making AVX2 read-compare-write (`copy_diff`) fast.
    pub(crate) fn copies_cached(&self) -> bool {
        #[cfg(feature = "diagnostics")]
        {
            !self.copies_in_video_memory()
        }
        #[cfg(not(feature = "diagnostics"))]
        {
            true
        }
    }

    pub(crate) fn shared_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        MADE_BYTES[2].fetch_add(size, std::sync::atomic::Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        #[cfg(feature = "diagnostics")]
        let heap = if self.copies_in_video_memory() {
            D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() }
        } else {
            heap
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, "no shared buffer");
                None
            }
        }
    }
}

/// Host resources that view heap slots stopped viewing while a submission
/// may have been running ([`retire`]). Sharded so recording threads overwriting
/// view heap slots do not contend on a single global mutex.
const RETIRED_SHARDS: usize = 16;
static RETIRED: [Mutex<Vec<ID3D12Resource>>; RETIRED_SHARDS] =
    [const { Mutex::new(Vec::new()) }; RETIRED_SHARDS];

/// Keeps `resource` alive until the GPU work running now (or the next
/// submission's) has run: title threads rewrite view heap slots while the
/// GPU runs, and a shader that took the old descriptor still reads what it
/// views.
pub(crate) fn retire(resource: ID3D12Resource) {
    let shard = (windows::core::Interface::as_raw(&resource) as usize >> 6) & (RETIRED_SHARDS - 1);
    RETIRED[shard].lock().unwrap_or_else(|e| e.into_inner()).push(resource);
}

/// After a submission has run, with none running: the retired resources go.
pub(crate) fn release_retired() {
    let mut retired = Vec::new();
    for shard in &RETIRED {
        let mut g = shard.lock().unwrap_or_else(|e| e.into_inner());
        if !g.is_empty() {
            if retired.is_empty() {
                retired = std::mem::take(&mut *g);
            } else {
                retired.append(&mut *g);
            }
        }
    }
    if !retired.is_empty() {
        release_later(Box::new(retired));
    }
}

/// Drops `what` on a thread of its own: releasing a D3D12 resource is a
/// kernel call (~5 % of a world frame on the title's submitting thread,
/// run perf1). Only for objects no GPU work in flight uses.
fn release_later(what: Box<dyn std::any::Any + Send>) {
    type Release = std::sync::mpsc::Sender<Box<dyn std::any::Any + Send>>;
    static RELEASE: OnceLock<Release> = OnceLock::new();
    let release = RELEASE.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Box<dyn std::any::Any + Send>>();
        // Without the thread the receiver is gone: sends fail and drop here.
        let _ = std::thread::Builder::new()
            .name("victory-release".into())
            .spawn(move || rx.into_iter().for_each(drop));
        tx
    });
    let _ = release.send(what);
}

/// Diagnostics: a noted command running a shader `VICTORY_TRACE_SHADERS`
/// names (hashes, comma-separated) is logged with what it binds: all of
/// them in listed capture frames, the first 500 elsewhere.
#[cfg(feature = "diagnostics")]
fn traced(what: &str) {
    static LOGGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if is_traced(what)
        && (crate::capture::listed(crate::queue::presented() + 1)
            || LOGGED.fetch_add(1, Ordering::Relaxed) < 500)
    {
        tracing::info!("traced command: {what}");
    }
}

/// The shader hashes `VICTORY_TRACE_SHADERS` lists (comma-separated;
/// diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn traced_shaders() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        let v = std::env::var("VICTORY_TRACE_SHADERS").unwrap_or_default();
        v.split(',').map(str::trim).filter(|h| !h.is_empty()).map(str::to_owned).collect()
    })
}

/// Whether `what` names a shader [`traced_shaders`] lists.
#[cfg(feature = "diagnostics")]
pub(crate) fn is_traced(what: &str) -> bool {
    traced_shaders().iter().any(|h| what.contains(h.as_str()))
}

/// Diagnostics, `VICTORY_GPU_TIMING`: every command of the list during
/// whose run (each list alone) the device was found removed.
fn removed_during(runs: &[&HostList], list: Option<usize>) -> String {
    #[cfg(feature = "diagnostics")]
    if let Some(i) = list {
        let notes = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner());
        let mut text = format!("; removed while list {i} ran alone ({} commands):", notes.len());
        for (k, (n, _)) in notes.iter().enumerate() {
            text.push_str(&format!(" [{k}] {n}"));
        }
        return text;
    }
    let _ = (runs, list);
    String::new()
}

/// For adapters without device-removed data (the software one): the last
/// commands each list of the failed submission noted (diagnostics, with
/// `VICTORY_D3D12_DRED`).
fn last_notes(runs: &[&HostList]) -> String {
    #[cfg(feature = "diagnostics")]
    {
        let mut text = String::new();
        for (i, r) in runs.iter().enumerate() {
            let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
            for (n, _) in notes.iter().rev().take(6).rev() {
                text.push_str(&format!("; list {i} of {}, of its {}: {n}", runs.len(), notes.len()));
            }
        }
        text
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = runs;
        String::new()
    }
}

/// Where the faulting address `va` lies against a range `(start, bytes)` a
/// command reads (diagnostics).
#[cfg(feature = "diagnostics")]
fn fault_in(va: u64, (start, bytes): (u64, u64)) -> String {
    let end = start + bytes;
    if va < start {
        format!(" (fault {:#x} below its source)", start - va)
    } else if va < end {
        format!(" (fault at source +{:#x})", va - start)
    } else {
        format!(" (fault {:#x} past its source's end)", va - end)
    }
}

/// The commands that may have been running where a list stopped at
/// command `done`: those between the barriers around it (work between
/// barriers overlaps on the GPU), by kind, and what the markers just
/// before them say (`HostList::note_op`: diagnostics builds with
/// device-removed data on).
fn in_flight(history: &[D3D12_AUTO_BREADCRUMB_OP], markers: &[(u32, String)], done: usize) -> String {
    let barrier = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER;
    let from = history[..done].iter().rposition(barrier).map_or(0, |b| b + 1);
    let to = history[done..]
        .iter()
        .position(barrier)
        .map_or(history.len(), |b| (done + b).max(done + 1));
    let mut text = format!(", commands {from}..{to} between its barriers:");
    let mut shown = 0;
    for i in from..to {
        let op = history[i];
        if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER || shown == 12 {
            continue;
        }
        shown += 1;
        let marker = i
            .checked_sub(1)
            .filter(|&m| history[m] == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
            .and_then(|m| markers.iter().find(|(at, _)| *at as usize == m))
            .map_or("no marker", |(_, s)| s.as_str());
        text.push_str(&format!("; command {i} (op {}): {marker}", op.0));
    }
    text
}

pub(crate) fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    #[cfg(test)]
    tests::ISSUED.with(|l| l.borrow_mut().push((resource.as_raw() as usize, before.0 as u32, after.0 as u32)));
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// A window of the given client size, owned by its own message thread.
fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("victory-window".into())
        .spawn(move || {
            let made = make_window(width, height);
            let ok = made.is_ok();
            let _ = sender.send(made.map(|h| h.0 as usize));
            if ok {
                pump();
            }
        })
        .map_err(|_| windows::core::Error::empty())?;
    let hwnd = receiver
        .recv()
        .map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(hwnd as *mut _))
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: the default handling for our window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    const CLASS: PCWSTR = w!("VIctory");
    // SAFETY: registers our class once and creates a window of it.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)?;
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            CLASS,
            w!("VIctory"),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rect.right - rect.left,
            rect.bottom - rect.top,
            None,
            None,
            Some(instance.into()),
            None,
        )
    }
}

fn pump() {
    let mut message = MSG::default();
    // SAFETY: the standard message loop of this thread's window.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

#[cfg(test)]
mod batch {   // `mod tests` is already taken at the top of this file
    use super::Batch;

    /// A host copy of tracked title memory: a submission whose lists all ask
    /// for it whole copies the one page the title wrote, once, and again
    /// only after a step that writes title memory.
    #[test]
    fn a_copy_is_refreshed_once_per_submission_by_the_pages_written() {
        use crate::watch::PAGE;
        let p = crate::watch::tests::pool(4);
        let len = 4 * PAGE;
        crate::shadow::register(p, p as u64, len as u64);
        let Some(copy) = crate::shadow::find(p as u64, len as u64) else {
            crate::shadow::unregister(p, p as u64);
            return; // no host GPU here
        };
        let mut batch = Batch::default();
        batch.add(&copy, p, len);
        assert_eq!(batch.flush(), len, "all of it at first");
        // SAFETY: our pool, guarded since the copy took it.
        unsafe { ((p + PAGE + 8) as *mut u8).write_volatile(7) };
        // The next submission: two lists ask for the copy.
        let mut batch = Batch::default();
        batch.add(&copy, p, len);
        batch.add(&copy, p + 100, 200);
        assert_eq!(batch.flush(), PAGE, "the page written");
        assert_eq!(copy.read_host((p + PAGE + 8) as u64, 1)[0], 7);
        // SAFETY: as above.
        unsafe { (p as *mut u8).write_volatile(1) };
        batch.add(&copy, p, len);
        assert_eq!(batch.flush(), 0, "nothing again in the submission");
        batch.title_written();
        batch.add(&copy, p, len);
        assert_eq!(batch.flush(), PAGE, "after a title write, what changed");
        crate::shadow::unregister(p, p as u64);
        drop(copy);
        crate::watch::tests::free(p);
    }
}


#[cfg(test)]
mod withholding {
    /// A list in which a program using title memory missed memory: what
    /// that program wrote is withheld from title memory and leaves the
    /// copies at once; what an ordinary program wrote in the same list goes
    /// back and stays in its copy (run light13: the imposter transforms in
    /// the BVH builder's list); an ordinary range overlapping a withheld one
    /// is withheld with it, since its copy-back would take the other's bytes
    /// along.
    #[test]
    fn only_programs_using_title_memory_are_withheld() {
        use crate::watch::PAGE;
        let Some(host) = super::host() else {
            return; // no host GPU here
        };
        let pools = [crate::watch::tests::pool(1), crate::watch::tests::pool(1)];
        for &p in &pools {
            // SAFETY: our pool, not guarded yet.
            unsafe { ((p + 16) as *mut u8).write_volatile(0x11) };
            crate::shadow::register(p, p as u64, PAGE as u64);
        }
        let copies: Vec<_> = pools.iter().map(|&p| crate::shadow::find(p as u64, PAGE as u64).unwrap()).collect();
        let list = host.new_list().unwrap();
        // (copy, start, bytes, the writer uses title memory, byte written at +0 and +16)
        let writes = [(0, 0, 32, false, 0x22), (1, 16, 16, true, 0x33), (1, 0, 32, false, 0x44)];
        for &(k, at, len, memory, value) in &writes {
            let _writer = list.writer_uses_memory(memory);
            let (copy, address) = (copies[k].clone(), (pools[k] + at) as u64);
            copy.refresh(&list, address, len);
            copy.gpu_writes(&list, address, len, false);
            // The shader's write, after the step that keeps the range's bytes.
            list.defer_host(move || copy.write_host(address, &[value]));
        }
        list.defer_missed(|| true);
        list.close();
        host.execute(&[&list]);
        // SAFETY: bytes of our pools.
        let title = |k: usize, at: usize| unsafe { ((pools[k] + at) as *const u8).read_volatile() };
        let copy = |k: usize, at: usize| {
            copies[k].update(pools[k], PAGE);
            copies[k].read_host((pools[k] + at) as u64, 1)[0] & 0xff
        };
        assert_eq!((title(0, 0), copy(0, 0)), (0x22, 0x22), "an ordinary program's write goes back and stays");
        assert_eq!((title(1, 16), copy(1, 16)), (0x11, 0x11), "withheld, then dropped from the copy");
        assert_eq!((title(1, 0), copy(1, 0)), (0, 0), "overlapping a withheld range: withheld with it");
        for (&p, copy) in pools.iter().zip(copies) {
            crate::shadow::unregister(p, p as u64);
            drop(copy);
            crate::watch::tests::free(p);
        }
    }
}

#[cfg(test)]
mod mesh_scratch {
    use super::{MESH_CHUNK, MESH_CHUNK_FIRST, MESH_POOL_BUDGET, Pool};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::Interface;

    /// A small buffer standing for a chunk (the pool only keeps it).
    fn buffer(device: &ID3D12Device) -> ID3D12Resource {
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: a plain buffer creation.
        unsafe {
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut r,
                )
                .unwrap();
        }
        r.unwrap()
    }

    #[test]
    fn draws_get_their_own_regions_and_chunks_come_back_after_a_reset() {
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: a plain device creation with a valid out pointer.
        if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            eprintln!("no D3D12 device; skipped");
            return;
        }
        let device = device.unwrap();
        let mut made = Vec::new();
        let mut pool = Pool::default();
        let mut region = |pool: &mut Pool, len| {
            pool.region(len, true, None, |size| {
                made.push(size);
                Some(buffer(&device))
            })
            .unwrap()
        };
        let same = |a: &super::ScratchRegion, b: &super::ScratchRegion| {
            a.buffer.as_raw() == b.buffer.as_raw()
        };
        let a = region(&mut pool, 1000);
        let b = region(&mut pool, 300);
        assert_eq!((a.offset, a.first), (0, true));
        // 256-byte aligned after the first; the chunk is already a UAV.
        assert_eq!((b.offset, b.first), (1024, false));
        assert!(same(&a, &b));
        // Bigger than a chunk: one of its own, a power of two.
        let big = region(&mut pool, 100 << 20);
        assert_eq!((big.offset, big.first), (0, true));
        assert!(!same(&a, &big));
        let after = region(&mut pool, 10);
        assert_eq!((after.offset, after.first), (100 << 20, false));
        // After a reset the first chunk serves again, from COMMON.
        pool.reset();
        let again = region(&mut pool, 10);
        assert_eq!((again.offset, again.first), (0, true));
        assert!(same(&a, &again));
        assert_eq!(made, [MESH_CHUNK_FIRST, 128 << 20]);
    }

    #[test]
    fn a_list_starts_small_and_its_chunks_double_up_to_the_cap() {
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: a plain device creation with a valid out pointer.
        if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            eprintln!("no D3D12 device; skipped");
            return;
        }
        let device = device.unwrap();
        let mut made = Vec::new();
        let mut pool = Pool::default();
        // Regions of 768 KiB: one per chunk until the chunks hold more.
        for _ in 0..12 {
            pool.region(768 << 10, true, None, |size| {
                made.push(size);
                Some(buffer(&device))
            })
            .unwrap();
        }
        assert_eq!(made[..3], [MESH_CHUNK_FIRST, 2 << 20, 4 << 20]);
        assert!(made.iter().all(|&s| s <= MESH_CHUNK));
        // 12 regions of 768 KiB fit in 1 + 2 + 4 + 8 MiB: four chunks.
        assert_eq!(made.len(), 4, "{made:?}");
        // A list with one small draw keeps 1 MiB, not 64.
        let mut small = Pool::default();
        let mut one = Vec::new();
        small
            .region(4096, true, None, |size| {
                one.push(size);
                Some(buffer(&device))
            })
            .unwrap();
        assert_eq!(one, [MESH_CHUNK_FIRST]);
    }

    #[test]
    fn past_its_budget_a_list_reuses_its_chunks_from_the_start() {
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: a plain device creation with a valid out pointer.
        if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            eprintln!("no D3D12 device; skipped");
            return;
        }
        let device = device.unwrap();
        let mut made = Vec::new();
        let mut pool = Pool::default();
        // Indirect draws reserving 32 MiB each, many of them in one list.
        let mut offsets = Vec::new();
        for _ in 0..40 {
            let r = pool
                .region(32 << 20, true, None, |size| {
                    made.push(size);
                    Some(buffer(&device))
                })
                .unwrap();
            offsets.push(r.offset);
        }
        let held: u64 = made.iter().sum();
        assert!(held <= MESH_POOL_BUDGET, "{made:?}");
        // The regions came round again: the first offset recurs.
        assert!(offsets.iter().skip(1).any(|&o| o == offsets[0]));
        // With allow_wrap=false, once the remaining room is exhausted it returns None instead of wrapping.
        while pool.region(32 << 20, false, None, |_| panic!("no new chunk past the budget")).is_some() {}
        assert!(
            pool.region(32 << 20, false, None, |_| panic!("no new chunk past the budget"))
                .is_none()
        );
        // A reused chunk is no longer `first`: it stays a UAV.
        let r = pool
            .region(32 << 20, true, None, |_| panic!("no new chunk past the budget"))
            .unwrap();
        assert!(!r.first);
    }
}

#[cfg(all(test, feature = "diagnostics"))]
mod present_plane_tests {
    use super::*;

    #[test]
    fn compositor_failure_preserves_single_plane_presentation() {
        let Some(host) = host() else {
            eprintln!("skipping PresentX recovery: no D3D12 device");
            return;
        };
        let list = host.new_list().unwrap();
        let make_plane = |width, height, color: &[f32; 4]| {
            let mut texture = None;
            // SAFETY: live device, valid render target description, and an open list.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_DEFAULT,
                            ..Default::default()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: width,
                            Height: height,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            SampleDesc: DXGI_SAMPLE_DESC {
                                Count: 1,
                                Quality: 0,
                            },
                            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        None,
                        &mut texture,
                    )
                    .unwrap();
                let texture = texture.unwrap();
                list.list
                    .ClearRenderTargetView(host.rtv(&texture, None), color, None);
                texture
            }
        };
        let scene = make_plane(32, 32, &[1.0, 0.0, 0.0, 1.0]);
        let overlay = make_plane(32, 32, &[0.0, 0.0, 128.0 / 255.0, 128.0 / 255.0]);
        list.close();
        host.execute(&[&list]);
        let state = D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32;
        assert!(
            host.present(&[(&scene, state)], 1).is_some(),
            "single-plane control"
        );
        let mut attempted = false;
        assert!(
            host.present_with_compositor(&[(&scene, state), (&overlay, state)], 2, |_, _| {
                attempted = true;
                Err(windows::core::Error::from_hresult(
                    windows::Win32::Foundation::E_FAIL,
                ))
            })
            .is_none(),
            "injected compositor failure"
        );
        assert!(attempted);
        assert!(
            host.present(&[(&scene, state)], 3).is_some(),
            "single-plane presentation after compositor initialization failed"
        );
    }

    #[test]
    fn late_wait_range_merge_and_value_prediction() {
        let mut r = Vec::new();
        join_ranges(&mut r, [(100, 200), (50, 120), (300, 400), (200, 250)]);
        assert_eq!(r, vec![(50, 250), (300, 400)]);
        assert!(touches(&r, 40, 51));
        assert!(!touches(&r, 250, 300));
        assert!(touches(&r, 299, 301));

        // Verify `late_predicted_value` sees the latest in-flight `Written::Value`
        // and returns `None` if superseded by a non-value write (e.g. timestamp).
        {
            let mut line = LATE_LINE.lock().unwrap_or_else(|e| e.into_inner());
            line.items.push(LateItem::Write(0x1000, crate::queue::Written::Value(42), 8));
            line.items.push(LateItem::Write(0x1000, crate::queue::Written::Value(99), 8));
            line.items.push(LateItem::Write(0x2000, crate::queue::Written::Value(7), 8));
            line.items.push(LateItem::Write(0x2000, crate::queue::Written::GpuTimestamp, 8));
            LATE_ACTIVE.store(true, Ordering::Release);
        }
        assert_eq!(late_predicted_value(0x1000, 8), Some(99));
        assert_eq!(late_predicted_value(0x1000, 4), Some(99));
        assert_eq!(late_predicted_value(0x2000, 8), None);
        assert_eq!(late_predicted_value(0x3000, 8), None);
        {
            let mut line = LATE_LINE.lock().unwrap_or_else(|e| e.into_inner());
            line.items.clear();
            LATE_ACTIVE.store(false, Ordering::Release);
        }
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn taskg_submit_steps_and_recording_histogram() {
        let _ = crate::copystat::take_submit_steps();
        crate::copystat::submit_step_us(crate::copystat::SubmitStep::SyncHeaps, 1234);
        crate::copystat::submit_step_us(crate::copystat::SubmitStep::LateCheck, 56);
        let steps = crate::copystat::take_submit_steps();
        assert_eq!(steps[0].0, "sync_heaps");
        assert_eq!(steps[0].1, 1);
        assert_eq!(steps[0].2, 1234);
        assert_eq!(steps[1].0, "late_check");
        assert_eq!(steps[1].2, 56);

        let _ = crate::copystat::take_recording_ops();
        let now = std::time::Instant::now();
        crate::copystat::recorded_op(crate::copystat::RecordOp::Indirect, now);
        let ops = crate::copystat::take_recording_ops();
        let ind = ops.iter().find(|o| o.name == "Indirect").expect("Indirect op recorded");
        assert_eq!(ind.calls, 1);
        assert_eq!(ind.hist.iter().sum::<u64>(), 1);
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn taskh_state_di_sync_subtimers_and_spikes() {
        let _ = crate::copystat::take_state_subs();
        crate::copystat::state_sub_ns(crate::copystat::StateSub::Viewports, 5_000);
        crate::copystat::state_sub_ns(crate::copystat::StateSub::FlushMesh, 250_000);
        let st = crate::copystat::take_state_subs();
        assert_eq!(st[0].0, "flush_mesh");
        assert_eq!(st[0].2, 250_000);
        assert_eq!(st[1].0, "viewports");

        let _ = crate::copystat::take_di_subs();
        crate::copystat::di_sub_ns(crate::copystat::DiSub::FlushMesh, 900_000);
        crate::copystat::di_sub_ns(crate::copystat::DiSub::Prepare, 20_000);
        let di = crate::copystat::take_di_subs();
        assert_eq!(di[0].0, "flush_mesh");
        assert_eq!(di[0].2, 900_000);
        assert_eq!(di[1].2, 20_000);

        let _ = crate::copystat::take_rec_spikes();
        crate::copystat::note_rec_spike("viewports", 500, 0, 0); // <2ms ignored
        crate::copystat::note_rec_spike("topology", 12_500, 12_400, 32);
        let spikes = crate::copystat::take_rec_spikes();
        assert_eq!(spikes.len(), 1);
        assert_eq!(spikes[0].label, "topology");
        assert_eq!(spikes[0].batch_len, 32);

        let _ = crate::copystat::take_sync_subs();
        crate::copystat::sync_sub_us(crate::copystat::SyncSub::TakePages, 333);
        crate::copystat::sync_sub_counts(true, 0, 0);
        crate::copystat::sync_sub_counts(false, 12, 400);
        let (sy, aux) = crate::copystat::take_sync_subs();
        assert_eq!(sy[0], ("take_pages", 333));
        assert_eq!(aux, [1, 12, 400]);
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn taski_pooled_parallel_and_flush_mesh_stale_counters() {
        let sum = std::sync::atomic::AtomicUsize::new(0);
        crate::texture::in_parallel_pooled(257, 16, |i| {
            sum.fetch_add(i + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 257 * 258 / 2);

        let _ = crate::copystat::take_flush_mesh_ops();
        crate::copystat::flush_mesh_step_ns(crate::copystat::FlushMeshStep::P2UserData, 500_000);
        crate::copystat::flush_mesh_aux(0, 1);
        crate::copystat::flush_mesh_aux(1, 176);
        let (fm, aux) = crate::copystat::take_flush_mesh_ops();
        assert_eq!(fm[0].0, "p2_ud");
        assert_eq!(fm[0].2, 500_000);
        assert_eq!(aux[0], 1);
        assert_eq!(aux[1], 176);

        let _ = crate::copystat::take_stale_diag();
        crate::copystat::note_stale_kind(6, 12);
        crate::copystat::add_stale_sub_ns(4, 99_000);
        let (k, ns) = crate::copystat::take_stale_diag();
        assert_eq!(k[6], 12);
        assert_eq!(ns[4], 99_000);
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn taskj_step_kern_slow_log_and_work_pool() {
        let _ = crate::copystat::take_submit_kern();
        {
            let _scope = crate::copystat::StepScope::enter(
                crate::copystat::SubmitStep::BatchFlush as u8,
            );
            let sum = std::sync::atomic::AtomicUsize::new(0);
            let used = crate::texture::in_parallel_work_with(64, 4, 3, |i| {
                if i == 0 {
                    crate::copystat::note_step_vp(120);
                    crate::copystat::note_step_guard_wait(45);
                }
                sum.fetch_add(i + 1, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), 64 * 65 / 2);
            assert!(used >= 2);
            crate::copystat::note_step_faults(crate::copystat::SubmitStep::BatchFlush as u8, 7);
        }
        let sk = crate::copystat::take_submit_kern();
        let bf = sk.iter().find(|k| k.name == "batch_flush").expect("batch_flush kern");
        assert_eq!(bf.vp_calls, 1);
        assert_eq!(bf.vp_us, 120);
        assert_eq!(bf.gw_us, 45);
        assert_eq!(bf.faults, 7);

        let _ = crate::copystat::take_slow_flush();
        crate::copystat::note_slow_flush(crate::copystat::SlowFlush {
            us: 63_400,
            items: 12,
            span_bytes: 8 << 20,
            copied_bytes: 2 << 20,
            threads: 4,
            vp_calls: 15,
            gw_us: 3_200,
            faults: 40,
            top_addr: 0x1000,
            top_span: 4 << 20,
            top_copied: 1 << 20,
            top_us: 40_000,
        });
        let sf = crate::copystat::take_slow_flush();
        assert_eq!(sf.len(), 1);
        assert_eq!(sf[0].us, 63_400);
        assert_eq!(sf[0].threads, 4);
    }
}

/// (rx580) Bytes of buffers made so far by kind: upload, readback, shared
/// (system memory the GPU reads), for the video memory line.
pub(crate) static MADE_BYTES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
