//! Command queues. Submitted lists run on the host GPU and are waited for,
//! so fence signals complete at once.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUEUE, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const QUEUE_IIDS: [Iid; 4] = [
    guid(
        0x0ec870a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDesc {
    kind: u32,
    priority: i32,
    flags: u32,
    nodes: u32,
}

/// The title reads the list type right after the header.
#[repr(C)]
struct Queue {
    object: Object,
    kind: u32,
    desc: QueueDesc,
}
const _: () = assert!(std::mem::offset_of!(Queue, kind) == 0x10);

fn queue<'a>(this: This) -> &'a Queue {
    // SAFETY: called from queue methods only.
    unsafe { &*this.cast::<Queue>() }
}

pub(crate) extern "system" fn create(
    _: This,
    desc: *const QueueDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "command queue");
    let queue = Box::new(Queue {
        object: if crate::device::newer() {
            Object::new(&NEWER_FUNCTIONS)
        } else {
            Object::new(&FUNCTIONS)
        },
        kind: desc.kind,
        desc,
    });
    object::hand_out(QUEUE, queue, iid, &QUEUE_IIDS, out)
}

/// The console's queue description: an engine or pipe and a queue on it
/// in place of PC's priority and node mask.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDescX {
    kind: u32,
    flags: u32,
    engine_or_pipe: u32,
    queue: u32,
}

/// Device method `CreateCommandQueueX`. The host picks engines itself, so
/// the queue is created as on PC.
pub(crate) extern "system" fn create_x(
    this: This,
    desc: *const QueueDescX,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&x) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(desc = ?x, "console command queue");
    let desc = QueueDesc {
        kind: x.kind,
        priority: 0,
        flags: x.flags,
        nodes: 1,
    };
    create(this, &desc, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        QUEUE,
        iid,
        object::is(iid, &QUEUE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Queue>(this)
}

/// Queues the lists' host lists behind what the queue holds, and runs what
/// may run (`crate::hold`; decision 0007).
extern "system" fn execute(this: This, count: u32, lists: *const This) {
    if lists.is_null() {
        return;
    }
    #[cfg(windows)]
    if crate::host::host().is_some() {
        // SAFETY: the title passes `count` lists.
        let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
        {
            let mut held = held();
            let mut thin_batch: Vec<std::sync::Arc<crate::list::thin::Recording>> = Vec::new();
            for &l in lists {
                if let Some(recording) = crate::list::thin::take_submitted(l) {
                    thin_batch.push(recording);
                } else {
                    if !thin_batch.is_empty() {
                        held.push(this as usize, Item::Thin(std::mem::take(&mut thin_batch)));
                    }
                    for segment in crate::list::segments(l) {
                        let waits = segment.waits();
                        held.push(this as usize, Item::Segment(segment, waits));
                    }
                }
            }
            if !thin_batch.is_empty() {
                held.push(this as usize, Item::Thin(thin_batch));
            }
            account().submissions += 1;
        }
        crate::descriptor::note_submit_round();
        if lane_active() {
            wake_async(Why::Submission);
        } else {
            drain_async(Why::Submission);
            pump(&mut held(), Why::Submission);
        }
        return;
    }
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::warn!(count, "command lists submitted; no host GPU runs them");
    }
}

/// What ran held work: the title's submission, a queue's Signal or Wait, a
/// CPU fence call, PresentX, or our timer.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Why {
    Submission,
    Signal,
    Wait,
    Fence,
    Present,
    Timer,
}

#[cfg(windows)]
use crate::hold::Item;

#[cfg(windows)]
struct QueuedPresent {
    frame: u64,
    planes: Vec<(usize, std::sync::Arc<crate::resource::HostTexture>)>,
}

/// Every queue's held work.
#[cfg(windows)]
type Holding = crate::hold::Held<
    std::sync::Arc<crate::host::HostList>,
    QueuedPresent,
    Vec<std::sync::Arc<crate::list::thin::Recording>>,
>;

#[cfg(windows)]
static HELD: std::sync::Mutex<Holding> = std::sync::Mutex::new(crate::hold::Held::new());

#[cfg(windows)]
fn held() -> std::sync::MutexGuard<'static, Holding> {
    HELD.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether submissions run on a background worker thread so title CPU recording
/// overlaps host GPU execution (`VICTORY_ASYNC_SUBMIT=1` or live `async_submit=1`;
/// off by default).
#[cfg(windows)]
fn async_submit() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::async_submit()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var_os("VICTORY_ASYNC_SUBMIT").is_some_and(|v| v != "0")
        })
    }
}

/// Whether `PresentX` is queued onto the background submission lane with
/// `frames_most = 1` so Frame N+1 recording overlaps Frame N's GPU tail
/// (`VICTORY_PRESENT_QUEUE=1` or live `present_queue=1`; off by default).
#[cfg(windows)]
fn present_queue() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::present_queue()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var_os("VICTORY_PRESENT_QUEUE").is_some_and(|v| v != "0")
        })
    }
}

#[cfg(windows)]
fn lane_active() -> bool {
    async_submit() || present_queue() || crate::list::thin::on()
}

#[cfg(windows)]
struct AsyncState {
    wake: u64,
    done: u64,
    busy: bool,
    presents_queued: u32,
    drainers: u32,
    why: Why,
}

#[cfg(windows)]
static ASYNC_MU: std::sync::Mutex<AsyncState> = std::sync::Mutex::new(AsyncState {
    wake: 0,
    done: 0,
    busy: false,
    presents_queued: 0,
    drainers: 0,
    why: Why::Submission,
});
#[cfg(windows)]
static ASYNC_WAKE: std::sync::Condvar = std::sync::Condvar::new();
#[cfg(windows)]
static ASYNC_DONE: std::sync::Condvar = std::sync::Condvar::new();
#[cfg(windows)]
static ASYNC_STARTED: AtomicBool = AtomicBool::new(false);

/// Lock ordering: NEVER lock `ASYNC_MU` while holding `HELD`.
#[cfg(windows)]
fn ensure_async_worker() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("victory async submit".into())
            .spawn(async_worker_loop);
        ASYNC_STARTED.store(true, Ordering::Release);
    });
}

#[cfg(windows)]
fn async_is_busy() -> bool {
    if !ASYNC_STARTED.load(Ordering::Acquire) {
        return false;
    }
    let s = ASYNC_MU.lock().unwrap_or_else(|e| e.into_inner());
    s.busy || s.wake != s.done || s.presents_queued > 0
}

#[cfg(windows)]
fn wake_async(why: Why) {
    ensure_async_worker();
    let mut s = ASYNC_MU.lock().unwrap_or_else(|e| e.into_inner());
    s.wake += 1;
    s.why = why;
    ASYNC_WAKE.notify_one();
}

/// Called by `"victory land"` after a `one_flight` submission finishes its GPU
/// work, copy-back, bottom-of-pipe writes, and fence signals.
#[cfg(windows)]
pub(crate) fn on_flight_landed() {
    pump_held_if_free(Why::Fence);
}

/// Called by a `"victory-list-*"` worker thread when a thin command list
/// finishes translating (`CLOSE`), waking the async submission worker to unfold
/// and run it.
#[cfg(windows)]
pub(crate) fn on_thin_ready() {
    if ASYNC_STARTED.load(Ordering::Acquire) || lane_active() {
        wake_async(Why::Submission);
    }
}

/// Waits until the async worker has tested and executed all currently ready
/// items in `HELD` (no-op if the worker has never been started).
#[cfg(windows)]
fn drain_async(why: Why) {
    if !ASYNC_STARTED.load(Ordering::Acquire) {
        return;
    }
    let mut s = ASYNC_MU.lock().unwrap_or_else(|e| e.into_inner());
    s.drainers += 1;
    s.wake += 1;
    s.why = why;
    let target = s.wake;
    ASYNC_WAKE.notify_all();
    while s.busy || s.done < target {
        s = ASYNC_DONE.wait(s).unwrap_or_else(|e| e.into_inner());
    }
    s.drainers = s.drainers.saturating_sub(1);
}

#[cfg(windows)]
fn start_held_timer() {
    static TIMER: std::sync::Once = std::sync::Once::new();
    TIMER.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("victory held work".into())
            .spawn(|| loop {
                std::thread::sleep(std::time::Duration::from_millis(2));
                pump_held_if_free(Why::Timer);
            });
    });
}

#[cfg(windows)]
fn async_worker_loop() {
    loop {
        let (target, why) = {
            let mut s = ASYNC_MU.lock().unwrap_or_else(|e| e.into_inner());
            let mut waited_at: Option<std::time::Instant> = None;
            loop {
                if s.wake != s.done {
                    s.busy = true;
                    if let Some(t0) = waited_at {
                        #[cfg(feature = "diagnostics")]
                        {
                            let us = t0.elapsed().as_micros() as u64;
                            crate::copystat::note_async_idle(us, s.why as usize);
                            crate::host::timeline_event(
                                "idle_wait",
                                t0,
                                format!("wake={:?}", s.why),
                            );
                        }
                        #[cfg(not(feature = "diagnostics"))]
                        let _ = t0;
                    }
                    break (s.wake, s.why);
                }
                if waited_at.is_none() {
                    waited_at = Some(std::time::Instant::now());
                }
                s = ASYNC_WAKE.wait(s).unwrap_or_else(|e| e.into_inner());
            }
        };
        if let Some(host) = crate::host::host() {
            let read = read_value;
            let fence = |f: usize| crate::fence::value(f as This);
            loop {
                let step_start = std::time::Instant::now();
                let step = {
                    let mut h = held();
                    for (queue, waits) in h.force_older_than(VALVE) {
                        account().forced += 1;
                        tracing::warn!(
                            queue = kind(queue),
                            ?waits,
                            "held work runs without its waits after {VALVE:?} (safety valve)"
                        );
                    }
                    if crate::host::late_wait() && crate::host::late_flying() {
                        let pred_read = |addr: u64, bytes: u8| -> Option<u64> {
                            if let Some(v) = crate::host::late_predicted_value(addr, bytes) {
                                return Some(v);
                            }
                            read(addr, bytes)
                        };
                        h.take_ready(&pred_read, &fence, &|batch| batch.iter().all(|r| r.done()))
                    } else {
                        h.take_ready(&read, &fence, &|batch| batch.iter().all(|r| r.done()))
                    }
                };
                let check_elapsed = step_start.elapsed();
                match step {
                    crate::hold::ReadyStep::None => {
                        if crate::host::late_flying() {
                            let blocked = held().blocked(&read);
                            if !blocked.is_empty() {
                                let first_addr = blocked
                                    .iter()
                                    .flat_map(|(_, _, _, waits)| waits.iter())
                                    .next()
                                    .map_or(0, |w| w.address as usize);
                                host.settle_late_for_value(first_addr);
                                continue;
                            }
                        }
                        let draining = ASYNC_MU.lock().unwrap_or_else(|e| e.into_inner()).drainers > 0;
                        if draining
                            && let Some(pending) = held().first_pending_thin(
                                &|batch: &Vec<std::sync::Arc<crate::list::thin::Recording>>| {
                                    batch.iter().all(|r| r.done())
                                },
                            )
                        {
                            for r in &pending {
                                r.wait();
                            }
                            continue;
                        }
                        break;
                    }
                    crate::hold::ReadyStep::Thin {
                        queue: q,
                        thin,
                        unknown,
                    } => {
                        if unknown > 0 {
                            account().unknown += unknown;
                        }
                        let mut segs = Vec::new();
                        for rec in &thin {
                            segs.extend(crate::list::thin::take_segments(rec));
                        }
                        if !segs.is_empty() {
                            let mut h = held();
                            h.push_front(
                                q,
                                segs.into_iter().map(|s| {
                                    let waits = s.waits();
                                    Item::Segment(s, waits)
                                }),
                            );
                        }
                    }
                    crate::hold::ReadyStep::Piece {
                        segments,
                        waited,
                        unknown,
                        ..
                    } => {
                        let seg_count = segments.len() as u32;
                        if !waited.is_empty() {
                            crate::descriptor::note_wait_met_round();
                        }
                        #[cfg(feature = "diagnostics")]
                        crate::host::timeline_mark("piece", format!("segs={seg_count} waited={}", waited.len()));
                        host.execute_segments(segments, true);
                        let mut a = account();
                        a.pump += check_elapsed;
                        a.pieces += 1;
                        a.segments += seg_count;
                        a.unknown += unknown;
                        for (q, w) in waited {
                            a.released.push((kind(q), w, why));
                        }
                    }
                    crate::hold::ReadyStep::Signal {
                        fence: f,
                        value,
                        unknown,
                    } => {
                        if !host.attach_signal(f, value) {
                            crate::fence::set(f as This, value);
                            crate::fence::let_go(f as This);
                        }
                        if unknown > 0 {
                            account().unknown += unknown;
                        }
                    }
                    crate::hold::ReadyStep::Present { present, unknown } => {
                        if unknown > 0 {
                            account().unknown += unknown;
                        }
                        #[cfg(feature = "diagnostics")]
                        let t_pres = std::time::Instant::now();
                        host.settle_flight();
                        run_present(host, present.frame, &present.planes);
                        #[cfg(feature = "diagnostics")]
                        crate::host::timeline_on_present(present.frame, t_pres);
                        let mut s = ASYNC_MU.lock().unwrap_or_else(|e| e.into_inner());
                        s.presents_queued = s.presents_queued.saturating_sub(1);
                        ASYNC_DONE.notify_all();
                    }
                }
            }
            if !held().blocked(&read).is_empty() {
                start_held_timer();
            }
        }
        {
            let mut s = ASYNC_MU.lock().unwrap_or_else(|e| e.into_inner());
            s.done = target;
            if s.wake == s.done {
                s.busy = false;
                ASYNC_DONE.notify_all();
            }
        }
    }
}

/// Runs held work that may run now (`why` for the frame line).
pub(crate) fn pump_held(why: Why) {
    #[cfg(windows)]
    {
        if matches!(why, Why::Present) {
            drain_async(why);
            if let Some(host) = crate::host::host() {
                host.settle_flight();
            }
            if !lane_active() {
                pump(&mut held(), why);
            }
        } else if lane_active() {
            wake_async(why);
        } else {
            drain_async(why);
            pump(&mut held(), why);
        }
    }
    #[cfg(not(windows))]
    let _ = why;
}

/// The same unless another thread is at it (calls that poll: a fence's
/// value, our timer).
pub(crate) fn pump_held_if_free(why: Why) {
    #[cfg(windows)]
    {
        if lane_active() {
            wake_async(why);
        } else if !async_is_busy()
            && let Ok(mut held) = HELD.try_lock()
        {
            pump(&mut held, why);
        }
    }
    #[cfg(not(windows))]
    let _ = why;
}

/// How long a queue's head may wait before it runs anyway.
// shortcut: a safety valve against a wait nothing satisfies (a write we do
// not make), which would hold the title's fences until its 30 s watchdog
// ends the run; counted and logged, remove once runs show it never fires.
#[cfg(windows)]
const VALVE: std::time::Duration = std::time::Duration::from_secs(10);

#[cfg(windows)]
fn pump(held: &mut Holding, why: Why) {
    if held.is_empty() {
        return;
    }
    // Unfold any leftover thin items synchronously.
    while let Some((q, thin)) = held.pop_head_thin() {
        let mut segs = Vec::new();
        for rec in &thin {
            rec.wait();
            segs.extend(crate::list::thin::take_segments(rec));
        }
        if !segs.is_empty() {
            held.push_front(
                q,
                segs.into_iter().map(|s| {
                    let waits = s.waits();
                    Item::Segment(s, waits)
                }),
            );
        }
    }
    let Some(host) = crate::host::host() else { return };
    let read = read_value;
    for (queue, waits) in held.force_older_than(VALVE) {
        account().forced += 1;
        tracing::warn!(queue = kind(queue), ?waits, "held work runs without its waits after {VALVE:?} (safety valve)");
    }
    let fence = |f: usize| crate::fence::value(f as This);
    let started = std::time::Instant::now();
    let mut ran = std::time::Duration::ZERO;
    let mut run = |_: usize, segments: Vec<std::sync::Arc<crate::host::HostList>>| {
        let at = std::time::Instant::now();
        host.execute_segments(segments, true);
        ran += at.elapsed();
    };
    let mut signal = |f: usize, value: u64| {
        if !host.attach_signal(f, value) {
            crate::fence::set(f as This, value);
            crate::fence::let_go(f as This);
        }
    };
    let pumped = held.pump(&mut crate::hold::World {
        read: &read,
        fence: &fence,
        run: &mut run,
        signal: &mut signal,
    });
    if pumped.segments > 0 || pumped.unknown > 0 {
        let mut a = account();
        a.pump += started.elapsed().saturating_sub(ran);
        a.pieces += pumped.pieces;
        a.segments += pumped.segments;
        a.unknown += pumped.unknown;
        for (queue, waited) in pumped.waited {
            a.released.push((kind(queue), waited, why));
        }
    }
    // Once work stays held, a timer tests it every 2 ms: memory the title
    // writes from the CPU, or the valve, may let it go with no call of ours.
    if held.blocked(&read).is_empty() {
        return;
    }
    start_held_timer();
}

/// The value a wait tests (4 or 8 bytes), if the memory can be read.
#[cfg(windows)]
fn read_value(address: u64, bytes: u8) -> Option<u64> {
    let mut value = [0u8; 8];
    crate::host::read_into(address as *const u8, &mut value[..usize::from(bytes.min(8))]).then(|| u64::from_le_bytes(value))
}

/// A queue's type, for logs (0 graphics, 2 compute, 3 copy). Titles do not
/// release queues that hold work.
#[cfg(windows)]
fn kind(queue: usize) -> u32 {
    self::queue(queue as This).kind
}

/// What queues did with held work since the last presented frame.
#[cfg(windows)]
#[derive(Default)]
struct Account {
    submissions: u32,
    pieces: u32,
    segments: u32,
    /// Segments that waited: queue type, how long, what ran them.
    released: Vec<(u32, std::time::Duration, Why)>,
    unknown: u32,
    forced: u32,
    mappings: u32,
    /// Time in the pump outside host submissions.
    pump: std::time::Duration,
}

#[cfg(windows)]
fn account() -> std::sync::MutexGuard<'static, Account> {
    static ACCOUNT: std::sync::OnceLock<std::sync::Mutex<Account>> = std::sync::OnceLock::new();
    ACCOUNT.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
}

/// The frame line of held work: what waited, how long and what released it,
/// and what is still held at the present, with the waits that do not hold.
#[cfg(windows)]
fn account_frame(frame: u64) {
    let (cuts, early) = crate::list::take_cuts();
    let (fence_waits, fence_waited) = crate::fence::take_waited();
    let a = std::mem::take(&mut *account());
    let blocked = held().blocked(&read_value);
    if a.released.is_empty() && blocked.is_empty() && a.forced == 0 && a.unknown == 0 && a.mappings == 0 {
        return;
    }
    let longest = a.released.iter().map(|r| r.1).max().unwrap_or_default();
    let mut by = [0u32; 6];
    for r in &a.released {
        by[r.2 as usize] += 1;
    }
    tracing::info!(
        frame,
        submissions = a.submissions,
        pieces = a.pieces,
        segments = a.segments,
        cuts,
        early_resets = early,
        waited = a.released.len(),
        longest_ms = longest.as_secs_f64() * 1e3,
        pump_ms = a.pump.as_secs_f64() * 1e3,
        fence_waits,
        fence_wait_ms = fence_waited.as_secs_f64() * 1e3,
        "held work this frame (submissions; host submissions, segments; lists cut at waits; lists reset or released \
         while held, each keeping its own host list; segments that waited, released by \
         submission/signal/wait/fence/present/timer {by:?}; time in the pump outside host submissions; events the          title waited on for fence values and their summed waits); held at the present: {}",
        blocked.len()
    );
    tracing::debug!(
        frame,
        "held work released this frame (queue type, ms, by): {:?}",
        a.released.iter().map(|(k, d, w)| (k, d.as_secs_f64() * 1e3, w)).collect::<Vec<_>>()
    );
    for (queue, items, waited, unmet) in &blocked {
        let level_warn = blocked.len() > 1;
        let unmet: Vec<String> = unmet
            .iter()
            .map(|w| format!("{:#x} cmp {} {:#x} (is {:?})", w.address, w.comparison, w.reference, read_value(w.address, w.bytes)))
            .collect();
        if level_warn {
            tracing::warn!(frame, queue = kind(*queue), items, waited_ms = waited.as_millis(), ?unmet, "two or more queues hold work at the present");
        } else {
            tracing::info!(frame, queue = kind(*queue), items, waited_ms = waited.as_millis(), ?unmet, "a queue holds work at the present");
        }
    }
    if a.forced > 0 || a.unknown > 0 || a.mappings > 0 {
        tracing::warn!(
            frame,
            forced = a.forced,
            unknown = a.unknown,
            mappings = a.mappings,
            "held work: run without its waits (valve), waits with an unknown comparison (taken as holding), \
             page mappings done ahead of held work"
        );
    }
}

/// One plane of a `PresentX` call (`D3D12XBOX_PRESENT_PLANE_PARAMETERS`,
/// 0x48 bytes): frame token, resource array, view rects, color space,
/// extended descriptors, and plane flags.
#[repr(C)]
pub(crate) struct Plane {
    token: u64,
    count: u32,
    resources: *const This,
    _rest: [u64; 6],
}
const _: () = assert!(std::mem::size_of::<Plane>() == 0x48);
/// Submission tagged with the frame it belongs to `(count, lists, frame
/// token, flags)`; frames are paced elsewhere, so it runs as a plain one.
extern "system" fn execute_x(this: This, count: u32, lists: *const This, _token: u64, _flags: u32) {
    execute(this, count, lists);
}
/// Signal with sync settings for the top and bottom of the pipe; our
/// submissions are complete when they run, so it signals as Signal does.
extern "system" fn signal2_x(
    this: This,
    fence: This,
    value: u64,
    _bottom: *const u8,
    _top: *const u8,
) -> HRESULT {
    signal(this, fence, value)
}
/// Markers and events only matter to profilers.
extern "system" fn marker(_: This) {}
/// At once, or behind the work the queue holds (its fence, and the memory
/// the title reads it at, move only once that work has run).
extern "system" fn signal(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    if lane_active() {
        {
            let mut h = held();
            crate::fence::keep(fence);
            h.push(this as usize, Item::Signal(fence as usize, value));
        }
        wake_async(Why::Signal);
    } else {
        drain_async(Why::Signal);
        let mut held = held();
        if held.holds_work(this as usize) {
            crate::fence::keep(fence);
            held.push(this as usize, Item::Signal(fence as usize, value));
        } else if let Some(host) = crate::host::host() {
            crate::fence::keep(fence);
            if !host.attach_signal(fence as usize, value) {
                crate::fence::set(fence, value);
                crate::fence::let_go(fence);
            }
        } else {
            crate::fence::set(fence, value);
        }
        // Another queue may wait for this fence.
        pump(&mut held, Why::Signal);
    }
    #[cfg(not(windows))]
    {
        let _ = this;
        crate::fence::set(fence, value);
    }
    S_OK
}
/// The queue's later work waits until the fence reaches `value`.
///
/// shortcut: the fence is not kept alive while the queue waits for it;
/// Grand Theft Auto VI makes no queue wait for a fence.
extern "system" fn wait(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    if crate::host::host().is_some()
        && (crate::fence::value(fence) < value
            || async_is_busy()
            || crate::host::host().is_some_and(|h| h.has_flight()))
    {
        if lane_active() {
            {
                let mut h = held();
                h.push(this as usize, Item::FenceWait(fence as usize, value));
            }
            wake_async(Why::Wait);
        } else {
            drain_async(Why::Wait);
            if let Some(host) = crate::host::host() {
                host.settle_late_for_fence(fence as usize);
                host.settle_flight();
            }
            if crate::fence::value(fence) < value {
                let mut held = held();
                held.push(this as usize, Item::FenceWait(fence as usize, value));
                pump(&mut held, Why::Wait);
            }
        }
    }
    #[cfg(not(windows))]
    let _ = (this, value);
    S_OK
}
/// Ticks per second of GPU timestamps (see [`Written::GpuTimestamp`]).
extern "system" fn timestamp_frequency(_: This, out: *mut u64) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    unsafe { out.write(TIMESTAMP_FREQUENCY) };
    S_OK
}
const TIMESTAMP_FREQUENCY: u64 = 100_000_000;

/// What a list's bottom-of-pipe write stores when the list has run.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Written {
    Value(u64),
    /// The GPU clock: [`TIMESTAMP_FREQUENCY`] ticks per second since the
    /// process started (our GPU work is done on the CPU's timeline).
    GpuTimestamp,
    /// The CPU's performance counter.
    SystemTimestamp,
}

impl Written {
    /// Stores the low `bytes` (4 or 8) of the value at `at`.
    pub(crate) fn write(self, at: *mut u8, bytes: usize) {
        let value = match self {
            Written::Value(v) => v,
            Written::GpuTimestamp => {
                static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
                let elapsed = START.get_or_init(std::time::Instant::now).elapsed();
                (elapsed.as_nanos() / (1_000_000_000 / u128::from(TIMESTAMP_FREQUENCY))) as u64
            }
            Written::SystemTimestamp => system_timestamp(),
        };
        // SAFETY: the title names writable GPU memory (unified with ours).
        unsafe {
            if bytes == 4 {
                at.cast::<u32>().write_unaligned(value as u32);
            } else {
                at.cast::<u64>().write_unaligned(value);
            }
        }
    }
}

fn system_timestamp() -> u64 {
    #[cfg(windows)]
    {
        let mut count = 0;
        // SAFETY: a valid out pointer.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut count) };
        count as u64
    }
    #[cfg(not(windows))]
    0
}

/// Frames presented so far.
static FRAMES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn presented() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

#[cfg(windows)]
fn collect_present_planes(
    planes: u32,
    plane_parameters: *const Plane,
) -> Vec<(usize, std::sync::Arc<crate::resource::HostTexture>)> {
    if planes == 0 || plane_parameters.is_null() {
        return Vec::new();
    }
    // SAFETY: the title passes `planes` plane descriptions.
    let slice = unsafe { std::slice::from_raw_parts(plane_parameters, planes.min(8) as usize) };
    let mut out = Vec::with_capacity(slice.len());
    for plane in slice {
        if plane.count == 0 || plane.resources.is_null() {
            continue;
        }
        // SAFETY: the plane lists `count` resources.
        let resource = unsafe { *plane.resources };
        if let Some(copy) = crate::resource::host_copy(resource) {
            out.push((resource as usize, copy));
        }
    }
    out
}

#[cfg(windows)]
fn run_present(
    host: &crate::host::Host,
    frame: u64,
    planes: &[(usize, std::sync::Arc<crate::resource::HostTexture>)],
) {
    account_frame(frame);
    #[cfg(feature = "diagnostics")]
    crate::frame::presented();
    if frame.is_power_of_two() {
        let (draws, dispatches) = crate::list::take_counts();
        let (drawn, dispatched) = {
            static DRAWN: AtomicU64 = AtomicU64::new(0);
            static DISPATCHED: AtomicU64 = AtomicU64::new(0);
            let since = |last: &AtomicU64, now: u64| now - last.swap(now, Ordering::Relaxed);
            (
                since(&DRAWN, crate::draw::drawn()),
                since(&DISPATCHED, crate::draw::dispatched()),
            )
        };
        tracing::info!(
            frame,
            draws,
            drawn,
            dispatches,
            dispatched,
            "frame presented (since the last line: draws and dispatches, and those run on the host)"
        );
        if frame >= 256 {
            let (hits, misses) = crate::shader_cache::counts();
            tracing::info!(hits, misses, "shaders from the cache and translated so far");
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        crate::capture::presented(frame);
        if crate::capture::listed(frame) || crate::capture::has_targets() {
            crate::capture::dump_targets(frame);
        }
    }
    if !planes.is_empty() {
        let sources: Vec<(&_, u32)> = planes
            .iter()
            .map(|(_, copy)| (&copy.texture, copy.state.load(Ordering::Relaxed)))
            .collect();
        let shown = host.present(&sources, frame);
        #[cfg(feature = "diagnostics")]
        blinks(frame, planes[0].0 as This, sources[0].1, shown);
        #[cfg(not(feature = "diagnostics"))]
        let _ = shown;
    }
}

/// Shows the first plane's first resource in our window.
///
/// shortcut: one plane, no scaling or placement, the source expected in
/// the common state.
extern "system" fn present(
    this: This,
    planes: u32,
    plane_parameters: *const Plane,
    _parameters: *const u8,
) -> HRESULT {
    #[cfg(windows)]
    if let Some(host) = crate::host::host() {
        let captured = collect_present_planes(planes, plane_parameters);
        if present_queue() {
            ensure_async_worker();
            // `frames_most = 1`: wait only if the *previous* frame's PresentX
            // has not finished yet, letting Frame N+1 overlap Frame N's GPU tail.
            {
                let mut s = ASYNC_MU.lock().unwrap_or_else(|e| e.into_inner());
                while s.presents_queued >= 1 {
                    s = ASYNC_DONE.wait(s).unwrap_or_else(|e| e.into_inner());
                }
                s.presents_queued += 1;
            }
            let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
            {
                let mut h = held();
                h.push(
                    this as usize,
                    Item::Present(QueuedPresent {
                        frame,
                        planes: captured,
                    }),
                );
            }
            wake_async(Why::Present);
            return S_OK;
        }
        // Synchronous present: drain async worker, settle any flight, run present.
        pump_held(Why::Present);
        let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
        run_present(host, frame, &captured);
        return S_OK;
    }
    #[cfg(not(windows))]
    {
        let _ = (this, planes, plane_parameters);
        pump_held(Why::Present);
        let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
        #[cfg(feature = "diagnostics")]
        crate::frame::presented();
        if frame.is_power_of_two() {
            let (draws, dispatches) = crate::list::take_counts();
            tracing::info!(
                frame,
                draws,
                drawn = 0u64,
                dispatches,
                dispatched = 0u64,
                "frame presented (since the last line: draws and dispatches, and those run on the host)"
            );
        }
    }
    S_OK
}
/// Diagnostics: logs a presented frame that is black after one that was
/// not, with what was presented and how many draws ran since.
#[cfg(all(windows, feature = "diagnostics"))]
fn blinks(frame: u64, resource: This, state: u32, shown: Option<bool>) {
    static LAST: std::sync::Mutex<(bool, u64, u64)> = std::sync::Mutex::new((false, 0, 0));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let drawn = crate::draw::drawn();
    let black = shown.unwrap_or(false);
    let draws = crate::draw::take_frame();
    if black && !last.0 {
        last.2 += 1;
        tracing::warn!(
            frame,
            resource = ?resource,
            state = format_args!("{state:#x}"),
            draws = drawn - last.1,
            copied = shown.is_some(),
            black_frames = last.2,
            levels = ?crate::capture::recent_levels(),
            "a black frame after a frame that was not"
        );
        for d in draws {
            tracing::warn!("black frame {frame}: {d}");
        }
        AFTER.store(frame + 6, Ordering::Relaxed);
    }
    // Six frames on: the levels around it (a fade or a single drop).
    static AFTER: AtomicU64 = AtomicU64::new(0);
    if AFTER.load(Ordering::Relaxed) == frame {
        tracing::warn!(frame, levels = ?crate::capture::recent_levels(), "levels after the black frame");
    }
    *last = (black, drawn, last.2);
}

/// A run of destination pages: how they are mapped (0 pool pages from
/// `start` on, 1 pool page `start` each, 2 unmapped, 3 left as they are)
/// and how many.
#[repr(C)]
pub(crate) struct PageRange {
    kind: u32,
    start: u32,
    count: u32,
}

/// The ranges mapped from a destination address on.
#[repr(C)]
pub(crate) struct PageBatch {
    destination: u64,
    count: u32,
    ranges: *const PageRange,
}

/// Bytes per mapped page.
const PAGE: u64 = 64 << 10;

/// `CopyPageMappingsBatchX(count, batches, pool, pool pages, flags)`: maps
/// pages of a pool (memory the title mapped physical pages into) at the
/// batches' addresses. Grand Theft Auto VI streams textures into pool pages
/// and maps them into its tiled heap this way (title+0xf2c470, ranges of
/// one constant page or of unmapped pages). Done at once.
///
/// shortcut: done ahead of work the queue still holds (counted in the frame
/// line); queue it as an item like Signal if that count is not 0.
extern "system" fn copy_page_mappings(
    this: This,
    count: u32,
    batches: *const PageBatch,
    pool: u64,
    pool_pages: u32,
    _flags: u32,
) -> HRESULT {
    let Some(map) = crate::resource::page_mapper() else {
        return E_INVALIDARG;
    };
    if batches.is_null() && count > 0 {
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    if held().holds_work(this as usize) {
        account().mappings += 1;
    }
    #[cfg(not(windows))]
    let _ = this;
    let batches = (count > 0).then(|| {
        // SAFETY: the title passes `count` batches.
        unsafe { std::slice::from_raw_parts(batches, count as usize) }
    });
    let mut ok = true;
    for b in batches.into_iter().flatten() {
        if b.ranges.is_null() {
            continue;
        }
        // SAFETY: each batch holds `count` ranges.
        let ranges = unsafe { std::slice::from_raw_parts(b.ranges, b.count as usize) };
        let mut at = b.destination;
        for r in ranges {
            let len = u64::from(r.count) * PAGE;
            let inside = |pages: u32| r.start.checked_add(pages).is_some_and(|e| e <= pool_pages);
            let source = pool + u64::from(r.start) * PAGE;
            ok &= match r.kind {
                0 if inside(r.count) => map(at, source, len),
                1 if inside(1) => (0..u64::from(r.count)).all(|k| map(at + k * PAGE, source, PAGE)),
                2 => map(at, 0, len),
                3 => true,
                _ => false,
            };
            at += len;
        }
    }
    if !ok {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(pool = format_args!("{pool:#x}"), "a page mapping failed"));
    }
    S_OK
}

extern "system" fn desc(this: This, out: *mut QueueDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(queue(this).desc) };
    }
}

/// The queue methods by their slot in older titles' queues (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, queue 26 (12 as on PC,
/// then console ones).
const METHODS: [(usize, *const ()); 15] = [
    (0, query as *const ()),
    (2, release as *const ()),
    (7, object::parent_device as *const ()), // 0x38
    (10, execute as *const ()),              // 0x50
    (11, marker as *const ()),               // 0x58 set marker
    (12, marker as *const ()),               // 0x60 begin event
    (13, marker as *const ()),               // 0x68 end event
    (14, signal as *const ()),               // 0x70
    (15, wait as *const ()),                 // 0x78
    (16, timestamp_frequency as *const ()),  // 0x80
    (26, desc as *const ()),                 // 0xd0
    (29, copy_page_mappings as *const ()),   // 0xe8 page mapping batch
    (30, present as *const ()),              // 0xf0
    (33, execute_x as *const ()),            // 0x108
    (32, signal2_x as *const ()),            // 0x100
];

/// Newer titles' queues have two more methods before Signal, which moved
/// from 0x70 to 0x80: every slot from 0x70 on is two later (taken here as
/// starting exactly at 0x70, the methods before it kept in place).
/// Inferred from Grand Theft Auto VI's calls: Signal 0x80 `(fence,
/// value)`, timestamp frequency 0x90 (title+0x24841a6), suspend and resume
/// 0xb8/0xc0, PresentX 0x100, the frame-token submission 0x118 `(count,
/// lists, token, flags)` (title+0x24821dd).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 14 { slot + 2 } else { slot }
}

const fn queue_table(newer: bool) -> [*const (); 36] {
    let mut f = object::d3d12_object(object::missing_table::<QUEUE, 36>());
    let mut i = 0;
    while i < METHODS.len() {
        let (slot, method) = METHODS[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    f
}

static FUNCTIONS: Table<36> = Table(queue_table(false));
static NEWER_FUNCTIONS: Table<36> = Table(queue_table(true));

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    /// Where a queue's signal is: newer layouts have it two slots later.
    /// Another test may switch layouts while this one runs, so the queue's
    /// own table decides.
    fn signal_slot(q: This) -> usize {
        // SAFETY: one of our queues; its first field is the table.
        let table = unsafe { *q.cast::<*const *const ()>() };
        if table == NEWER_FUNCTIONS.0.as_ptr() {
            0x80
        } else {
            0x70
        }
    }

    #[test]
    fn queue_signals_complete_at_once() {
        let null = std::ptr::null();
        let desc = QueueDesc {
            kind: 0,
            priority: 0,
            flags: 0,
            nodes: 0,
        };
        let mut q = null;
        assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        // SAFETY: the title reads the type at +0x10.
        assert_eq!(unsafe { q.cast::<u8>().add(0x10).cast::<u32>().read() }, 0);
        let mut fence = null;
        let fence_iid = &crate::fence::FENCE_IIDS[0];
        assert_eq!(
            crate::fence::create(null, 0, 0, fence_iid, &mut fence),
            S_OK
        );
        let signal = slot::<extern "system" fn(This, This, u64) -> HRESULT>(q, signal_slot(q));
        assert_eq!(signal(q, fence, 7), S_OK);
        assert_eq!(
            slot::<extern "system" fn(This) -> u64>(fence, 0x40)(fence),
            7
        );
        assert_eq!(slot::<extern "system" fn(This) -> u32>(q, 0x10)(q), 0);
    }

    /// Grand Theft Auto VI's compute queue: `{COMPUTE, 0, pipe 1, queue 0}`.
    #[test]
    fn console_queues_are_created_as_on_pc() {
        let null = std::ptr::null();
        let desc = QueueDescX {
            kind: 2,
            flags: 0,
            engine_or_pipe: 1,
            queue: 0,
        };
        let mut q = null;
        assert_eq!(create_x(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        assert_eq!(queue(q).desc.kind, 2);
        let none = std::ptr::null();
        assert_eq!(create_x(null, none, &QUEUE_IIDS[0], &mut q), E_INVALIDARG);
    }

    #[test]
    fn newer_queues_have_their_methods_two_slots_later() {
        let (old, new) = (queue_table(false), queue_table(true));
        assert_eq!(old[10], new[10]); // submission stays at 0x50
        assert_eq!(old[14], new[16]); // signal 0x70 → 0x80
        assert_eq!(old[30], new[32]); // present 0xf0 → 0x100
        assert_eq!(new[35], execute_x as *const ()); // 0x118
    }

    #[test]
    fn timestamps_and_values_are_written() {
        let mut at = [0u64; 2];
        Written::Value(0x1_0000_0002).write(at.as_mut_ptr().cast(), 4);
        assert_eq!(at[0], 2);
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        let first = at[1];
        std::thread::sleep(std::time::Duration::from_millis(2));
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        assert!(at[1] > first);
    }
}
