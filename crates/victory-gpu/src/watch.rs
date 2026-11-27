//! Which title memory changed since a host copy took it (decision 0007,
//! "Copies of title memory" and "Change tracking"). Each host copy of title
//! memory (`crate::shadow`) and each texture's staging (`crate::texture`)
//! tracks its memory ([`Tracked`]): the 64 KiB pages it has not taken since
//! they last changed. Taking pages makes their blocks read-only (guards);
//! the first write to a guarded block faults into our vectored handler,
//! which gives write access back and marks the block changed in every copy
//! holding it. Writers that do not fault say so: our own and the kernel's
//! writes into title memory ([`writing`], before they write), and the
//! runtime mapping or unmapping memory ([`title_memory_remapped`]). So
//! bringing a copy up to date costs what changed since, not how much memory
//! it covers: no system call for memory nobody wrote.
//!
//! Only the runtime's GPU memory is tracked: its write-watched pools, its
//! physical-page views and their placeholders. Other memory a copy takes
//! (the C heap, where the kernel writes system call results into buffers a
//! guard would make fail) is copied whole every time.
//!
//! Blocks that cannot be made read-only (placeholders, nothing mapped)
//! read as zeros and count as taken: only a mapping changes them, which the
//! runtime reports.
//!
//! Physical pages may be mapped at several addresses (the title fills
//! pages through a pool view and maps them into its heaps), so a write at
//! one is a change at all of them: the runtime says where else memory is
//! mapped whenever it maps it ([`title_memory_aliased`]); taking a page
//! guards every address showing it, and a write at any of them marks the
//! trackers at all. (Asking the runtime at each take instead waited for
//! its lock, which the title's page mappings hold: 4 s per world frame.)
//! DirectStorage writing pages through views of the runtime's own reports
//! the addresses showing them as written.
//!
//! shortcut: a system call writing into a guarded block fails; the known
//! ones (file reads, DirectStorage) open their blocks first. Memory freed
//! and allocated again while a tracker holds it is not seen.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::{Bound, RangeBounds};
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

/// The unit tracked and copied: 64 KiB, the console's page. Finer units
/// made the checks of the world's big buffers cost more than the copies
/// they saved.
pub(crate) const PAGE: usize = 64 << 10;

/// A set of 64 KiB page numbers backed by atomic bit words in 4 GiB pieces
/// (main33 / avatarmanz Port 6): O(1) lookup, insert, remove and word-at-a-time
/// range scans. Taking `&self` lets concurrent fault handlers and refresh takes
/// under `GUARDS.read()` mutate disjoint pages while holding per-page claims.
struct Blocks(AtomicBits);

impl Blocks {
    /// 1024 words × 64 bits × 64 KiB = 4 GiB per piece.
    const WORDS: usize = 1 << 10;
    const IN_PIECE: usize = Blocks::WORDS * 64;

    const fn new() -> Blocks {
        Blocks(AtomicBits::new())
    }

    fn contains(&self, page: usize) -> bool {
        self.0.contains(page)
    }

    fn insert(&self, page: usize) -> bool {
        self.0.set_was(page) == Some(false)
    }

    fn remove(&self, page: usize) -> bool {
        self.0.clear_was(page)
    }

    fn range(&self, range: impl RangeBounds<usize>) -> impl Iterator<Item = usize> + '_ {
        let first = match range.start_bound() {
            Bound::Included(&first) => first,
            Bound::Excluded(&before) => before.saturating_add(1),
            Bound::Unbounded => 0,
        };
        let last = match range.end_bound() {
            Bound::Included(&last) => last.saturating_add(1),
            Bound::Excluded(&last) => last,
            Bound::Unbounded => usize::MAX,
        }
        .max(first);
        self.0.set_in(first, last)
    }
}

fn in_word(at: usize, from: usize, to: usize) -> u64 {
    let low = from.saturating_sub(at).min(64);
    let high = to.saturating_sub(at).min(64);
    if low >= high {
        0
    } else {
        (u64::MAX >> (64 - (high - low))) << low
    }
}

/// Lock-free atomic bitset of guarded 64 KiB pages (128 TiB user space in
/// lazily allocated 4 GiB pieces, never freed). Set BEFORE `VirtualProtect`
/// makes a page read-only, cleared AFTER `VirtualProtect` makes it read-write,
/// so a write fault on a page another thread just opened can return without
/// ever taking the `GUARDS` lock.
struct AtomicBits([AtomicPtr<AtomicPiece>; AtomicBits::PIECES]);
type AtomicPiece = [AtomicU64; Blocks::WORDS];

impl AtomicBits {
    /// 32,768 pieces × 4 GiB = 128 TiB.
    const PIECES: usize = 1 << 15;

    const fn new() -> AtomicBits {
        AtomicBits([const { AtomicPtr::new(std::ptr::null_mut()) }; AtomicBits::PIECES])
    }

    fn set(&self, page: usize) {
        let _ = self.set_was(page);
    }

    fn try_set(&self, page: usize) -> bool {
        self.set_was(page) == Some(false)
    }

    fn set_was(&self, page: usize) -> Option<bool> {
        let slot = self.0.get(page / Blocks::IN_PIECE)?;
        let mut ptr = slot.load(Ordering::Acquire);
        if ptr.is_null() {
            let made: Box<AtomicPiece> =
                Box::new([const { AtomicU64::new(0) }; Blocks::WORDS]);
            let raw = Box::into_raw(made);
            ptr = match slot.compare_exchange(
                std::ptr::null_mut(),
                raw,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => raw,
                Err(existing) => {
                    // SAFETY: just allocated above, not published.
                    drop(unsafe { Box::from_raw(raw) });
                    existing
                }
            };
        }
        let i = page % Blocks::IN_PIECE;
        let mask = 1u64 << (i % 64);
        // SAFETY: piece is live for the rest of the process.
        let prev = unsafe { (&*ptr)[i / 64].fetch_or(mask, Ordering::AcqRel) };
        Some(prev & mask != 0)
    }

    fn clear(&self, page: usize) {
        let _ = self.clear_was(page);
    }

    fn clear_was(&self, page: usize) -> bool {
        let Some(slot) = self.0.get(page / Blocks::IN_PIECE) else {
            return false;
        };
        let ptr = slot.load(Ordering::Acquire);
        if ptr.is_null() {
            return false;
        }
        let i = page % Blocks::IN_PIECE;
        let mask = 1u64 << (i % 64);
        // SAFETY: piece is live for the rest of the process.
        let prev = unsafe { (&*ptr)[i / 64].fetch_and(!mask, Ordering::AcqRel) };
        prev & mask != 0
    }

    fn clear_range(&self, first: usize, last: usize) {
        let limit = AtomicBits::PIECES * Blocks::IN_PIECE;
        let first = first.min(limit);
        let last = last.min(limit).max(first);
        let mut page = first;
        while page < last {
            let piece_idx = page / Blocks::IN_PIECE;
            let piece_end = ((piece_idx + 1) * Blocks::IN_PIECE).min(last);
            let ptr = self.0[piece_idx].load(Ordering::Acquire);
            if !ptr.is_null() {
                let base = piece_idx * Blocks::IN_PIECE;
                let from = page - base;
                let to = piece_end - base;
                for w in from / 64..to.div_ceil(64) {
                    let mask = in_word(w * 64, from, to);
                    if mask != 0 {
                        // SAFETY: piece is live for the rest of the process.
                        unsafe { (&*ptr)[w].fetch_and(!mask, Ordering::AcqRel) };
                    }
                }
            }
            page = piece_end;
        }
    }

    fn contains(&self, page: usize) -> bool {
        let Some(slot) = self.0.get(page / Blocks::IN_PIECE) else {
            return false;
        };
        let ptr = slot.load(Ordering::Acquire);
        if ptr.is_null() {
            return false;
        }
        let i = page % Blocks::IN_PIECE;
        // SAFETY: piece is live for the rest of the process.
        unsafe { ((&*ptr)[i / 64].load(Ordering::Acquire) >> (i % 64)) & 1 != 0 }
    }

    fn set_in(&self, first: usize, last: usize) -> impl Iterator<Item = usize> + '_ {
        let limit = AtomicBits::PIECES * Blocks::IN_PIECE;
        let first = first.min(limit);
        let last = last.min(limit).max(first);
        let mut word = first / 64;
        let end = last.div_ceil(64);
        let mut bits = 0u64;
        std::iter::from_fn(move || {
            loop {
                if bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    return Some((word - 1) * 64 + bit);
                }
                if word >= end {
                    return None;
                }
                let piece_idx = word / Blocks::WORDS;
                if piece_idx >= AtomicBits::PIECES {
                    return None;
                }
                let ptr = self.0[piece_idx].load(Ordering::Acquire);
                if ptr.is_null() {
                    word = (piece_idx + 1) * Blocks::WORDS;
                } else {
                    // SAFETY: piece is live for the rest of the process.
                    let raw = unsafe { (&*ptr)[word % Blocks::WORDS].load(Ordering::Acquire) };
                    bits = raw & in_word(word * 64, first, last);
                    word += 1;
                }
            }
        })
    }
}

static PROTECTED: AtomicBits = AtomicBits::new();
/// Per-page claim bits held while a thread under `GUARDS.read()` mutates a
/// page's protection (`VICTORY_PORT_GUARD=1`, after avatarmanz Port 6).
static BUSY: AtomicBits = AtomicBits::new();
/// Known uncommitted/placeholder hole pages (`VICTORY_WATCH_INTERVALS=1`,
/// after ka1 2fd92042 / victory-fork #1279), cleared on remap/writing/fault.
static HOLES: AtomicBits = AtomicBits::new();
/// Lock-free bitset of pages currently recorded in `Guards::opened` (`watch_fast=1`):
/// lets `rests_at` skip locking `g.opened` for the ~99% of pages not resting.
static RESTING: AtomicBits = AtomicBits::new();
/// Lock-free bitsets for adaptive hot-page rest (`hot_rest_ms > 0`):
/// a page that faults a second time (within a frame or across consecutive frames)
/// is promoted into `HOT_PAGES` and rested for `hot_rest_ms` instead of `guard_rest`.
static SEEN_FAULT: AtomicBits = AtomicBits::new();
static HOT_PAGES: AtomicBits = AtomicBits::new();
/// Pre-allocated pool of 64 KiB `Saved` buffers so `on_write` VEH avoids heap
/// allocations while holding `GUARDS.read()` (`watch_fast=1`).
static SAVE_POOL: Mutex<Vec<Box<[u8]>>> = Mutex::new(Vec::new());
const SAVE_POOL_MAX: usize = 256;
/// Diagnostics-only frame written-page tracking (outside `GUARDS`, so `frame_done`
/// never takes `GUARDS.write()`).
#[cfg(feature = "diagnostics")]
static WRITTEN_STATS: Mutex<(BTreeSet<usize>, BTreeSet<usize>)> =
    Mutex::new((BTreeSet::new(), BTreeSet::new()));

/// Task F watch-side counters:
/// 0: already-guarded fast-path pages, 1: resting bitset fast skips,
/// 2: already-guarded alias skips, 3: save pool hits,
/// 4: hot-rest kept pages, 5: batched land calls.
static TASKF_WATCH_STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const TF_ALREADY_GUARDED: usize = 0;
const TF_REST_FAST_SKIP: usize = 1;
const TF_ALIAS_SKIP: usize = 2;
const TF_SAVE_POOL_HIT: usize = 3;
const TF_HOT_KEPT: usize = 4;
const TF_BATCH_LAND: usize = 5;

#[cfg(feature = "diagnostics")]
pub(crate) fn take_taskf_watch_stats() -> [u64; 6] {
    std::array::from_fn(|i| TASKF_WATCH_STATS[i].swap(0, Ordering::Relaxed))
}

/// Task F: fast watch path (`VICTORY_WATCH_FAST`, live `watch_fast`, default OFF).
pub(crate) fn watch_fast() -> bool {
    #[cfg(test)]
    if let Some(v) = WATCH_FAST_IN_TEST.get() {
        return v;
    }
    #[cfg(feature = "diagnostics")]
    {
        crate::live::watch_fast()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_WATCH_FAST").is_some_and(|v| v == "1"))
    }
}

/// Task F: adaptive rest duration for hot pages written repeatedly
/// (`VICTORY_HOT_REST_MS`, live `hot_rest_ms`, default 0 = OFF).
pub(crate) fn hot_rest() -> Duration {
    #[cfg(test)]
    if let Some(v) = HOT_REST_IN_TEST.get() {
        return v;
    }
    #[cfg(feature = "diagnostics")]
    {
        Duration::from_millis(crate::live::hot_rest_ms())
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let ms = *MS.get_or_init(|| {
            std::env::var("VICTORY_HOT_REST_MS")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .filter(|&m| m <= 2_000)
                .unwrap_or(0)
        });
        Duration::from_millis(ms)
    }
}

fn take_save_buf() -> Box<[u8]> {
    if watch_fast()
        && let Ok(mut pool) = SAVE_POOL.try_lock()
        && let Some(buf) = pool.pop()
    {
        TASKF_WATCH_STATS[TF_SAVE_POOL_HIT].fetch_add(1, Ordering::Relaxed);
        return buf;
    }
    vec![0u8; PAGE].into_boxed_slice()
}

fn return_save_buf(buf: Box<[u8]>) {
    if buf.len() != PAGE || !watch_fast() {
        return;
    }
    if let Ok(mut pool) = SAVE_POOL.try_lock()
        && pool.len() < SAVE_POOL_MAX
    {
        pool.push(buf);
    }
}

/// Per-frame Group 1 counters:
/// 0: shared faults, 1: fault lock wait ns, 2: shared take chunks,
/// 3: claims missed, 4: claim spins, 5: interval protect calls,
/// 6: interval region queries, 7: interval holes skipped, 8: guard take/fault us.
static G1_STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
const G1_SHARED_FAULTS: usize = 0;
const G1_FAULT_WAIT_NS: usize = 1;
const G1_SHARED_TAKES: usize = 2;
const G1_CLAIMS_MISSED: usize = 3;
const G1_CLAIM_SPINS: usize = 4;
const G1_WI_PROTECTS: usize = 5;
const G1_WI_QUERIES: usize = 6;
const G1_WI_HOLES: usize = 7;
const G1_GUARD_US: usize = 8;

/// Renderer Port 6 (`VICTORY_PORT_GUARD`, live `port_guard`, default OFF):
/// `GUARDS` taken shared (`RwLock::read`) for write faults and refresh takes
/// with per-page atomic claims (`BUSY`), so faults and parallel refreshes do
/// not serialize on one mutex.
pub(crate) fn port_guard() -> bool {
    #[cfg(test)]
    if let Some(v) = PORT_GUARD_IN_TEST.get() {
        return v;
    }
    #[cfg(feature = "diagnostics")]
    {
        crate::live::port_guard()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_PORT_GUARD").is_some_and(|v| v == "1"))
    }
}

/// `VICTORY_WATCH_INTERVALS` (live `watch_intervals`, default OFF; after ka1
/// 2fd92042 / victory-fork #1279): larger run chunks, region-by-region
/// `VirtualQuery` fallback when a run hits a hole/boundary, and cached hole
/// pages skipped with zero Windows syscalls until remapped.
pub(crate) fn watch_intervals() -> bool {
    #[cfg(test)]
    if let Some(v) = WATCH_INTERVALS_IN_TEST.get() {
        return v;
    }
    #[cfg(feature = "diagnostics")]
    {
        crate::live::watch_intervals()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_WATCH_INTERVALS").is_some_and(|v| v == "1"))
    }
}

/// Per-frame Group 1 log line (emitted whenever either switch is active or
/// counted work since the last log).
#[cfg(feature = "diagnostics")]
pub(crate) fn log_guard_line(frames: f64) {
    let f = frames.max(1.0);
    let s: [u64; 9] = std::array::from_fn(|i| G1_STATS[i].swap(0, Ordering::Relaxed));
    let pg = port_guard();
    let wi = watch_intervals();
    if !pg && !wi && s.iter().all(|&v| v == 0) {
        return;
    }
    tracing::info!(
        "main33_g1_guard: port_guard={} (shared_faults={:.1}/f fault_wait={:.2}ms shared_takes={:.1}/f claims_missed={:.1}/f spins={:.0}/f) \
         watch_intervals={} (protects={:.0}/f queries={:.0}/f holes_skipped={:.0}/f) guard_time={:.2}ms exact_parent_pages={}",
        u8::from(pg),
        s[G1_SHARED_FAULTS] as f64 / f,
        s[G1_FAULT_WAIT_NS] as f64 / 1e6 / f,
        s[G1_SHARED_TAKES] as f64 / f,
        s[G1_CLAIMS_MISSED] as f64 / f,
        s[G1_CLAIM_SPINS] as f64 / f,
        u8::from(wi),
        s[G1_WI_PROTECTS] as f64 / f,
        s[G1_WI_QUERIES] as f64 / f,
        s[G1_WI_HOLES] as f64 / f,
        s[G1_GUARD_US] as f64 / 1e3 / f,
        u8::from(crate::live::exact_parent_pages()),
    );
}

/// Per-page claims in [`BUSY`], released on drop.
struct Claims {
    inline: [usize; 16],
    inline_len: usize,
    extra: Vec<usize>,
}

impl Claims {
    /// Acquires claims for `pages` (sorted, deduplicated) in ascending order.
    fn wait_for(pages: &[usize]) -> Claims {
        debug_assert!(pages.windows(2).all(|w| w[0] < w[1]));
        let mut spun = 0u64;
        for &page in pages {
            let mut tries = 0u32;
            while !BUSY.try_set(page) {
                tries += 1;
                spun += 1;
                if tries < 64 {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
        }
        if spun != 0 {
            G1_STATS[G1_CLAIM_SPINS].fetch_add(spun, Ordering::Relaxed);
        }
        let mut c = Claims::none();
        for &p in pages {
            c.push_claimed(p);
        }
        c
    }

    fn none() -> Claims {
        Claims {
            inline: [0; 16],
            inline_len: 0,
            extra: Vec::new(),
        }
    }

    fn push_claimed(&mut self, page: usize) {
        if self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = page;
            self.inline_len += 1;
        } else {
            self.extra.push(page);
        }
    }

    fn holds(&self, page: usize) -> bool {
        self.inline[..self.inline_len].contains(&page) || self.extra.contains(&page)
    }

    fn try_one(&mut self, page: usize) -> bool {
        if self.holds(page) {
            return true;
        }
        if BUSY.try_set(page) {
            self.push_claimed(page);
            true
        } else {
            G1_STATS[G1_CLAIMS_MISSED].fetch_add(1, Ordering::Relaxed);
            false
        }
    }
}

impl Drop for Claims {
    fn drop(&mut self) {
        for &page in &self.inline[..self.inline_len] {
            BUSY.clear(page);
        }
        for &page in &self.extra {
            BUSY.clear(page);
        }
    }
}

/// How long a page opened by a write fault rests before refreshes re-guard it
/// (`VICTORY_GUARD_REST`, live `guard_rest`, default 3000 us; `0` disables).
fn guard_rest() -> Duration {
    #[cfg(test)]
    {
        REST_IN_TEST.get()
    }
    #[cfg(not(test))]
    {
        #[cfg(feature = "diagnostics")]
        {
            Duration::from_micros(crate::live::guard_rest_us())
        }
        #[cfg(not(feature = "diagnostics"))]
        {
            static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
            let us = *US.get_or_init(|| match std::env::var("VICTORY_GUARD_REST").as_deref() {
                Ok("0" | "off" | "false") => 0,
                Ok(v) => v.trim().parse().ok().filter(|&u| u > 1).unwrap_or(3000),
                Err(_) => 3000,
            });
            Duration::from_micros(us)
        }
    }
}

#[cfg(test)]
thread_local! {
    static REST_IN_TEST: std::cell::Cell<Duration> = const { std::cell::Cell::new(Duration::ZERO) };
    static OPEN_ONE_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    static PORT_GUARD_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static WATCH_INTERVALS_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static WATCH_FAST_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static HOT_REST_IN_TEST: std::cell::Cell<Option<Duration>> = const { std::cell::Cell::new(None) };
}

/// Whether a write fault opens only the faulting view and leaves alias views
/// read-only while still marking their trackers dirty (`VICTORY_OPEN_ONE_VIEW`,
/// live `open_one_view`, default on).
fn open_one_view() -> bool {
    #[cfg(test)]
    {
        OPEN_ONE_IN_TEST.get()
    }
    #[cfg(not(test))]
    {
        #[cfg(feature = "diagnostics")]
        {
            crate::live::open_one_view()
        }
        #[cfg(not(feature = "diagnostics"))]
        {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ON.get_or_init(|| {
                std::env::var_os("VICTORY_OPEN_ONE_VIEW").is_none_or(|v| v != "0")
            })
        }
    }
}

/// The pages a tracker has not taken since they changed, what it saves of
/// pages it armed, its bit in [`DIRTY`] (none: always taken as dirty), and
/// whether it is a host buffer copy's (the only trackers [`retake`] marks).
struct Changed(Mutex<BTreeSet<usize>>, Mutex<Saved>, Option<u32>, bool);

/// A bit per tracker, set while it holds changed pages: set and cleared
/// under the tracker's lock, read without one ([`Tracked::clean`]). Dense,
/// so that a submission asking about every copy its heaps reach (~14,000)
/// reads a few KB instead of a cache line per copy.
static DIRTY: [AtomicU64; DIRTY_WORDS] = [const { AtomicU64::new(0) }; DIRTY_WORDS];
const DIRTY_WORDS: usize = 1 << 14;

/// Bits of [`DIRTY`] given back, and the first never handed out.
static FREE_BITS: Mutex<(Vec<u32>, u32)> = Mutex::new((Vec::new(), 0));

fn dirty_bit() -> Option<u32> {
    let mut free = FREE_BITS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(bit) = free.0.pop() {
        return Some(bit);
    }
    let bit = free.1;
    (bit < (DIRTY_WORDS * 64) as u32).then(|| {
        free.1 += 1;
        bit
    })
}

fn set_dirty(bit: Option<u32>, dirty: bool) {
    if let Some(bit) = bit {
        let (word, mask) = (&DIRTY[bit as usize / 64], 1u64 << (bit % 64));
        if dirty {
            word.fetch_or(mask, Ordering::Release);
        } else {
            word.fetch_and(!mask, Ordering::Release);
        }
    }
}

/// Whether the tracker with bit `bit` holds no changed page (see
/// [`Tracked::clean`]).
pub(crate) fn clean_bit(bit: Option<u32>) -> bool {
    bit.is_some_and(|bit| DIRTY[bit as usize / 64].load(Ordering::Acquire) & 1 << (bit % 64) == 0)
}

impl Drop for Changed {
    fn drop(&mut self) {
        if let Some(bit) = self.2 {
            set_dirty(Some(bit), false);
            FREE_BITS.lock().unwrap_or_else(|e| e.into_inner()).0.push(bit);
        }
    }
}

/// Pages (page numbers) whose bytes a tracker keeps when they are first
/// written after it took them, and those bytes: while shaders may be
/// writing its copy of them, what it held before (`crate::shadow`'s
/// copy-back of marked pages).
#[derive(Default)]
struct Saved {
    armed: BTreeSet<usize>,
    bytes: std::collections::HashMap<usize, Box<[u8]>>,
}

impl Changed {
    /// Page `page` was taken: what it saved of it is stale.
    fn taken(&self, page: usize) {
        if let Some(buf) = self.1.lock().unwrap_or_else(|e| e.into_inner()).bytes.remove(&page) {
            return_save_buf(buf);
        }
    }

    /// Page `page` is about to change for the first time since it was
    /// taken: its bytes now, if armed for it.
    fn save(&self, page: usize) {
        let mut saved = self.1.lock().unwrap_or_else(|e| e.into_inner());
        if !saved.armed.contains(&page) || saved.bytes.contains_key(&page) {
            return;
        }
        let mut bytes = take_save_buf();
        if crate::host::read_into((page * PAGE) as *const u8, &mut bytes) {
            saved.bytes.insert(page, bytes);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::SavedPages, 1);
        } else {
            return_save_buf(bytes);
        }
    }
}

/// Byte runs `[start, end)` in order.
pub(crate) type Runs = Vec<(usize, usize)>;

/// Title memory a host copy or texture staging takes: bytes `[start, end)`.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    changed: Arc<Changed>,
    /// Parts of the range on pages that are not the runtime's memory (in
    /// order): not tracked, copied whole at each use ([`Tracked::untracked`]).
    untracked: Vec<(usize, usize)>,
}

struct Guards {
    /// Blocks (pages) we made read-only (atomic bitset; mutable under shared
    /// lock when the caller holds the page's [`Claims`]).
    protected: Blocks,
    /// The trackers holding each page.
    holders: BTreeMap<usize, Vec<Arc<Changed>>>,
    /// Pages `[first, last)` of writes the guards do not see that are under
    /// way ([`Writing`]): not guarded until they end, or the write fails.
    busy: Vec<(usize, usize)>,
    /// Pages showing the same physical pages elsewhere, both ways, as the
    /// runtime told when it mapped them: a write at one marks the others,
    /// with no question to the runtime (whose lock its page mappings hold
    /// for long).
    alias_of: BTreeMap<usize, Vec<usize>>,
    /// Pages opened by a write fault and when, for [`guard_rest`]. Behind its
    /// own lock so shared fault handlers can update it concurrently.
    opened: Mutex<Option<HashMap<usize, Instant>>>,
    /// Tracked pages written this frame and the frame before (diagnostics).
    #[cfg(feature = "diagnostics")]
    written: Mutex<BTreeSet<usize>>,
    #[cfg(feature = "diagnostics")]
    written_before: BTreeSet<usize>,
}

impl Guards {
    fn is_busy(&self, page: usize) -> bool {
        self.busy.iter().any(|&(a, b)| (a..b).contains(&page))
    }

    fn effective_rest(page: usize, base_rest: Duration, hot: Duration) -> (Duration, bool) {
        if !hot.is_zero() && hot > base_rest && HOT_PAGES.contains(page) {
            (hot, true)
        } else {
            (base_rest, false)
        }
    }

    fn rests(&self, page: usize, rest: Duration) -> bool {
        self.rests_at(page, rest, hot_rest(), Instant::now(), watch_fast())
    }

    fn rests_at(&self, page: usize, rest: Duration, hot: Duration, now: Instant, fast: bool) -> bool {
        let (limit, is_hot) = Self::effective_rest(page, rest, hot);
        if limit.is_zero() {
            return false;
        }
        if fast && !RESTING.contains(page) {
            TASKF_WATCH_STATS[TF_REST_FAST_SKIP].fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let mut opened = self.opened.lock().unwrap_or_else(|e| e.into_inner());
        let still_resting = match opened.as_mut() {
            Some(m) => match m.get(&page) {
                Some(&at) => {
                    if now.saturating_duration_since(at) < limit {
                        true
                    } else {
                        if fast {
                            m.remove(&page);
                            RESTING.clear(page);
                        }
                        false
                    }
                }
                None => {
                    if fast {
                        RESTING.clear(page);
                    }
                    false
                }
            },
            None => {
                if fast {
                    RESTING.clear(page);
                }
                false
            }
        };
        if still_resting && is_hot {
            TASKF_WATCH_STATS[TF_HOT_KEPT].fetch_add(1, Ordering::Relaxed);
        }
        still_resting
    }

    fn alias_open(&self, page: usize, rest: Duration) -> bool {
        self.alias_open_at(page, rest, hot_rest(), Instant::now(), watch_fast())
    }

    fn alias_open_at(
        &self,
        page: usize,
        rest: Duration,
        hot: Duration,
        now: Instant,
        fast: bool,
    ) -> bool {
        self.alias_of.get(&page).is_some_and(|o| {
            o.iter()
                .any(|&a| self.is_busy(a) || self.rests_at(a, rest, hot, now, fast))
        })
    }

    fn note_opened(&self, page: usize) {
        const MANY: usize = 1 << 13;
        let hot_ms = hot_rest().as_millis();
        if hot_ms > 0 && !SEEN_FAULT.try_set(page) {
            HOT_PAGES.set(page);
        }
        let retain_ms = 50u128.max(hot_ms + 50);
        let now = Instant::now();
        let mut opened = self.opened.lock().unwrap_or_else(|e| e.into_inner());
        let map = opened.get_or_insert_with(HashMap::new);
        if map.len() >= MANY {
            map.retain(|&p, at| {
                let keep = now.saturating_duration_since(*at).as_millis() < retain_ms;
                if !keep {
                    RESTING.clear(p);
                }
                keep
            });
            if map.len() >= MANY {
                for &p in map.keys() {
                    RESTING.clear(p);
                }
                map.clear();
            }
        }
        map.insert(page, now);
        RESTING.set(page);
    }
}

static GUARDS: RwLock<Guards> = RwLock::new(Guards {
    protected: Blocks::new(),
    holders: BTreeMap::new(),
    busy: Vec::new(),
    alias_of: BTreeMap::new(),
    opened: Mutex::new(None),
    #[cfg(feature = "diagnostics")]
    written: Mutex::new(BTreeSet::new()),
    #[cfg(feature = "diagnostics")]
    written_before: BTreeSet::new(),
});

#[cfg(not(feature = "diagnostics"))]
fn guards() -> std::sync::RwLockWriteGuard<'static, Guards> {
    GUARDS.write().unwrap_or_else(|e| e.into_inner())
}

#[cfg(not(feature = "diagnostics"))]
fn guards_shared() -> std::sync::RwLockReadGuard<'static, Guards> {
    GUARDS.read().unwrap_or_else(|e| e.into_inner())
}

/// The guard lock (exclusive), timed while held by the line that took it
/// (diagnostics: [`held_times`]).
#[cfg(feature = "diagnostics")]
#[track_caller]
fn guards() -> Held {
    let line = std::panic::Location::caller().line();
    let t_wait = std::time::Instant::now();
    let guard = GUARDS.write().unwrap_or_else(|e| e.into_inner());
    crate::copystat::note_step_guard_wait(t_wait.elapsed().as_micros() as u64);
    Held(Some(guard), std::time::Instant::now(), line)
}

/// The guard lock (shared, for `VICTORY_PORT_GUARD=1`), timed while held.
#[cfg(feature = "diagnostics")]
#[track_caller]
fn guards_shared() -> HeldShared {
    let line = std::panic::Location::caller().line();
    let t_wait = std::time::Instant::now();
    let guard = GUARDS.read().unwrap_or_else(|e| e.into_inner());
    crate::copystat::note_step_guard_wait(t_wait.elapsed().as_micros() as u64);
    HeldShared(Some(guard), std::time::Instant::now(), line)
}

#[cfg(feature = "diagnostics")]
struct Held(Option<std::sync::RwLockWriteGuard<'static, Guards>>, std::time::Instant, u32);

#[cfg(feature = "diagnostics")]
impl std::ops::Deref for Held {
    type Target = Guards;
    fn deref(&self) -> &Guards {
        self.0.as_ref().expect("held until dropped")
    }
}

#[cfg(feature = "diagnostics")]
impl std::ops::DerefMut for Held {
    fn deref_mut(&mut self) -> &mut Guards {
        self.0.as_mut().expect("held until dropped")
    }
}

#[cfg(feature = "diagnostics")]
struct HeldShared(Option<std::sync::RwLockReadGuard<'static, Guards>>, std::time::Instant, u32);

#[cfg(feature = "diagnostics")]
impl std::ops::Deref for HeldShared {
    type Target = Guards;
    fn deref(&self) -> &Guards {
        self.0.as_ref().expect("held until dropped")
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for HeldShared {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        let us = self.1.elapsed().as_micros() as u64;
        drop(self.0.take());
        let line = u64::from(self.2);
        if let Some(slot) = HELD
            .iter()
            .find(|s| s[0].load(Relaxed) == line || s[0].compare_exchange(0, line, Relaxed, Relaxed).is_ok())
        {
            slot[1].fetch_add(us, Relaxed);
            slot[2].fetch_max(us, Relaxed);
        }
    }
}

/// Per line taking the guard lock: the line, microseconds held in all, the
/// longest hold (no allocation: the fault handler takes the lock).
#[cfg(feature = "diagnostics")]
static HELD: [[std::sync::atomic::AtomicU64; 3]; 16] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 16];

#[cfg(feature = "diagnostics")]
impl Drop for Held {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        let us = self.1.elapsed().as_micros() as u64;
        drop(self.0.take());
        let line = u64::from(self.2);
        if let Some(slot) = HELD
            .iter()
            .find(|s| s[0].load(Relaxed) == line || s[0].compare_exchange(0, line, Relaxed, Relaxed).is_ok())
        {
            slot[1].fetch_add(us, Relaxed);
            slot[2].fetch_max(us, Relaxed);
        }
    }
}

/// Since the last call, per line of this file taking the guard lock: (line,
/// milliseconds held, longest hold in milliseconds), most held first.
#[cfg(feature = "diagnostics")]
pub(crate) fn held_times() -> Vec<(u64, f64, f64)> {
    use std::sync::atomic::Ordering::Relaxed;
    let mut out: Vec<(u64, f64, f64)> = HELD
        .iter()
        .filter(|s| s[0].load(Relaxed) != 0)
        .map(|s| (s[0].load(Relaxed), s[1].swap(0, Relaxed) as f64 / 1e3, s[2].swap(0, Relaxed) as f64 / 1e3))
        .collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}

/// (page, other page) for the pages (page numbers) showing the same memory
/// as `pages` elsewhere.
fn aliases(g: &Guards, pages: &[usize]) -> Vec<(usize, usize)> {
    pages
        .iter()
        .flat_map(|&p| g.alias_of.get(&p).into_iter().flatten().map(move |&a| (p, a)))
        .collect()
}

/// Guards the other mappings of taken pages. Returns source pages whose alias
/// could not be claimed under shared-lock mode (its source page stays dirty).
fn guard_aliases(g: &Guards, pairs: &[(usize, usize)], rest: Duration, claims: Option<&mut Claims>) -> Vec<usize> {
    if pairs.is_empty() {
        return Vec::new();
    }
    let fast = watch_fast();
    let mut skipped_sources = Vec::new();
    let mut others = Vec::with_capacity(pairs.len());
    if let Some(claims) = claims {
        for &(src, alias) in pairs {
            // Under `watch_fast=1`, an alias already in `g.protected` needs no
            // `VirtualProtect`, and claiming `src` already serializes against
            // any `on_write` fault on `alias` (since `on_write` claims `[alias, ...alias_of[alias]]`).
            if fast && g.protected.contains(alias) {
                TASKF_WATCH_STATS[TF_ALIAS_SKIP].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            if claims.try_one(alias) {
                others.push(alias);
            } else {
                skipped_sources.push(src);
            }
        }
    } else {
        for &(_, alias) in pairs {
            if fast && g.protected.contains(alias) {
                TASKF_WATCH_STATS[TF_ALIAS_SKIP].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            others.push(alias);
        }
    }
    if others.is_empty() {
        return skipped_sources;
    }
    others.sort_unstable();
    others.dedup();
    protect(g, &others, rest);
    skipped_sources
}

/// Tracks `[start, start + len)` if it is the runtime's GPU memory (every
/// page changed at first); `None` for other memory, and with `views` false
/// for anything but its write-watched pools (physical-page views are
/// written through other views showing the same pages: the title fills
/// streamed textures and video planes through a pool view and maps the
/// pages into its tiled heap, where a guard sees none of it).
///
/// Only the pages of the range that are such memory are tracked; the rest is
/// never guarded and is copied whole at each use, as memory with no tracker.
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    track_as(start, len, views, false)
}

/// [`track`] for a host buffer copy: what shaders write lands in it, so a
/// [`retake`] of its memory marks it.
pub(crate) fn track_copy(start: usize, len: usize, views: bool) -> Option<Tracked> {
    track_as(start, len, views, true)
}

/// Fast path of [`track_copy`] when `[start, start + len)` is already known to
/// lie inside `parent` (itself created with `track_copy(..., true)`): reuses
/// `parent`'s classified runtime/untracked pages instead of calling kernel
/// `GetWriteWatch` / `VirtualQuery` syscalls per exact view copy.
pub(crate) fn track_copy_from_parent(
    start: usize,
    len: usize,
    parent: Option<&Tracked>,
) -> Option<Tracked> {
    if len == 0 {
        return None;
    }
    let parent = parent?;
    let end = start + len;
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let pages: Vec<usize> = if parent.untracked.is_empty() {
        (first..last).collect()
    } else {
        (first..last)
            .filter(|&p| {
                let pa = p * PAGE;
                let pb = (p + 1) * PAGE;
                !parent.untracked.iter().any(|&(ua, ub)| ua < pb && ub > pa)
            })
            .collect()
    };
    track_from_pages(start, end, pages, true)
}

fn track_as(start: usize, len: usize, views: bool, copy: bool) -> Option<Tracked> {
    if len == 0 {
        return None;
    }
    let end = start + len;
    let pages = runtime_pages(start, end, views);
    track_from_pages(start, end, pages, copy)
}

fn track_from_pages(start: usize, end: usize, pages: Vec<usize>, copy: bool) -> Option<Tracked> {
    if pages.is_empty() {
        return None;
    }
    install();
    // The rest of the range, as byte runs.
    let mut untracked: Vec<(usize, usize)> = Vec::new();
    let mut at = start;
    for &page in pages.iter().chain([&usize::MAX]) {
        let (a, b) = ((page.saturating_mul(PAGE)).max(start).min(end), (page.saturating_add(1).saturating_mul(PAGE)).min(end));
        if at < a {
            untracked.push((at, a));
        }
        at = at.max(b);
    }
    // A tracker with untracked parts is never clean: no bit.
    let bit = if untracked.is_empty() { dirty_bit() } else { None };
    set_dirty(bit, true);
    let changed = Arc::new(Changed(Mutex::new(pages.iter().copied().collect()), Mutex::default(), bit, copy));
    let mut g = guards();
    for &page in &pages {
        g.holders.entry(page).or_default().push(changed.clone());
    }
    drop(g);
    Some(Tracked {
        start,
        end,
        changed,
        untracked,
    })
}

/// The pages of `[start, end)` that are the runtime's GPU memory: a
/// write-watched pool, or (with `views`) anything but plain committed memory
/// and images (views, placeholders, nothing mapped yet). Decided for every
/// region the range covers, and a page touching any other memory is left
/// out: a range can run past its allocation (a 4 MiB window of memory
/// outside buffers, `crate::shadow`), and when the first page alone decided,
/// a window starting in free memory had the process heap's pages after it
/// guarded; the heap's own code then faulted while holding its lock, and the
/// guard handler waited for the guard lock, whose holder waited for the heap
/// lock (the crate's tests hung).
///
/// shortcut: memory free or reserved when the range is tracked counts as the
/// runtime's; another allocator committing it before the first take would
/// have it guarded.
fn runtime_pages(start: usize, end: usize, views: bool) -> Vec<usize> {
    use windows_sys::Win32::System::Memory::{
        GetWriteWatch, MEM_COMMIT, MEM_IMAGE, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    let watched = |at: usize, len: usize| {
        let (mut found, mut count, mut granularity) = (0usize, 1usize, 0u32);
        // SAFETY: room for one answer; no reset, so nothing changes.
        unsafe { GetWriteWatch(0, at as *const _, len, (&raw mut found).cast(), &mut count, &mut granularity) == 0 }
    };
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // One pool holds it all (the common case; asking `VirtualQuery` costs
    // milliseconds in the runtime's big pools).
    if watched(start & !(4096 - 1), end - (start & !(4096 - 1))) {
        return (first..last).collect();
    }
    let (mut runtime, mut other) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
    let mut at = start & !(4096 - 1);
    while at < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) } == 0 {
            break;
        }
        let next = (info.BaseAddress as usize + info.RegionSize).max(at + 1).min(end);
        let ours = watched(at, next - at)
            || views && info.Type != MEM_IMAGE && !(info.State == MEM_COMMIT && info.Type == MEM_PRIVATE);
        (if ours { &mut runtime } else { &mut other }).extend(at / PAGE..next.div_ceil(PAGE));
        at = next;
    }
    runtime.difference(&other).copied().collect()
}

impl Drop for Tracked {
    /// Pages no tracker holds any more get write access back, so that the
    /// guard set never names memory freed and allocated again; unless another
    /// mapping of the page is held: the guard here is that tracker's too (it
    /// was set when that tracker took its page), and with it opened a write
    /// here went unseen there.
    fn drop(&mut self) {
        let mut g = guards();
        let mut free = Vec::new();
        for page in self.start / PAGE..self.end.div_ceil(PAGE) {
            if let Some(holders) = g.holders.get_mut(&page) {
                holders.retain(|c| !Arc::ptr_eq(c, &self.changed));
                if holders.is_empty() {
                    g.holders.remove(&page);
                    free.push(page);
                }
            }
        }
        let mut to_open = Vec::new();
        for page in free {
            let watched_elsewhere = g.alias_of.get(&page).is_some_and(|o| o.iter().any(|p| g.holders.contains_key(p)));
            if !watched_elsewhere {
                to_open.push(page);
            }
        }
        open_pages(&mut g, &to_open);
    }
}

/// Gives write access back to guarded pages in `pages` (batched by contiguous
/// runs so `VirtualProtect` is called once per run instead of per page).
/// Returns how many guarded pages were opened.
fn open_pages(g: &Guards, pages: &[usize]) -> usize {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    // Stack fast path for small VEH fault slices (zero heap allocation).
    if pages.len() <= 8 {
        let mut stack = [0usize; 8];
        let mut count = 0usize;
        for &p in pages {
            if g.protected.remove(p) {
                stack[count] = p;
                count += 1;
            }
        }
        if count == 0 {
            return 0;
        }
        let guarded = &mut stack[..count];
        guarded.sort_unstable();
        let mut i = 0;
        while i < guarded.len() {
            let first = i;
            while i + 1 < guarded.len() && guarded[i + 1] == guarded[i] + 1 {
                i += 1;
            }
            let run = &guarded[first..=i];
            i += 1;
            let mut old = 0;
            #[cfg(feature = "diagnostics")]
            let t_vp = std::time::Instant::now();
            // SAFETY: blocks we made read-only (failing harmlessly if unmapped).
            let ok = unsafe {
                VirtualProtect(
                    (run[0] * PAGE) as *const _,
                    run.len() * PAGE,
                    PAGE_READWRITE,
                    &mut old,
                ) != 0
            };
            #[cfg(feature = "diagnostics")]
            crate::copystat::note_step_vp(t_vp.elapsed().as_micros() as u64);
            if !ok && run.len() > 1 {
                for &page in run {
                    #[cfg(feature = "diagnostics")]
                    let t_vp = std::time::Instant::now();
                    // SAFETY: as above, one page at a time on a split/unmapped run.
                    unsafe { VirtualProtect((page * PAGE) as *const _, PAGE, PAGE_READWRITE, &mut old) };
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::note_step_vp(t_vp.elapsed().as_micros() as u64);
                }
            }
        }
        for &page in guarded.iter() {
            PROTECTED.clear(page);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::OpenPages, count as u64);
        return count;
    }
    let mut guarded: Vec<usize> = pages
        .iter()
        .copied()
        .filter(|&p| g.protected.remove(p))
        .collect();
    if guarded.is_empty() {
        return 0;
    }
    guarded.sort_unstable();
    let count = guarded.len();
    let mut i = 0;
    while i < guarded.len() {
        let first = i;
        while i + 1 < guarded.len() && guarded[i + 1] == guarded[i] + 1 {
            i += 1;
        }
        let run = &guarded[first..=i];
        i += 1;
        let mut old = 0;
        #[cfg(feature = "diagnostics")]
        let t_vp = std::time::Instant::now();
        // SAFETY: blocks we made read-only (failing harmlessly if unmapped).
        let ok = unsafe {
            VirtualProtect(
                (run[0] * PAGE) as *const _,
                run.len() * PAGE,
                PAGE_READWRITE,
                &mut old,
            ) != 0
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::note_step_vp(t_vp.elapsed().as_micros() as u64);
        if !ok && run.len() > 1 {
            for &page in run {
                #[cfg(feature = "diagnostics")]
                let t_vp = std::time::Instant::now();
                // SAFETY: as above, one page at a time on a split/unmapped run.
                unsafe { VirtualProtect((page * PAGE) as *const _, PAGE, PAGE_READWRITE, &mut old) };
                #[cfg(feature = "diagnostics")]
                crate::copystat::note_step_vp(t_vp.elapsed().as_micros() as u64);
            }
        }
    }
    // Cleared AFTER VirtualProtect(PAGE_READWRITE) so a concurrent fault
    // observing `!PROTECTED.contains(page)` is guaranteed to find it writable.
    for &page in &guarded {
        PROTECTED.clear(page);
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::OpenPages, count as u64);
    count
}

impl Tracked {
    /// Takes the changed pages of `[from, to)`: guards them (writes from
    /// now on mark them again) and returns the byte ranges to copy, cut to
    /// `[from, to)`, in order. A page whose part in the tracked memory lies
    /// only partly in `[from, to)` is copied in part and stays changed.
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (copy, zero) = self.take_split(from, to);
        let mut runs: Vec<(usize, usize)> = copy.into_iter().chain(zero).collect();
        runs.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
        for (a, b) in runs {
            match merged.last_mut() {
                Some((_, end)) if *end == a => *end = b,
                _ => merged.push((a, b)),
            }
        }
        merged
    }

    /// [`Tracked::take`], the runs on pages with nothing mapped apart: they
    /// read as zeros, with no copy to try (each such page cost a dozen
    /// failing kernel reads, 7-30 ms a frame in run perf4).
    pub(crate) fn take_split(&self, from: usize, to: usize) -> (Runs, Runs) {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return (Vec::new(), Vec::new());
        }
        let pages: Vec<usize> = {
            #[cfg(feature = "diagnostics")]
            let waited = Timed(std::time::Instant::now(), crate::copystat::C::GuardWaitUs);
            let changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
            #[cfg(feature = "diagnostics")]
            drop(waited);
            changed.range(from / PAGE..to.div_ceil(PAGE)).copied().collect()
        };
        if pages.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let whole: Vec<usize> = pages
            .iter()
            .copied()
            .filter(|&p| (p * PAGE).max(self.start) >= from && ((p + 1) * PAGE).min(self.end) <= to)
            .collect();
        // Every address showing the same pages is guarded too. A write in
        // between marks them changed again; the copy, made after, has it.
        // Release `GUARDS` every chunk so faulting title threads do not stall
        // behind a large refresh's `VirtualProtect` sequence.
        let rest = guard_rest();
        let hot = hot_rest();
        let pg = port_guard();
        let wi = watch_intervals();
        let wf = watch_fast();
        let chunk_size = if wf && pg {
            // Smaller chunks under `watch_fast` keep `GUARDS.read()` and per-page
            // `BUSY` claims short so faulting title threads and streaming writes
            // never pile up behind a 512-page `VirtualProtect` sweep.
            64
        } else if wi {
            if pg { 512 } else { 256 }
        } else {
            16
        };
        let mut unmapped = Vec::new();
        let t_guard = Instant::now();
        for chunk in whole.chunks(chunk_size) {
            if pg {
                #[cfg(feature = "diagnostics")]
                let waited = Timed(std::time::Instant::now(), crate::copystat::C::GuardWaitUs);
                let g = guards_shared();
                #[cfg(feature = "diagnostics")]
                drop(waited);
                G1_STATS[G1_SHARED_TAKES].fetch_add(1, Ordering::Relaxed);
                let now = Instant::now();
                let mut claims = Claims::none();
                let protected = if wf {
                    // Fast path: pages already `g.protected` whose aliases are also
                    // already `g.protected` need no `VirtualProtect` or `guard_aliases`.
                    let mut done = Vec::with_capacity(chunk.len());
                    let mut need = Vec::new();
                    for &p in chunk {
                        if g.is_busy(p)
                            || g.rests_at(p, rest, hot, now, true)
                            || g.alias_open_at(p, rest, hot, now, true)
                        {
                            continue;
                        }
                        if g.protected.contains(p)
                            && g.alias_of
                                .get(&p)
                                .is_none_or(|o| o.iter().all(|&a| g.protected.contains(a)))
                        {
                            if claims.try_one(p) {
                                // Re-verify under `BUSY[p]` that no fault opened `p` or an alias
                                // right before we claimed `p`.
                                if g.protected.contains(p)
                                    && g.alias_of
                                        .get(&p)
                                        .is_none_or(|o| o.iter().all(|&a| g.protected.contains(a)))
                                {
                                    done.push(p);
                                    TASKF_WATCH_STATS[TF_ALREADY_GUARDED]
                                        .fetch_add(1, Ordering::Relaxed);
                                    continue;
                                }
                                need.push(p);
                            }
                        } else {
                            need.push(p);
                        }
                    }
                    if !need.is_empty() {
                        #[cfg(feature = "diagnostics")]
                        let asked = Timed(std::time::Instant::now(), crate::copystat::C::AliasUs);
                        let others = aliases(&g, &need);
                        let skipped_src = guard_aliases(&g, &others, rest, Some(&mut claims));
                        #[cfg(feature = "diagnostics")]
                        drop(asked);
                        let eligible: Vec<usize> = need
                            .into_iter()
                            .filter(|&p| !skipped_src.contains(&p) && claims.try_one(p))
                            .collect();
                        done.extend(protect_noting_at(&g, &eligible, rest, hot, now, true, &mut unmapped));
                    }
                    done
                } else {
                    #[cfg(feature = "diagnostics")]
                    let asked = Timed(std::time::Instant::now(), crate::copystat::C::AliasUs);
                    let others = aliases(&g, chunk);
                    let skipped_src = guard_aliases(&g, &others, rest, Some(&mut claims));
                    #[cfg(feature = "diagnostics")]
                    drop(asked);
                    let eligible: Vec<usize> = chunk
                        .iter()
                        .copied()
                        .filter(|&p| {
                            !g.is_busy(p)
                                && !g.rests_at(p, rest, hot, now, false)
                                && !g.alias_open_at(p, rest, hot, now, false)
                                && !skipped_src.contains(&p)
                                && claims.try_one(p)
                        })
                        .collect();
                    protect_noting_at(&g, &eligible, rest, hot, now, false, &mut unmapped)
                };
                if !protected.is_empty() {
                    let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                    for page in protected {
                        changed.remove(&page);
                        self.changed.taken(page);
                    }
                    set_dirty(self.changed.2, !changed.is_empty());
                }
            } else {
                #[cfg(feature = "diagnostics")]
                let waited = Timed(std::time::Instant::now(), crate::copystat::C::GuardWaitUs);
                let g = guards();
                let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                #[cfg(feature = "diagnostics")]
                drop(waited);
                let now = Instant::now();
                #[cfg(feature = "diagnostics")]
                let asked = Timed(std::time::Instant::now(), crate::copystat::C::AliasUs);
                let others = aliases(&g, chunk);
                let _ = guard_aliases(&g, &others, rest, None);
                #[cfg(feature = "diagnostics")]
                drop(asked);
                let eligible: Vec<usize> = chunk
                    .iter()
                    .copied()
                    .filter(|&p| {
                        !g.is_busy(p)
                            && !g.rests_at(p, rest, hot, now, wf)
                            && !g.alias_open_at(p, rest, hot, now, wf)
                    })
                    .collect();
                for page in protect_noting_at(&g, &eligible, rest, hot, now, wf, &mut unmapped) {
                    changed.remove(&page);
                    self.changed.taken(page);
                }
                set_dirty(self.changed.2, !changed.is_empty());
            }
        }
        G1_STATS[G1_GUARD_US].fetch_add(t_guard.elapsed().as_micros() as u64, Ordering::Relaxed);
        let (mut copy, mut zero): (Runs, Runs) = (Vec::new(), Vec::new());
        for p in pages {
            let (a, b) = ((p * PAGE).max(from), ((p + 1) * PAGE).min(to));
            let runs = if unmapped.contains(&p) { &mut zero } else { &mut copy };
            match runs.last_mut() {
                Some((_, end)) if *end == a => *end = b,
                _ => runs.push((a, b)),
            }
        }
        (copy, zero)
    }

    /// Whether page `page` (a page number) changed since it was taken.
    pub(crate) fn changed(&self, page: usize) -> bool {
        self.changed
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&page)
    }

    /// Whether any tracked page in byte range `[from, to)` changed since it was
    /// taken (or any part of `[from, to)` is untracked). Used by `late_wait` to
    /// decide if refreshing a range overlapping an in-flight shader write must
    /// settle first.
    pub(crate) fn has_dirty_in(&self, from: usize, to: usize) -> bool {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return false;
        }
        if self.untracked.iter().any(|&(a, b)| a < to && from < b) {
            return true;
        }
        if self.clean() {
            return false;
        }
        self.changed
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .range(from / PAGE..to.div_ceil(PAGE))
            .next()
            .is_some()
    }

    /// The caller made pages (page numbers) of its copy equal to title
    /// memory itself (what shaders wrote went back): taken and guarded.
    pub(crate) fn taken(&self, pages: &[usize]) {
        if pages.is_empty() {
            return;
        }
        let rest = guard_rest();
        if port_guard() {
            let g = guards_shared();
            let mut claims = Claims::none();
            let others = aliases(&g, pages);
            let skipped_src = guard_aliases(&g, &others, rest, Some(&mut claims));
            let eligible: Vec<usize> = pages
                .iter()
                .copied()
                .filter(|&p| {
                    !g.is_busy(p)
                        && !g.rests(p, rest)
                        && !g.alias_open(p, rest)
                        && !skipped_src.contains(&p)
                        && claims.try_one(p)
                })
                .collect();
            let protected = protect(&g, &eligible, rest);
            if !protected.is_empty() {
                let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                for page in protected {
                    changed.remove(&page);
                    self.changed.taken(page);
                }
                set_dirty(self.changed.2, !changed.is_empty());
            }
            return;
        }
        let g = guards();
        let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
        let others = aliases(&g, pages);
        let _ = guard_aliases(&g, &others, rest, None);
        let eligible: Vec<usize> = pages
            .iter()
            .copied()
            .filter(|&p| !g.is_busy(p) && !g.rests(p, rest) && !g.alias_open(p, rest))
            .collect();
        for page in protect(&g, &eligible, rest) {
            changed.remove(&page);
            self.changed.taken(page);
        }
        set_dirty(self.changed.2, !changed.is_empty());
    }

    /// Whether no page changed since it was taken: then [`Tracked::take`]
    /// finds nothing, and asking costs no lock. A write racing this answer
    /// is found by the next asking, as one racing a take.
    pub(crate) fn clean(&self) -> bool {
        clean_bit(self.changed.2)
    }

    /// The tracker's bit for [`clean_bit`], for callers that ask about
    /// many trackers at once without touching each (none: never clean).
    pub(crate) fn bit(&self) -> Option<u32> {
        self.changed.2
    }

    /// The parts of `[from, to)` that are not tracked (see
    /// [`Tracked::untracked`] field): to be copied whole at each use.
    pub(crate) fn untracked(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        self.untracked
            .iter()
            .map(|&(a, b)| (a.max(from), b.min(to)))
            .filter(|&(a, b)| a < b)
            .collect()
    }

    /// Shaders may write the copy's bytes `[from, to)` until [`Tracked::disarm`]:
    /// pages there written next after they were taken have their bytes kept
    /// first ([`Tracked::saved`]).
    pub(crate) fn arm(&self, from: usize, to: usize) {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from < to {
            self.changed.1.lock().unwrap_or_else(|e| e.into_inner()).armed.extend(from / PAGE..to.div_ceil(PAGE));
        }
    }

    /// Page `page` (a page number) needs no saving any more: its copy-back
    /// is under way.
    pub(crate) fn unarm(&self, page: usize) {
        self.changed.1.lock().unwrap_or_else(|e| e.into_inner()).armed.remove(&page);
    }

    /// No shader writes the copy any more: nothing is armed or kept.
    pub(crate) fn disarm(&self) {
        let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
        saved.armed.clear();
        for (_, buf) in saved.bytes.drain() {
            return_save_buf(buf);
        }
    }

    /// The bytes page `page` (a page number) held when it was first written
    /// since it was taken, if it was armed then (and so changed).
    pub(crate) fn saved(&self, page: usize) -> Option<Box<[u8]>> {
        self.changed.1.lock().unwrap_or_else(|e| e.into_inner()).bytes.remove(&page)
    }

    /// Recycles a saved page buffer returned by [`Tracked::saved`].
    pub(crate) fn recycle_saved(buf: Box<[u8]>) {
        return_save_buf(buf);
    }
}

/// Makes `pages` read-only where not already (in runs), and returns those
/// now guarded or with nothing mapped (taken either way); a page that is
/// mapped but cannot be guarded (or is resting/busy) is left out (it stays
/// changed).
fn protect(g: &Guards, pages: &[usize], rest: Duration) -> Vec<usize> {
    protect_noting_at(g, pages, rest, hot_rest(), Instant::now(), watch_fast(), &mut Vec::new())
}

/// [`protect`], also listing in `unmapped` the pages taken because nothing
/// is mapped there. With `VICTORY_WATCH_INTERVALS=1`, skips cached placeholder
/// holes with zero syscalls and falls back region-by-region via `VirtualQuery`
/// instead of page-by-page when a run hits a hole or region boundary.
fn protect_noting_at(
    g: &Guards,
    pages: &[usize],
    rest: Duration,
    hot: Duration,
    now: Instant,
    fast: bool,
    unmapped_pages: &mut Vec<usize>,
) -> Vec<usize> {
    #[cfg(feature = "diagnostics")]
    let counted = |calls: u64, pages: u64| {
        crate::copystat::add(crate::copystat::C::ProtectCalls, calls);
        crate::copystat::add(crate::copystat::C::ProtectPages, pages);
    };
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualProtect, VirtualQuery,
    };
    #[cfg(feature = "diagnostics")]
    let _timed = Timed(std::time::Instant::now(), crate::copystat::C::ProtectUs);
    let wi = watch_intervals();
    let set = |from: usize, to: usize| {
        if wi {
            G1_STATS[G1_WI_PROTECTS].fetch_add(1, Ordering::Relaxed);
        }
        let mut old = 0;
        #[cfg(feature = "diagnostics")]
        let t_vp = std::time::Instant::now();
        // SAFETY: title memory; only its protection changes.
        let ok = unsafe { VirtualProtect((from * PAGE) as *const _, (to - from) * PAGE, PAGE_READONLY, &mut old) != 0 };
        #[cfg(feature = "diagnostics")]
        crate::copystat::note_step_vp(t_vp.elapsed().as_micros() as u64);
        ok
    };
    let query_region = |at: usize| -> Option<MEMORY_BASIC_INFORMATION> {
        if wi {
            G1_STATS[G1_WI_QUERIES].fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        (n != 0).then_some(info)
    };
    let unmapped = |page: usize| {
        query_region(page * PAGE).is_none_or(|info| info.State != MEM_COMMIT)
    };
    let mut taken = Vec::with_capacity(pages.len());
    let pages: Vec<usize> = pages
        .iter()
        .copied()
        .filter(|&p| !g.is_busy(p) && !g.rests_at(p, rest, hot, now, fast))
        .collect();
    let mut i = 0;
    while i < pages.len() {
        if g.protected.contains(pages[i]) {
            taken.push(pages[i]);
            i += 1;
            continue;
        }
        if wi && HOLES.contains(pages[i]) {
            taken.push(pages[i]);
            unmapped_pages.push(pages[i]);
            G1_STATS[G1_WI_HOLES].fetch_add(1, Ordering::Relaxed);
            i += 1;
            continue;
        }
        // A run of consecutive pages not guarded (and not cached holes) yet.
        let first = i;
        while i + 1 < pages.len()
            && pages[i + 1] == pages[i] + 1
            && !g.protected.contains(pages[i + 1])
            && !(wi && HOLES.contains(pages[i + 1]))
        {
            i += 1;
        }
        let run = &pages[first..=i];
        i += 1;
        // Set `PROTECTED` BEFORE `VirtualProtect(PAGE_READONLY)` so any
        // concurrent fault handler will not skip the lock on the fast path.
        for &page in run {
            PROTECTED.set(page);
        }
        #[cfg(feature = "diagnostics")]
        counted(1, run.len() as u64);
        if set(run[0], run[run.len() - 1] + 1) {
            for &page in run {
                g.protected.insert(page);
                taken.push(page);
            }
            continue;
        }
        if wi && run.len() > 1 {
            // Region-by-region fallback (ka1 2fd92042 / victory-fork #1279):
            // one VirtualProtect per committed region, zero failing calls on
            // uncommitted/free holes, and cache holes in `HOLES`.
            let run_end = run[run.len() - 1] + 1;
            let mut cur = run[0];
            while cur < run_end {
                let Some(info) = query_region(cur * PAGE) else {
                    PROTECTED.clear(cur);
                    HOLES.set(cur);
                    taken.push(cur);
                    unmapped_pages.push(cur);
                    cur += 1;
                    continue;
                };
                let region_end_addr = (info.BaseAddress as usize).saturating_add(info.RegionSize);
                let sub_end = (region_end_addr / PAGE).max(cur + 1).min(run_end);
                if info.State != MEM_COMMIT {
                    for page in cur..sub_end {
                        PROTECTED.clear(page);
                        HOLES.set(page);
                        taken.push(page);
                        unmapped_pages.push(page);
                    }
                } else {
                    #[cfg(feature = "diagnostics")]
                    counted(1, (sub_end - cur) as u64);
                    if set(cur, sub_end) {
                        for page in cur..sub_end {
                            g.protected.insert(page);
                            taken.push(page);
                        }
                    } else {
                        for page in cur..sub_end {
                            if set(page, page + 1) {
                                g.protected.insert(page);
                                taken.push(page);
                            } else {
                                PROTECTED.clear(page);
                                if unmapped(page) {
                                    HOLES.set(page);
                                    taken.push(page);
                                    unmapped_pages.push(page);
                                }
                            }
                        }
                    }
                }
                cur = sub_end;
            }
            continue;
        }
        for &page in run {
            if set(page, page + 1) {
                g.protected.insert(page);
                taken.push(page);
            } else {
                PROTECTED.clear(page);
                if unmapped(page) {
                    if wi {
                        HOLES.set(page);
                    }
                    taken.push(page);
                    unmapped_pages.push(page);
                }
            }
        }
    }
    taken
}

/// Pages `[first, last)` changed, and so the pages showing the same memory
/// elsewhere: gives write access back where we guarded them and marks them
/// in every tracker holding them. With `one_view` and [`open_one_view`],
/// alias views stay read-only while their trackers are still marked dirty.
/// True if one of `[first, last)` was guarded.
fn changed(g: &Guards, first: usize, last: usize, save: bool, one_view: bool) -> bool {
    let guarded = changed_here(g, first, last, save, true);
    let others: Vec<usize> = g.alias_of.range(first..last).flat_map(|(_, o)| o.iter().copied()).collect();
    #[cfg(feature = "diagnostics")]
    {
        let held = others.iter().filter(|p| g.holders.contains_key(p)).count();
        crate::copystat::add(crate::copystat::C::AliasMarks, held as u64);
    }
    let open_aliases = !(one_view && open_one_view());
    for page in others {
        changed_here(g, page, page + 1, save, open_aliases);
    }
    guarded
}

/// [`changed`] of `[first, last)` alone. With `save`, before the write
/// lands: trackers armed for a page they had taken keep its bytes.
fn changed_here(g: &Guards, first: usize, last: usize, save: bool, do_open: bool) -> bool {
    let opened = if do_open {
        let guarded: Vec<usize> = g.protected.range(first..last).collect();
        open_pages(g, &guarded)
    } else {
        0
    };
    for (&page, holders) in g.holders.range(first..last) {
        for c in holders {
            let first_write = {
                let mut set = c.0.lock().unwrap_or_else(|e| e.into_inner());
                set_dirty(c.2, true);
                set.insert(page)
            };
            if first_write && save {
                c.save(page);
            }
        }
        #[cfg(feature = "diagnostics")]
        if watch_fast() {
            WRITTEN_STATS.lock().unwrap_or_else(|e| e.into_inner()).0.insert(page);
        } else {
            g.written.lock().unwrap_or_else(|e| e.into_inner()).insert(page);
        }
    }
    opened != 0
}

/// At each presented frame (diagnostics): counts the tracked pages written
/// in it, and those written the frame before too.
#[cfg(feature = "diagnostics")]
pub(crate) fn frame_done() {
    if watch_fast() {
        let mut stats = WRITTEN_STATS.lock().unwrap_or_else(|e| e.into_inner());
        let written = std::mem::take(&mut stats.0);
        let again = written.intersection(&stats.1).count();
        // Cool pages that stopped being written so `HOT_PAGES` stays fresh.
        if !hot_rest().is_zero() {
            for &p in stats.1.difference(&written) {
                HOT_PAGES.clear(p);
                SEEN_FAULT.clear(p);
            }
        }
        crate::copystat::add(crate::copystat::C::WrittenPages, written.len() as u64);
        crate::copystat::add(crate::copystat::C::WrittenAgain, again as u64);
        stats.1 = written;
        return;
    }
    let mut g = guards();
    let written = std::mem::take(&mut *g.written.lock().unwrap_or_else(|e| e.into_inner()));
    let again = written.intersection(&g.written_before).count();
    if !hot_rest().is_zero() {
        for &p in g.written_before.difference(&written) {
            HOT_PAGES.clear(p);
            SEEN_FAULT.clear(p);
        }
    }
    crate::copystat::add(crate::copystat::C::WrittenPages, written.len() as u64);
    crate::copystat::add(crate::copystat::C::WrittenAgain, again as u64);
    g.written_before = written;
}

/// Batched version of [`Writing`] for `copy_back_marks` (`land_fast=1`): opens
/// all pages being written back under ONE `GUARDS.write()` and re-guards them
/// in contiguous runs under ONE `GUARDS.write()` via [`finish_landed_batch`].
pub(crate) struct BatchWriting {
    runs: Vec<(usize, usize)>,
}

impl BatchWriting {
    pub(crate) fn empty() -> Self {
        Self { runs: Vec::new() }
    }
}

impl Drop for BatchWriting {
    fn drop(&mut self) {
        if self.runs.is_empty() {
            return;
        }
        let g = guards();
        let mut g = g;
        for &(first, last) in &self.runs {
            if let Some(i) = g.busy.iter().position(|&r| r == (first, last)) {
                g.busy.swap_remove(i);
            }
            changed(&g, first, last, false, true);
        }
    }
}

/// Opens all `pages` (64 KiB page indices) for batched landing writes under a
/// single `GUARDS.write()` lock and contiguous-run `VirtualProtect(PAGE_READWRITE)`.
pub(crate) fn writing_batch(pages: &[usize]) -> BatchWriting {
    if pages.is_empty() {
        return BatchWriting::empty();
    }
    let mut sorted = pages.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for p in sorted {
        match runs.last_mut() {
            Some((_, end)) if *end == p => *end = p + 1,
            _ => runs.push((p, p + 1)),
        }
    }
    for &(first, last) in &runs {
        HOLES.clear_range(first, last);
    }
    let mut g = guards();
    for &(first, last) in &runs {
        g.busy.push((first, last));
        changed(&g, first, last, true, true);
    }
    BatchWriting { runs }
}

/// Completes a batched landing write (`land_fast=1`): clears `busy`, notifies
/// trackers of written runs, re-guards all `synced` `(tracked, page)` pairs in
/// contiguous runs under ONE `GUARDS.write()`, and marks each owning tracker
/// clean for its re-guarded pages.
pub(crate) fn finish_landed_batch(mut writing: BatchWriting, synced: &[(&Tracked, usize)]) {
    TASKF_WATCH_STATS[TF_BATCH_LAND].fetch_add(1, Ordering::Relaxed);
    let runs = std::mem::take(&mut writing.runs);
    if runs.is_empty() && synced.is_empty() {
        return;
    }
    let rest = guard_rest();
    let hot = hot_rest();
    let wf = watch_fast();
    let now = Instant::now();
    let mut g = guards();
    for &(first, last) in &runs {
        if let Some(i) = g.busy.iter().position(|&r| r == (first, last)) {
            g.busy.swap_remove(i);
        }
        changed(&g, first, last, false, true);
    }
    if synced.is_empty() {
        return;
    }
    let mut unique_pages: Vec<usize> = synced.iter().map(|&(_, p)| p).collect();
    unique_pages.sort_unstable();
    unique_pages.dedup();
    let others = aliases(&g, &unique_pages);
    let _ = guard_aliases(&g, &others, rest, None);
    let eligible: Vec<usize> = unique_pages
        .into_iter()
        .filter(|&p| {
            !g.is_busy(p)
                && !g.rests_at(p, rest, hot, now, wf)
                && !g.alias_open_at(p, rest, hot, now, wf)
        })
        .collect();
    let protected = protect_noting_at(&g, &eligible, rest, hot, now, wf, &mut Vec::new());
    if protected.is_empty() {
        return;
    }
    let protected_set: BTreeSet<usize> = protected.into_iter().collect();
    // Group synced pages by `Tracked` pointer so each tracker's `changed` lock is taken once.
    let mut by_tracker: Vec<(*const Tracked, &Tracked, Vec<usize>)> = Vec::new();
    for &(t, page) in synced {
        if !protected_set.contains(&page) {
            continue;
        }
        let key = std::ptr::from_ref(t);
        if let Some((_, _, pages)) = by_tracker.iter_mut().find(|(k, _, _)| *k == key) {
            pages.push(page);
        } else {
            by_tracker.push((key, t, vec![page]));
        }
    }
    for (_, t, pages) in by_tracker {
        let mut set = t.changed.0.lock().unwrap_or_else(|e| e.into_inner());
        for page in pages {
            set.remove(&page);
            t.changed.taken(page);
        }
        set_dirty(t.changed.2, !set.is_empty());
    }
}

/// A write into title memory the guards do not see, under way: its pages
/// stay open (a tracker taking them meanwhile would guard them, and the
/// kernel's write would fail) until it is dropped, which marks them changed
/// once more.
#[must_use = "the write must happen while this lives"]
pub struct Writing {
    first: usize,
    last: usize,
}

impl Drop for Writing {
    fn drop(&mut self) {
        let mut g = guards();
        if let Some(i) = g.busy.iter().position(|&r| r == (self.first, self.last)) {
            g.busy.swap_remove(i);
        }
        changed(&mut g, self.first, self.last, false, true);
    }
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler) or another write the
/// guards do not see: opens its guarded blocks, marks them changed and
/// keeps them open while the result lives. The runtime calls it (as
/// `kernel_will_write`) around the title's kernel reads into its own
/// memory and DirectStorage's writes to addresses.
pub fn writing(at: usize, len: usize) -> Writing {
    // The length is the title's (`fread`'s size times count, saturated).
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    HOLES.clear_range(first, last);
    let mut g = guards();
    g.busy.push((first, last));
    changed(&g, first, last, true, true);
    Writing { first, last }
}

/// The runtime mapped or unmapped title memory `[at, at + len)`: what it
/// shows is new, and read-write.
pub fn title_memory_remapped(at: usize, len: usize) {
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    HOLES.clear_range(first, last);
    let mut g = guards();
    // What it showed is gone already: nothing to keep.
    changed(&g, first, last, false, false);
    // What it showed is not what it shows now: its links go, both ways.
    let stale: Vec<usize> = g.alias_of.range(first..last).map(|(&p, _)| p).collect();
    for page in stale {
        for other in g.alias_of.remove(&page).unwrap_or_default() {
            if let Some(links) = g.alias_of.get_mut(&other) {
                links.retain(|&p| p != page);
                if links.is_empty() {
                    g.alias_of.remove(&other);
                }
            }
        }
    }
}

/// What shaders wrote into host copies of `[at, at + len)` is dropped:
/// every host buffer copy holding the memory takes it from title memory
/// again at its next refresh (the pages count as changed in each, aliases
/// too). Title memory itself did not change, so its guards stay (opened page
/// by page, they cost ~15 % of the submitting thread at each frame end, run
/// perf15), and other trackers (textures' staging, heaps) are left alone:
/// shaders' writes never reach them (marked, textures over withheld ranges
/// were uploaded again for nothing: 19 % of the uploads, run evict3).
pub(crate) fn retake(at: usize, len: usize) {
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    if port_guard() {
        let g = guards_shared();
        let others: Vec<usize> = g.alias_of.range(first..last).flat_map(|(_, o)| o.iter().copied()).collect();
        mark(&g, first, last);
        for page in others {
            mark(&g, page, page + 1);
        }
        return;
    }
    let g = guards();
    let others: Vec<usize> = g.alias_of.range(first..last).flat_map(|(_, o)| o.iter().copied()).collect();
    mark(&g, first, last);
    for page in others {
        mark(&g, page, page + 1);
    }
}

/// Pages `[first, last)` count as changed in every host buffer copy's
/// tracker holding them.
fn mark(g: &Guards, first: usize, last: usize) {
    for (&page, holders) in g.holders.range(first..last) {
        for c in holders.iter().filter(|c| c.3) {
            let mut set = c.0.lock().unwrap_or_else(|e| e.into_inner());
            set_dirty(c.2, true);
            set.insert(page);
        }
    }
}

/// The runtime mapped the page at `at` where `others` show it already: the
/// pages are linked both ways, and if we guard it there, it is guarded here
/// too (a write through the new mapping must not go unseen by the trackers
/// there).
pub fn title_memory_aliased(at: usize, others: &[usize]) {
    let mut g = guards();
    let page = at / PAGE;
    for &other in others {
        for (x, y) in [(other / PAGE, page), (page, other / PAGE)] {
            let links = g.alias_of.entry(x).or_default();
            if !links.contains(&y) {
                links.push(y);
            }
        }
    }
    if others.iter().any(|&o| g.protected.contains(o / PAGE)) {
        protect(&mut g, &[page], Duration::ZERO);
    }
}

/// Registers the handler that takes writes to guarded blocks, once, ahead
/// of the crash reporter's.
pub(crate) fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const WRITE: usize = 1;
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        #[cfg(target_arch = "x86_64")]
        let ours = crate::safecopy::failing_exit(r.ExceptionAddress as usize);
        if r.ExceptionInformation[0] != WRITE {
            #[cfg(target_arch = "x86_64")]
            if let Some(exit) = ours {
                // SAFETY: valid x64 context in the vectored exception record.
                unsafe { (*(*info).ContextRecord).Rip = exit as u64 };
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        let page = at / PAGE;
        #[cfg(feature = "diagnostics")]
        let _timed = Timed(std::time::Instant::now(), crate::copystat::C::HandlerUs);
        // Lock-free fast path: if another thread already opened this page
        // (cleared `PROTECTED` after `VirtualProtect(PAGE_READWRITE)`), return
        // without contending on `GUARDS`. Retry up to 3 times if a refresh
        // re-guarded the page between checks.
        HOLES.clear(page);
        for _ in 0..3 {
            if !PROTECTED.contains(page) && writable(at) {
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            if port_guard() {
                let began = Instant::now();
                let g = guards_shared();
                G1_STATS[G1_FAULT_WAIT_NS].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
                let alias_slice = g.alias_of.get(&page).map(Vec::as_slice).unwrap_or(&[]);
                let _claims = if alias_slice.len() < 16 {
                    // Stack fast path: zero heap allocations inside VEH handler.
                    let mut stack = [0usize; 16];
                    stack[0] = page;
                    let mut n = 1usize;
                    for &a in alias_slice {
                        stack[n] = a;
                        n += 1;
                    }
                    let slice = &mut stack[..n];
                    slice.sort_unstable();
                    let mut uniq = 1usize;
                    for i in 1..n {
                        if slice[i] != slice[uniq - 1] {
                            slice[uniq] = slice[i];
                            uniq += 1;
                        }
                    }
                    Claims::wait_for(&slice[..uniq])
                } else {
                    let mut claim_pages = Vec::with_capacity(alias_slice.len() + 1);
                    claim_pages.push(page);
                    claim_pages.extend(alias_slice.iter().copied());
                    claim_pages.sort_unstable();
                    claim_pages.dedup();
                    Claims::wait_for(&claim_pages)
                };
                if changed(&g, page, page + 1, true, true) {
                    g.note_opened(page);
                    drop(_claims);
                    drop(g);
                    G1_STATS[G1_SHARED_FAULTS].fetch_add(1, Ordering::Relaxed);
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::GuardFaults, 1);
                    return EXCEPTION_CONTINUE_EXECUTION;
                }
                drop(_claims);
                drop(g);
            } else {
                let g = guards();
                if changed(&g, page, page + 1, true, true) {
                    g.note_opened(page);
                    drop(g);
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::GuardFaults, 1);
                    return EXCEPTION_CONTINUE_EXECUTION;
                }
                drop(g);
            }
        }
        if writable(at) {
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            #[cfg(target_arch = "x86_64")]
            if let Some(exit) = ours {
                // SAFETY: valid x64 context in the vectored exception record.
                unsafe { (*(*info).ContextRecord).Rip = exit as u64 };
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

/// Adds the time since it was made to a counter when dropped (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) struct Timed(pub(crate) std::time::Instant, pub(crate) crate::copystat::C);

#[cfg(feature = "diagnostics")]
impl Drop for Timed {
    fn drop(&mut self) {
        let c = std::mem::replace(&mut self.1, crate::copystat::C::Submissions);
        crate::copystat::add(c, self.0.elapsed().as_micros() as u64);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    pub(crate) const MEM_WRITE_WATCH: u32 = 0x20_0000;

    /// A write-watched allocation of `pages` pages (as the runtime's pools),
    /// on a 64 KiB boundary (the allocation granularity).
    pub(crate) fn pool(pages: usize) -> usize {
        // SAFETY: a fresh allocation, freed by the test.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                pages * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(p != 0 && p.is_multiple_of(PAGE));
        p
    }

    pub(crate) fn free(p: usize) {
        // SAFETY: an allocation of ours.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// Everything is changed at first; after taking, only what is written
    /// (by faults, or reported) is, and every tracker of a page sees it.
    #[test]
    fn writes_mark_every_tracker_of_their_page() {
        let p = pool(4);
        let a = track(p, 4 * PAGE, true).expect("pool memory is tracked");
        let b = track(p + PAGE, 2 * PAGE, true).expect("tracked");
        assert!(!a.clean() && !b.clean(), "changed at first");
        assert_eq!(a.take(p, p + 4 * PAGE), [(p, p + 4 * PAGE)]);
        assert!(a.clean() && !b.clean());
        assert_eq!(b.take(p, p + 4 * PAGE), [(p + PAGE, p + 3 * PAGE)]);
        assert!(a.take(p, p + 4 * PAGE).is_empty() && b.take(p, p + 4 * PAGE).is_empty());
        assert!(a.clean() && b.clean());
        // SAFETY: committed pages of ours, now read-only: the handler opens
        // the block; the second write needs no fault.
        unsafe {
            ((p + PAGE + 8) as *mut u8).write_volatile(1);
            ((p + PAGE + 9) as *mut u8).write_volatile(2);
        }
        assert!(!a.clean() && !b.clean(), "a write is seen by every tracker");
        assert_eq!(a.take(p, p + 4 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        assert!(a.clean());
        // `a` guarded it again; `b` still has it changed.
        assert!(b.changed(p / PAGE + 1));
        assert_eq!(b.take(p, p + 4 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        // SAFETY: as above: a fault again, for both.
        unsafe { ((p + PAGE + 10) as *mut u8).write_volatile(3) };
        assert!(a.changed(p / PAGE + 1) && b.changed(p / PAGE + 1));
        assert_eq!(a.take(p, p + 4 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        drop(writing(p + 3 * PAGE + 5, 1));
        assert_eq!(a.take(p, p + 4 * PAGE), [(p + 3 * PAGE, p + 4 * PAGE)]);
        title_memory_remapped(p, PAGE);
        assert!(a.changed(p / PAGE) && !a.changed(p / PAGE + 1));
        drop((a, b));
        free(p);
    }

    /// A range running from free memory over another allocation into a pool
    /// (a 4 MiB window of memory outside buffers) tracks the pool's pages
    /// and leaves the other allocation alone: taking guards the pool only.
    #[test]
    fn a_range_over_foreign_memory_guards_only_the_runtimes() {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualQuery};
        const WINDOW: usize = 4 << 20;
        // In a free 4 MiB-aligned window: plain committed memory (as the
        // process heap's) 1 MiB in, a pool 2 MiB in. Other tests allocate
        // meanwhile, so a window taken under our feet is tried again.
        let (base, foreign, pool) = (0..8)
            .find_map(|_| {
                // SAFETY: a fresh reservation, released at once; then
                // allocations in the window it left free, freed below.
                unsafe {
                    let p = VirtualAlloc(std::ptr::null(), 2 * WINDOW, MEM_RESERVE, PAGE_READWRITE) as usize;
                    VirtualFree(p as *mut _, 0, MEM_RELEASE);
                    let base = p.next_multiple_of(WINDOW);
                    let at = |offset: usize, kind: u32| {
                        VirtualAlloc((base + offset) as *const _, PAGE, MEM_RESERVE | MEM_COMMIT | kind, PAGE_READWRITE) as usize
                    };
                    let (foreign, pool) = (at(1 << 20, 0), at(2 << 20, MEM_WRITE_WATCH));
                    if p != 0 && foreign == base + (1 << 20) && pool == base + (2 << 20) {
                        return Some((base, foreign, pool));
                    }
                    [foreign, pool].into_iter().filter(|&q| q != 0).for_each(free);
                    None
                }
            })
            .expect("a free window");
        let t = track(base, WINDOW, true).expect("the pool is tracked");
        let taken = t.take(base, base + WINDOW);
        assert!(taken.iter().any(|&(a, b)| a <= pool && pool + PAGE <= b), "{taken:x?}");
        assert!(!taken.iter().any(|&(a, b)| a < foreign + PAGE && foreign < b), "{taken:x?}");
        let protection = |p: usize| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
            info.Protect
        };
        assert_eq!(protection(pool), PAGE_READONLY, "the pool is guarded");
        assert_eq!(protection(foreign), PAGE_READWRITE, "the other allocation is not");
        drop(t);
        free(foreign);
        free(pool);
    }

    /// A tracker's dirty bit goes back when it goes, and the next tracker
    /// starts dirty on it (everything changed at first).
    #[test]
    fn a_new_tracker_starts_dirty_on_a_bit_given_back() {
        let p = pool(1);
        let a = track(p, PAGE, true).expect("tracked");
        assert_eq!(a.take(p, p + PAGE).len(), 1);
        assert!(a.clean() && clean_bit(a.bit()));
        drop(a);
        let b = track(p, PAGE, true).expect("tracked");
        assert!(!b.clean() && !clean_bit(b.bit()));
        assert!(!clean_bit(None), "no bit: never clean");
        drop(b);
        free(p);
    }

    /// A page with nothing mapped is taken as zeros: `take_split` lists it
    /// apart from the pages to copy.
    #[test]
    fn unmapped_pages_are_taken_apart() {
        // SAFETY: a fresh write-watched reservation of two pages, the first
        // committed; freed below.
        let p = unsafe {
            let p = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
            assert_ne!(p, 0);
            assert_ne!(VirtualAlloc(p as *const _, PAGE, MEM_COMMIT, PAGE_READWRITE) as usize, 0);
            p
        };
        let t = track(p, 2 * PAGE, true).expect("tracked");
        assert_eq!(t.take_split(p, p + 2 * PAGE), (vec![(p, p + PAGE)], vec![(p + PAGE, p + 2 * PAGE)]));
        assert!(t.take(p, p + 2 * PAGE).is_empty(), "both taken");
        drop(t);
        free(p);
    }

    /// A page only partly in the range asked is copied in part and stays
    /// changed; edge pages count whole when the tracked part is covered.
    #[test]
    fn partial_pages_stay_changed() {
        let p = pool(3);
        let t = track(p + 100, 2 * PAGE, true).expect("tracked");
        assert_eq!(t.take(p + 100, p + PAGE + 10), [(p + 100, p + PAGE + 10)]);
        assert!(!t.changed(p / PAGE) && t.changed(p / PAGE + 1));
        assert!(!t.clean(), "a page taken in part stays changed");
        assert_eq!(t.take(p, p + 3 * PAGE), [(p + PAGE, p + 2 * PAGE + 100)]);
        assert!(t.take(p, p + 3 * PAGE).is_empty());
        assert!(t.clean());
        drop(t);
        free(p);
    }

    /// Plain committed memory (the C heap) is not tracked; reserved memory
    /// is, reads as taken, and changes when the runtime maps it.
    #[test]
    fn heap_memory_is_not_tracked_and_placeholders_wait_for_mappings() {
        let plain = vec![0u8; 2 * PAGE];
        assert!(track(plain.as_ptr() as usize, plain.len(), true).is_none());
        // SAFETY: a reservation of ours, freed below.
        let r = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(r, 0);
        let t = track(r, 2 * PAGE, true).expect("reserved memory is tracked");
        assert_eq!(t.take(r, r + 2 * PAGE).len(), 1, "copied once (as zeros)");
        assert!(t.take(r, r + 2 * PAGE).is_empty());
        title_memory_remapped(r, PAGE);
        assert_eq!(t.take(r, r + 2 * PAGE), [(r, r + PAGE)]);
        drop(t);
        // SAFETY: our reservation.
        unsafe { VirtualFree(r as *mut _, 0, MEM_RELEASE) };
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as changed.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * PAGE) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * PAGE).Value as usize
        };
        assert_ne!(view, 0);
        assert!(track(view, 2 * PAGE, false).is_none(), "views only where asked");
        let t = track(view, 2 * PAGE, true).expect("views are tracked");
        assert_eq!(t.take(view, view + 2 * PAGE), [(view, view + 2 * PAGE)]); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(!read(&mut file), "the kernel does not fault into our handler");
        let write = writing(view + 100, 13);
        // A tracker taking the page meanwhile leaves it open.
        assert_eq!(t.take(view, view + 2 * PAGE), [(view, view + PAGE)]);
        assert!(read(&mut file));
        drop(write);
        // SAFETY: the bytes just read.
        assert_eq!(unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) }, b"from the disk");
        assert_eq!(t.take(view, view + 2 * PAGE), [(view, view + PAGE)]);
        drop(t);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ }) };
    }

    /// `pages` pages of a fresh pagefile section mapped twice (as the
    /// title's pool view and tiled heap show the same physical pages),
    /// reported as the runtime does when it maps them.
    pub(crate) fn twin_views(pages: usize) -> (usize, usize) {
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile};
        let len = pages * PAGE;
        // SAFETY: a pagefile section mapped read-write twice; the test
        // keeps both views.
        let (a, b) = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                len as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (
                MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize,
                MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize,
            )
        };
        assert!(a != 0 && b != 0);
        for k in (0..len).step_by(PAGE) {
            title_memory_aliased(b + k, &[a + k]);
        }
        (a, b)
    }

    /// A write through another mapping of the same pages marks the tracker
    /// (the guard there faults, the runtime says where else it is mapped);
    /// so does a write the runtime reports at the other mapping.
    #[test]
    fn writes_through_another_mapping_mark_the_tracker() {
        let (a, b) = twin_views(2);
        let t = track(a, 2 * PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + 2 * PAGE)]);
        // SAFETY: the second view of the pages, guarded by the take.
        unsafe { ((b + PAGE + 4) as *mut u32).write_volatile(7) };
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        // SAFETY: the tracked view, which shows the write.
        assert_eq!(unsafe { ((a + PAGE + 4) as *const u32).read_volatile() }, 7);
        drop(writing(b, 8));
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + PAGE)]);
        assert!(t.take(a, a + 2 * PAGE).is_empty());
        // A third mapping made later starts guarded, so its writes count.
        let (c, _) = twin_views(1);
        title_memory_aliased(c, &[a]);
        // SAFETY: a view of ours (another section: only the tracking
        // takes it for `a`'s pages here).
        unsafe { (c as *mut u32).write_volatile(1) };
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + PAGE)]);
    }

    /// A tracker of one mapping going away leaves the guard its page shares
    /// with a tracker of another mapping, so a write there still counts (it
    /// was opened, and the pages it went unseen in stayed clean).
    #[test]
    fn a_tracker_dropped_on_one_mapping_leaves_the_other_guarded() {
        let (a, b) = twin_views(1);
        let t = track(a, PAGE, true).expect("views are tracked");
        let u = track(b, PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        assert_eq!(u.take(b, b + PAGE), [(b, b + PAGE)]);
        drop(u);
        // SAFETY: the second view, guarded for `t`'s page too.
        unsafe { ((b + 4) as *mut u32).write_volatile(7) };
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
    }

    /// A retake has every copy of the memory, and of its other mappings,
    /// take it again, and leaves it guarded: a later write still counts.
    #[test]
    fn a_retake_marks_the_copies_and_keeps_the_guard() {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualQuery};
        let protection = |at: usize| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
            info.Protect
        };
        let (a, b) = twin_views(2);
        let t = track_copy(a, 2 * PAGE, true).expect("views are tracked");
        let u = track_copy(b, 2 * PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b, b + 2 * PAGE)]);
        assert!(t.clean() && u.clean());
        retake(a + PAGE + 16, 32);
        // Marked in both copies, the second mapping's too, still guarded.
        assert!(!t.clean() && !u.clean());
        assert!(t.changed((a + PAGE) / PAGE) && u.changed((b + PAGE) / PAGE));
        assert!(!t.changed(a / PAGE));
        assert_eq!(protection(a + PAGE), PAGE_READONLY);
        assert_eq!(protection(b + PAGE), PAGE_READONLY);
        // Taken again (the copies re-copy that page), then guarded and clean.
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b + PAGE, b + 2 * PAGE)]);
        assert!(t.clean() && u.clean());
        assert_eq!(protection(a + PAGE), PAGE_READONLY);
        // SAFETY: the second view, guarded all along.
        unsafe { ((b + PAGE + 8) as *mut u32).write_volatile(3) };
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b + PAGE, b + 2 * PAGE)]);
        // A retake while marked and guarded, then a drop: nothing breaks.
        retake(a, 2 * PAGE);
        drop(u);
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + 2 * PAGE)]);
        assert!(t.clean());
    }

    /// A retake marks host buffer copies holding the memory, not other
    /// trackers of it (a texture's staging): shaders' writes reach only the
    /// copies. A title write still marks both.
    #[test]
    fn a_retake_marks_buffer_copies_alone() {
        let p = pool(2);
        let copy = track_copy(p, 2 * PAGE, true).expect("pool memory is tracked");
        let texture = track(p, 2 * PAGE, true).expect("pool memory is tracked");
        assert_eq!(copy.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)]);
        assert_eq!(texture.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)]);
        retake(p + PAGE, 16);
        assert!(copy.changed(p / PAGE + 1), "the copy takes it again");
        assert!(!texture.changed(p / PAGE + 1) && texture.clean(), "the texture's tracker is left alone");
        assert_eq!(copy.take(p, p + 2 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        // SAFETY: a page of our pool, guarded: the handler opens it.
        unsafe { ((p + PAGE + 8) as *mut u8).write_volatile(1) };
        assert!(copy.changed(p / PAGE + 1) && texture.changed(p / PAGE + 1), "a title write marks both");
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        drop(writing(top, PAGE));
        title_memory_remapped(top, usize::MAX);
    }

    #[test]
    fn blocks_bitset_and_atomic_bits_match_expected() {
        let b = Blocks::new();
        let samples = [0usize, 1, 63, 64, 65, Blocks::IN_PIECE - 1, Blocks::IN_PIECE, Blocks::IN_PIECE + 7, 10 * Blocks::IN_PIECE + 123];
        for &s in &samples {
            assert!(!b.contains(s));
            assert!(b.insert(s));
            assert!(!b.insert(s));
            assert!(b.contains(s));
        }
        let got: Vec<usize> = b.range(63..=Blocks::IN_PIECE + 7).collect();
        assert_eq!(got, vec![63, 64, 65, Blocks::IN_PIECE - 1, Blocks::IN_PIECE, Blocks::IN_PIECE + 7]);
        assert!(b.remove(64));
        assert!(!b.contains(64));

        static TEST_BITS: AtomicBits = AtomicBits::new();
        for &s in &samples {
            assert!(!TEST_BITS.contains(s));
            TEST_BITS.set(s);
            assert!(TEST_BITS.contains(s));
            TEST_BITS.clear(s);
            assert!(!TEST_BITS.contains(s));
        }
    }

    #[test]
    fn guard_rest_leaves_faulted_page_open_until_rest_ends() {
        let p = pool(2);
        let t = track(p, 2 * PAGE, true).expect("tracked");
        assert_eq!(t.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)]);
        assert!(t.clean());
        REST_IN_TEST.set(Duration::from_millis(40));
        // SAFETY: guarded page of our pool; fault opens it and starts rest.
        unsafe { ((p + 16) as *mut u32).write_volatile(0xCAFE) };
        // During rest: take copies it, keeps it open (writable) and still dirty.
        assert_eq!(t.take(p, p + 2 * PAGE), [(p, p + PAGE)]);
        assert!(writable(p), "resting page stays writable");
        assert!(!t.clean(), "resting page stays dirty for next refresh");
        assert_eq!(t.take(p, p + 2 * PAGE), [(p, p + PAGE)]);
        // After rest expires: take re-guards it and marks clean.
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(t.take(p, p + 2 * PAGE), [(p, p + PAGE)]);
        assert!(!writable(p), "re-guarded after rest");
        assert!(t.clean());
        REST_IN_TEST.set(Duration::ZERO);
        drop(t);
        free(p);
    }

    #[test]
    fn open_one_view_leaves_alias_read_only() {
        let (a, b) = twin_views(1);
        let t = track(a, PAGE, true).expect("tracked");
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        assert!(!writable(a) && !writable(b));
        OPEN_ONE_IN_TEST.set(true);
        // SAFETY: write through b opens b alone; a stays read-only while t is marked dirty.
        unsafe { ((b + 8) as *mut u32).write_volatile(42) };
        assert!(writable(b), "faulting view opened");
        assert!(!writable(a), "alias view stayed read-only");
        assert!(t.changed(a / PAGE), "tracker on alias marked dirty");
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        assert!(!writable(a) && !writable(b));
        drop(t);
    }

    #[test]
    fn port_guard_and_watch_intervals_preserve_write_detection() {
        let p = pool(8);
        PORT_GUARD_IN_TEST.set(Some(true));
        WATCH_INTERVALS_IN_TEST.set(Some(true));
        let t = track_copy(p, 8 * PAGE, true).expect("tracked");
        assert_eq!(t.take(p, p + 8 * PAGE), [(p, p + 8 * PAGE)]);
        assert!(t.clean());
        // Multi-threaded concurrent faults + refreshes under shared lock.
        std::thread::scope(|s| {
            let t_ref = &t;
            s.spawn(move || {
                PORT_GUARD_IN_TEST.set(Some(true));
                WATCH_INTERVALS_IN_TEST.set(Some(true));
                for round in 0..100u32 {
                    let idx = (round as usize) % 8;
                    // SAFETY: committed pool page.
                    unsafe { ((p + idx * PAGE + 16) as *mut u32).write_volatile(round) };
                }
            });
            s.spawn(move || {
                PORT_GUARD_IN_TEST.set(Some(true));
                WATCH_INTERVALS_IN_TEST.set(Some(true));
                for _ in 0..100 {
                    let _ = t_ref.take(p, p + 8 * PAGE);
                }
            });
        });
        // Final write after concurrent storm must still be detected.
        let _ = t.take(p, p + 8 * PAGE);
        assert!(t.clean());
        // SAFETY: committed pool page.
        unsafe { ((p + 3 * PAGE + 32) as *mut u32).write_volatile(0x1234_5678) };
        assert_eq!(t.take(p, p + 8 * PAGE), [(p + 3 * PAGE, p + 4 * PAGE)]);
        assert!(t.clean());
        PORT_GUARD_IN_TEST.set(None);
        WATCH_INTERVALS_IN_TEST.set(None);
        drop(t);
        free(p);
    }

    #[test]
    fn watch_fast_and_hot_rest_and_batch_land_preserve_detection() {
        let p = pool(4);
        PORT_GUARD_IN_TEST.set(Some(true));
        WATCH_INTERVALS_IN_TEST.set(Some(true));
        WATCH_FAST_IN_TEST.set(Some(true));
        let a = track_copy(p, 4 * PAGE, true).expect("tracked a");
        let b = track_copy(p, 4 * PAGE, true).expect("tracked b");
        // First take guards pages via `a`; `b` hits the already-guarded fast path.
        assert_eq!(a.take(p, p + 4 * PAGE), [(p, p + 4 * PAGE)]);
        assert_eq!(b.take(p, p + 4 * PAGE), [(p, p + 4 * PAGE)]);
        assert!(a.clean() && b.clean());

        // Batched landing opens pages, writes, marks other trackers dirty, re-guards owner.
        let batch = writing_batch(&[p / PAGE, p / PAGE + 2]);
        assert!(writable(p) && writable(p + 2 * PAGE));
        // SAFETY: opened committed pages.
        unsafe {
            ((p + 8) as *mut u32).write_volatile(0x1111);
            ((p + 2 * PAGE + 8) as *mut u32).write_volatile(0x2222);
        }
        finish_landed_batch(batch, &[(&a, p / PAGE), (&a, p / PAGE + 2)]);
        assert!(a.clean(), "owning tracker marked clean after finish_landed_batch");
        assert!(!b.clean(), "other tracker saw landed writes");
        assert!(!writable(p) && !writable(p + 2 * PAGE), "landed pages re-guarded");
        assert_eq!(b.take(p, p + 4 * PAGE), [(p, p + PAGE), (p + 2 * PAGE, p + 3 * PAGE)]);
        assert!(b.clean());

        // Hot-page adaptive rest: second fault promotes page to HOT_PAGES and keeps it open.
        HOT_REST_IN_TEST.set(Some(Duration::from_millis(80)));
        SEEN_FAULT.clear(p / PAGE + 1);
        HOT_PAGES.clear(p / PAGE + 1);
        // First fault: cold (rest=0 -> re-guarded on take).
        unsafe { ((p + PAGE + 16) as *mut u32).write_volatile(1) };
        assert_eq!(a.take(p, p + 4 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        assert!(!writable(p + PAGE), "cold page re-guarded immediately");
        // Second fault: promoted to hot (rest=80 ms -> stays open during rest).
        unsafe { ((p + PAGE + 16) as *mut u32).write_volatile(2) };
        assert_eq!(a.take(p, p + 4 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        assert!(writable(p + PAGE), "hot page rests open");
        assert!(!a.clean(), "hot resting page stays dirty");
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(a.take(p, p + 4 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        assert!(!writable(p + PAGE), "hot page re-guarded after hot_rest expires");
        assert!(a.clean());

        HOT_REST_IN_TEST.set(None);
        WATCH_FAST_IN_TEST.set(None);
        PORT_GUARD_IN_TEST.set(None);
        WATCH_INTERVALS_IN_TEST.set(None);
        drop((a, b));
        free(p);
    }
}
