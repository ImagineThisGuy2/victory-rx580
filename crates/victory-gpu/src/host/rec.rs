//! Barrier coalescing wrapper around a host `ID3D12GraphicsCommandList`
//! (`VICTORY_JOIN_BARRIERS=1` or live `join_barriers=1`; off by default).
//!
//! Consecutive `barriers(&[...])` calls (state transitions, aliasing, title
//! barriers) with no intervening non-barrier command are held and emitted in
//! one `ResourceBarrier` call at the next command via `Deref` (or if a
//! resource appears twice, flushing the held batch first so no single call
//! contains two transitions of the same resource).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;

/// Whether barrier joining is active (`VICTORY_JOIN_BARRIERS=1` or live
/// `join_barriers=1`; default off).
pub(crate) fn on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::join_barriers()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var_os("VICTORY_JOIN_BARRIERS").is_some_and(|v| v != "0")
        })
    }
}

struct Held(Vec<D3D12_RESOURCE_BARRIER>);

// SAFETY: borrowed interface pointers of free-threaded D3D12 objects kept
// alive by the command list until submission finishes.
unsafe impl Send for Held {}

/// `[0]` barrier calls accepted while active, `[1]` D3D12 `ResourceBarrier`
/// calls actually emitted from them.
static STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn take_stats() -> (u64, u64) {
    (STATS[0].swap(0, Relaxed), STATS[1].swap(0, Relaxed))
}

pub(crate) struct Rec {
    list: std::cell::UnsafeCell<ID3D12GraphicsCommandList>,
    any: AtomicBool,
    held: Mutex<Held>,
}

// SAFETY: `swap_list` is only called on the single recording thread of a `HostList`
// while no `Deref` reference is live; D3D12 command lists are free-threaded objects.
unsafe impl Send for Rec {}
// SAFETY: as above.
unsafe impl Sync for Rec {}

impl Rec {
    pub(crate) fn new(list: ID3D12GraphicsCommandList) -> Self {
        Self {
            list: std::cell::UnsafeCell::new(list),
            any: AtomicBool::new(false),
            held: Mutex::new(Held(Vec::new())),
        }
    }

    /// Flushes any held barriers and replaces the active command list with `next`,
    /// returning the previous (still open) command list.
    ///
    /// # Safety
    /// Caller must be on the single recording thread of this `HostList` with no
    /// live `&ID3D12GraphicsCommandList` borrow derived from `self`.
    pub(crate) unsafe fn swap_list(
        &self,
        next: ID3D12GraphicsCommandList,
    ) -> ID3D12GraphicsCommandList {
        if self.any.load(Relaxed) {
            self.flush();
        }
        // SAFETY: caller guarantees exclusive single-threaded access with no live borrow.
        unsafe { std::mem::replace(&mut *self.list.get(), next) }
    }

    /// Records `barriers` immediately (when off) or appends them to the held
    /// batch (when on), flushing first if any resource already appears in the
    /// held batch.
    ///
    /// # Safety
    /// Same as `ID3D12GraphicsCommandList::ResourceBarrier`: open list, live resources.
    pub(crate) unsafe fn barriers(&self, barriers: &[D3D12_RESOURCE_BARRIER]) {
        if barriers.is_empty() {
            return;
        }
        if !on() {
            if self.any.load(Relaxed) {
                self.flush();
            }
            // SAFETY: caller's contract.
            unsafe { (*self.list.get()).ResourceBarrier(barriers) };
            return;
        }
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        if conflicts(&held.0, barriers) {
            // SAFETY: open list, live resources in `held`.
            unsafe { (*self.list.get()).ResourceBarrier(&held.0) };
            held.0.clear();
            STATS[1].fetch_add(1, Relaxed);
        }
        // SAFETY: bitwise copy of POD barrier descriptors with borrowed `ManuallyDrop` pointers.
        held.0
            .extend(barriers.iter().map(|b| unsafe { std::ptr::read(b) }));
        STATS[0].fetch_add(1, Relaxed);
        self.any.store(true, Relaxed);
    }

    /// Flushes any held barriers into one `ResourceBarrier` call.
    pub(crate) fn flush(&self) {
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        self.any.store(false, Relaxed);
        if held.0.is_empty() {
            return;
        }
        // SAFETY: open list, live resources recorded in order.
        unsafe { (*self.list.get()).ResourceBarrier(&held.0) };
        held.0.clear();
        STATS[1].fetch_add(1, Relaxed);
    }

    /// Discards held barriers on list reset (without recording).
    pub(crate) fn clear(&self) {
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        self.any.store(false, Relaxed);
        held.0.clear();
    }

    /// Underlying command list without flushing held barriers (for `Reset` and
    /// closed-list DRED identity inspection).
    pub(crate) fn raw(&self) -> &ID3D12GraphicsCommandList {
        // SAFETY: no concurrent `swap_list` while resetting or inspecting closed lists.
        unsafe { &*self.list.get() }
    }
}

fn conflicts(held: &[D3D12_RESOURCE_BARRIER], incoming: &[D3D12_RESOURCE_BARRIER]) -> bool {
    if held.is_empty() {
        return false;
    }
    for b in incoming {
        for r in named(b).into_iter().flatten() {
            if held
                .iter()
                .any(|h| named(h).into_iter().flatten().any(|hr| hr == r))
            {
                return true;
            }
        }
    }
    false
}

fn named(b: &D3D12_RESOURCE_BARRIER) -> [Option<usize>; 2] {
    let raw = |p: Option<&ID3D12Resource>| p.map(|r| windows::core::Interface::as_raw(r) as usize);
    // SAFETY: reading active union variant matching `b.Type`.
    unsafe {
        match b.Type {
            D3D12_RESOURCE_BARRIER_TYPE_TRANSITION => {
                [raw(b.Anonymous.Transition.pResource.as_ref()), None]
            }
            D3D12_RESOURCE_BARRIER_TYPE_ALIASING => [
                raw(b.Anonymous.Aliasing.pResourceBefore.as_ref()),
                raw(b.Anonymous.Aliasing.pResourceAfter.as_ref()),
            ],
            D3D12_RESOURCE_BARRIER_TYPE_UAV => [raw(b.Anonymous.UAV.pResource.as_ref()), None],
            _ => [None, None],
        }
    }
}

impl std::ops::Deref for Rec {
    type Target = ID3D12GraphicsCommandList;

    fn deref(&self) -> &ID3D12GraphicsCommandList {
        if self.any.load(Relaxed) {
            self.flush();
        }
        // SAFETY: no concurrent `swap_list` while recording commands.
        unsafe { &*self.list.get() }
    }
}
