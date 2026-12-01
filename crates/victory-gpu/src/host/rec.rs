//! A host list's D3D12 list, with barrier calls joined
//! (`VICTORY_JOIN_BARRIERS=1`; off by default; A/B-able with
//! `VICTORY_AB=<s>,VICTORY_JOIN_BARRIERS`).
//!
//! The state changes the host asks for (`crate::list::ensure_state`, the
//! aliasing before a texture's first upload) and the title's own barriers
//! wait here instead of going to the list at once; they go, in the order
//! they were asked for, in one call, at the next use of the list for
//! anything else. Every use goes through [`Rec`]'s `Deref`, so nothing is
//! recorded before a barrier asked for earlier. In a replay of capture
//! replay5 joining the calls that had no work between them saved 2.4 ms of
//! 79.5 (2,490 calls joined, 1,619 of them a texture's state change after
//! its upload followed by the next texture's aliasing).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;

/// Whether barriers are held now (`VICTORY_JOIN_BARRIERS=1`, or its phase
/// of `VICTORY_AB`).
pub(crate) fn on() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_JOIN_BARRIERS") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_JOIN_BARRIERS").is_some_and(|v| v == "1"))
}

/// Barriers held. Their resources are borrowed: the list's states hold the
/// textures (`HostList::transition`), and the title's barriers name what
/// the title keeps alive until the list has run.
struct Held(Vec<D3D12_RESOURCE_BARRIER>);

// SAFETY: borrowed interface pointers of free-threaded objects.
unsafe impl Send for Held {}

/// Since the last frame-rate line: barrier calls asked for while held,
/// calls made of them, and transitions joined or removed.
pub(crate) static STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

pub(crate) struct Rec {
    list: ID3D12GraphicsCommandList,
    any: AtomicBool,
    held: Mutex<Held>,
}

impl Rec {
    pub(crate) fn new(list: ID3D12GraphicsCommandList) -> Self {
        Self { list, any: AtomicBool::new(false), held: Mutex::new(Held(Vec::new())) }
    }

    /// Records `barriers` now, or holds them for the next use of the list.
    ///
    /// # Safety
    /// As `ResourceBarrier`'s: an open list, live resources.
    pub(crate) unsafe fn barriers(&self, barriers: &[D3D12_RESOURCE_BARRIER]) {
        if barriers.is_empty() {
            return;
        }
        if !on() {
            // (What was held while it was on goes first.)
            if self.any.load(Relaxed) {
                self.flush();
            }
            // SAFETY: the caller's.
            unsafe { self.list.ResourceBarrier(barriers) };
            return;
        }
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        if barriers.len() == 1 && coalesce(&mut held.0, &barriers[0]) {
            STATS[0].fetch_add(1, Relaxed);
            STATS[2].fetch_add(1, Relaxed);
            return;
        }
        // A resource whose state changes again: what is held goes first, so
        // that no call holds two changes of one resource.
        if barriers.iter().filter_map(named).any(|r| held.0.iter().filter_map(named).any(|h| h == r)) {
            // SAFETY: as in `flush`.
            unsafe { self.list.ResourceBarrier(&held.0) };
            held.0.clear();
            STATS[1].fetch_add(1, Relaxed);
        }
        // SAFETY: a plain copy of the descriptions; nothing is released
        // through them (their pointers are borrowed, `ManuallyDrop`).
        held.0.extend(barriers.iter().map(|b| unsafe { std::ptr::read(b) }));
        STATS[0].fetch_add(1, Relaxed);
        self.any.store(true, Relaxed);
    }

    /// What is held goes to the list, in one call.
    fn flush(&self) {
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        self.any.store(false, Relaxed);
        if held.0.is_empty() {
            return;
        }
        // SAFETY: the barriers were asked for on this open list, in order;
        // their resources are alive (`Held`).
        unsafe { self.list.ResourceBarrier(&held.0) };
        held.0.clear();
        STATS[1].fetch_add(1, Relaxed);
    }
}

/// Joins a transition to the one held immediately before it. With no work
/// between them, A->B->C is A->C, and A->B->A records nothing.
fn coalesce(held: &mut Vec<D3D12_RESOURCE_BARRIER>, next: &D3D12_RESOURCE_BARRIER) -> bool {
    let Some(last) = held.last_mut() else {
        return false;
    };
    let Some(resource) = named(next) else {
        return false;
    };
    if named(last) != Some(resource)
        || last.Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION
        || next.Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION
        || last.Flags != D3D12_RESOURCE_BARRIER_FLAG_NONE
        || next.Flags != D3D12_RESOURCE_BARRIER_FLAG_NONE
    {
        return false;
    }
    // SAFETY: both barriers were just identified as transitions.
    let joined = unsafe { joined_transition(&last.Anonymous.Transition, &next.Anonymous.Transition) };
    match joined {
        Some(None) => {
            held.pop();
        }
        Some(Some(after)) => {
            // SAFETY: `last` is a transition, checked above.
            unsafe { (*last.Anonymous.Transition).StateAfter = after };
        }
        None => return false,
    }
    true
}

fn joined_transition(
    old: &D3D12_RESOURCE_TRANSITION_BARRIER,
    new: &D3D12_RESOURCE_TRANSITION_BARRIER,
) -> Option<Option<D3D12_RESOURCE_STATES>> {
    if old.Subresource != new.Subresource || old.StateAfter != new.StateBefore
    {
        return None;
    }
    Some((old.StateBefore != new.StateAfter).then_some(new.StateAfter))
}

/// The resource a state change or aliasing names (its interface pointer).
fn named(b: &D3D12_RESOURCE_BARRIER) -> Option<usize> {
    // SAFETY: the union's member is the one `Type` says; a pointer read.
    unsafe {
        let p: Option<&ID3D12Resource> = match b.Type {
            D3D12_RESOURCE_BARRIER_TYPE_TRANSITION => b.Anonymous.Transition.pResource.as_ref(),
            D3D12_RESOURCE_BARRIER_TYPE_ALIASING => b.Anonymous.Aliasing.pResourceAfter.as_ref(),
            _ => None,
        };
        p.map(|r| windows::core::Interface::as_raw(r) as usize)
    }
}

impl std::ops::Deref for Rec {
    type Target = ID3D12GraphicsCommandList;

    /// The list, with what is held recorded first.
    fn deref(&self) -> &ID3D12GraphicsCommandList {
        if self.any.load(Relaxed) {
            self.flush();
        }
        &self.list
    }
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    let [asked, made, joined] = [0, 1, 2].map(|i| STATS[i].swap(0, Relaxed) as f64 / frames);
    if asked > 0.0 {
        tracing::info!(
            "barrier calls per frame (VICTORY_JOIN_BARRIERS): {asked:.0} asked for, {made:.0} made of them; {joined:.0} transitions joined or removed"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transition(before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_TRANSITION_BARRIER {
        D3D12_RESOURCE_TRANSITION_BARRIER {
            StateBefore: before,
            StateAfter: after,
            ..Default::default()
        }
    }

    #[test]
    fn adjacent_transitions_join_and_cancel() {
        let target = D3D12_RESOURCE_STATE_RENDER_TARGET;
        let read = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        let unordered = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        assert_eq!(joined_transition(&transition(target, read), &transition(read, unordered)), Some(Some(unordered)));
        assert_eq!(joined_transition(&transition(target, read), &transition(read, target)), Some(None));
    }

    #[test]
    fn only_unbroken_plain_transitions_join() {
        let target = D3D12_RESOURCE_STATE_RENDER_TARGET;
        let read = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        let unordered = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        assert_eq!(joined_transition(&transition(target, read), &transition(unordered, target)), None);
        let mut subresource = transition(read, target);
        subresource.Subresource = 1;
        assert_eq!(joined_transition(&transition(target, read), &subresource), None);
    }
}
