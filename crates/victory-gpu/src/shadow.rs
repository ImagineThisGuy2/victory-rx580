//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: read-only
//! guards and the runtime's reports), all of it where the memory is not the
//! runtime's. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! The ranges brought up to date are those draws are known to read (vertex
//! and index buffer views, constant buffers in tables, root descriptors,
//! buffer views in tables) and, for shaders that index the heap
//! themselves, every buffer range the heap's views reach
//! (`crate::bindless`).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
use crate::watch::PAGE;

/// CPU-side backing for VRAM-resident [`Shadow`] copies (`alloc_zeroed` pages
/// demand-committed by the OS, avoiding extra D3D12 `L0` WC heap resources;
/// Marvisak PR #3312).
pub(crate) struct CpuMem {
    ptr: *mut u8,
    layout: Option<std::alloc::Layout>,
    _shared: Option<ID3D12Resource>,
}

// SAFETY: page-backed process memory owned via Arc; accessed by Shadow's synchronized paths.
unsafe impl Send for CpuMem {}
// SAFETY: as above.
unsafe impl Sync for CpuMem {}

impl CpuMem {
    fn new(size: u64) -> Option<Arc<Self>> {
        let layout = std::alloc::Layout::from_size_align(size.max(1) as usize, 64).ok()?;
        // SAFETY: non-zero layout; zeroed by allocator.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            None
        } else {
            Some(Arc::new(Self { ptr, layout: Some(layout), _shared: None }))
        }
    }

    fn wrap_shared(res: ID3D12Resource) -> Arc<Self> {
        Arc::new(Self {
            ptr: std::ptr::null_mut(),
            layout: None,
            _shared: Some(res),
        })
    }

    fn ptr(&self) -> *mut u8 {
        self.ptr
    }
}

impl Drop for CpuMem {
    fn drop(&mut self) {
        if let Some(layout) = self.layout {
            // SAFETY: allocated with `layout` via `alloc_zeroed`.
            unsafe { std::alloc::dealloc(self.ptr, layout) };
        }
    }
}

pub(crate) struct VramCopy {
    pub(crate) dst: ID3D12Resource,
    pub(crate) dst_off: u64,
    pub(crate) src_ptr: usize,
    pub(crate) len: u64,
    pub(crate) _cpu: Arc<CpuMem>,
}

static VRAM_UPLOADS: Mutex<Vec<VramCopy>> = Mutex::new(Vec::new());
static VRAM_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static VRAM_COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Task F `copy_diff` stats: `[checked_bytes, written_bytes, calls, us]`.
static COPY_DIFF_STATS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];
/// Task F `land_fast` stats: `[pages_compared, pages_written, batches, us]`.
static LAND_FAST_STATS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

#[cfg(feature = "diagnostics")]
pub(crate) fn take_copy_diff_stats() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    std::array::from_fn(|i| COPY_DIFF_STATS[i].swap(0, Relaxed))
}

#[cfg(feature = "diagnostics")]
pub(crate) fn take_land_fast_stats() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    std::array::from_fn(|i| LAND_FAST_STATS[i].swap(0, Relaxed))
}

fn land_fast_on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::land_fast() || crate::live::copy_fast()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var_os("VICTORY_LAND_FAST").is_some_and(|v| v == "1")
                || std::env::var_os("VICTORY_COPY_FAST").is_some_and(|v| v == "1")
        })
    }
}

pub(crate) fn vram_shadow_usage() -> (u64, u64) {
    (
        VRAM_BYTES.load(std::sync::atomic::Ordering::Relaxed),
        VRAM_COPIES.load(std::sync::atomic::Ordering::Relaxed),
    )
}

fn try_vram_shadow(size: u64, max_single: u64) -> Option<ID3D12Resource> {
    if size > max_single || !crate::host::vram_shadow_enabled() {
        return None;
    }
    let h = host()?;
    let budget = h.vram_shadow_budget();
    if budget == 0 {
        return None;
    }
    if !crate::host::admit_local_vram(size, true) {
        return None;
    }
    let cur = VRAM_BYTES.load(std::sync::atomic::Ordering::Relaxed);
    if cur + size > budget {
        return None;
    }
    let buf = h.default_uav_buffer(size)?;
    VRAM_BYTES.fetch_add(size, std::sync::atomic::Ordering::Relaxed);
    VRAM_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Some(buf)
}

struct Backing {
    buffer: ID3D12Resource,
    cpu: Arc<CpuMem>,
    vram: bool,
    alloc_size: u64,
    data: *mut u8,
    gpu: u64,
    buffer_width: u64,
    uav_ok: bool,
}

fn alloc_backing(size: u64, max_vram_single: u64, arena_owned: bool, label: impl FnOnce() -> String) -> Option<Backing> {
    let h = host()?;
    let (buffer, cpu, data, vram) = if let Some(v) = try_vram_shadow(size, max_vram_single) {
        let cpu = CpuMem::new(size)?;
        let data = cpu.ptr();
        (v, cpu, data, true)
    } else {
        let (ram, data) = h.shared_buffer(size)?;
        (ram.clone(), CpuMem::wrap_shared(ram), data, false)
    };
    crate::host::name(&buffer, label);
    // SAFETY: a live buffer.
    let (gpu, desc) = unsafe { (buffer.GetGPUVirtualAddress(), buffer.GetDesc()) };
    let uav_ok = desc.Flags.0
        & windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0
        != 0;
    Some(Backing {
        buffer,
        cpu,
        vram,
        alloc_size: if arena_owned { 0 } else { size },
        data,
        gpu,
        buffer_width: desc.Width,
        uav_ok,
    })
}

pub(crate) fn take_vram_uploads() -> Vec<VramCopy> {
    std::mem::take(&mut *VRAM_UPLOADS.lock().unwrap_or_else(|e| e.into_inner()))
}

/// A title buffer's host copy.
pub(crate) struct Shadow {
    pub(crate) buffer: ID3D12Resource,
    cpu: Arc<CpuMem>,
    vram: bool,
    alloc_size: u64,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// The pages changed since the copy took them (none: the memory is not
    /// the runtime's, copied whole each time).
    tracked: Option<crate::watch::Tracked>,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy. Refcounted so overlapping
    /// identical ranges across multiple in-flight submissions (`late_wait=1`)
    /// stay pending until all flights settle.
    pending: Mutex<std::collections::HashMap<(usize, usize), u32>>,
    /// The copy's bytes before the submission ran where its shaders write:
    /// what the GPU wrote differs. Disjoint segments (offset, bytes) in
    /// order, and the 64 KiB pieces (by title address) already compared.
    before: Mutex<Snapshot>,
    /// Its first bit in the buffer views' written-pages bitmap, one per
    /// 64 KiB title page it touches (tracked memory only): writes through
    /// views of it are marked there ([`Shadow::mark_entry`]).
    marks: Option<u32>,
    /// Where it starts in `buffer` (0 but for copies sharing a buffer), and
    /// the run of the shared buffer it holds ([`Arena`]), given back when it
    /// goes.
    base: u64,
    slice: Option<Slice>,
    /// Cached `buffer.GetDesc().Width` and `ALLOW_UNORDERED_ACCESS` flag
    /// (immutable after creation, avoids COM `GetDesc()` per view creation).
    buffer_width: u64,
    uav_ok: bool,
    /// (rx580) When it was last handed out ([`stamp`]): idle loose windows
    /// are let go ([`let_go_idle`]).
    used: std::sync::atomic::AtomicU64,
}

/// Snapshot segments (offset, bytes) and the pieces compared.
type Snapshot = (Vec<(usize, Vec<u8>)>, std::collections::HashSet<usize>);

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// An empty buffer with room for `n` bytes, from the pool if it has one.
fn pooled(n: usize) -> Vec<u8> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let fit = pool
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= n)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let mut v = match fit {
        Some(i) => pool.swap_remove(i),
        None => Vec::with_capacity(n),
    };
    v.clear();
    v
}

/// Returns a snapshot buffer to the pool, which keeps the largest up to
/// [`POOL_BYTES`] in all: a world submission snapshots several copies, and
/// fresh buffers cost a page fault per 4 KiB touched (millions per frame).
fn give_back(v: Vec<u8>) {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.push(v);
    pool.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
    let mut total = 0;
    pool.retain(|v| {
        total += v.capacity();
        total <= POOL_BYTES
    });
}

/// Snapshot memory kept for reuse.
const POOL_BYTES: usize = 512 << 20;

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Cached width in bytes of the backing host D3D12 buffer.
    #[inline]
    pub(crate) fn buffer_width(&self) -> u64 {
        self.buffer_width
    }

    /// Whether the backing host D3D12 buffer allows unordered access views.
    #[inline]
    pub(crate) fn uav_ok(&self) -> bool {
        self.uav_ok
    }

    /// `n` dwords of the copy at title address `address` (tests).
    #[cfg(test)]
    pub(crate) fn read_host(&self, address: u64, n: usize) -> Vec<u32> {
        let at = (address - self.start) as usize;
        assert!(at + 4 * n <= self.len as usize);
        if self.vram
            && let Some(h) = host()
        {
            h.flush_test_vram_uploads();
            // SAFETY: `self.data.add(at)` is valid for `4 * n` bytes.
            h.test_readback_buffer(&self.buffer, self.base + at as u64, unsafe { self.data.add(at) }, (4 * n) as u64);
        }
        // SAFETY: inside the mapping (checked); the GPU is done with it.
        unsafe { std::slice::from_raw_parts(self.data.add(at).cast::<u32>(), n).to_vec() }
    }

    /// Writes `bytes` into the copy at title address `address`, as shaders
    /// do (tests).
    #[cfg(test)]
    pub(crate) fn write_host(&self, address: u64, bytes: &[u8]) {
        let at = (address - self.start) as usize;
        assert!(at + bytes.len() <= self.len as usize);
        // SAFETY: inside the mapping (checked).
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.data.add(at), bytes.len()) };
        if self.vram
            && let Some(h) = host()
        {
            h.flush_test_vram_uploads();
            h.test_upload_buffer(&self.buffer, self.base + at as u64, bytes.as_ptr(), bytes.len() as u64);
        }
    }

    /// Up to 64 bytes of the copy at title address `address`, as floats, and
    /// which copy it is (diagnostics: what shaders see there).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn peek(&self, address: u64, len: u64) -> String {
        let at = address.saturating_sub(self.start) as usize;
        let n = (len.min(64) as usize).min((self.len as usize).saturating_sub(at)) / 4;
        // SAFETY: inside the mapping (checked); a racing GPU write only makes
        // the logged value stale.
        let v = unsafe { std::slice::from_raw_parts(self.data.add(at).cast::<f32>(), n) };
        format!("copy {:#x}+{:#x} {v:?}", self.start, self.len)
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start + self.base
    }

    /// Where the title memory it copies starts, and its length.
    pub(crate) fn range(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// Host pointer to the 64 KiB page `page` (page index) inside this copy,
    /// if the entire 64 KiB page lies within `[self.start, self.start + self.len)`.
    pub(crate) fn page_host_ptr(&self, page: usize) -> Option<*const u8> {
        let page_addr = page.checked_mul(PAGE)?;
        let page_end = page_addr.checked_add(PAGE)?;
        let start = self.start as usize;
        let end = (self.start + self.len) as usize;
        if page_addr >= start && page_end <= end {
            // SAFETY: `[page_addr - start, page_end - start)` lies within `self.data`.
            Some(unsafe { self.data.add(page_addr - start) })
        } else {
            None
        }
    }

    /// Whether 64 KiB page index `page` is currently marked changed in this copy's tracker.
    pub(crate) fn page_changed(&self, page: usize) -> bool {
        self.tracked.as_ref().is_none_or(|t| t.changed(page))
    }

    /// Number of currently dirty 64 KiB pages in this copy (O(1) lock-free when clean).
    pub(crate) fn dirty_pages(&self) -> usize {
        match &self.tracked {
            Some(t) => t.dirty_pages(),
            None => self.len.div_ceil(PAGE as u64) as usize,
        }
    }

    /// Byte range `[from, to)` covering up to `max_pages` dirty pages of this copy.
    pub(crate) fn dirty_slice(&self, max_pages: usize) -> Option<(usize, usize)> {
        match &self.tracked {
            Some(t) => t.dirty_slice(max_pages),
            None => {
                let len = (self.len as usize).min(max_pages.saturating_mul(PAGE));
                (len > 0).then_some((self.start as usize, self.start as usize + len))
            }
        }
    }

    /// After a submission whose shaders wrote title memory at addresses they
    /// computed (`crate::memory`), somewhere in the 64 KiB page at `page`:
    /// the bytes of the page (cut to the copy) that differ from title memory
    /// go back into it, when the title has not written the page since the
    /// copy took it (then title memory is the copy as it was before the
    /// submission, and what differs is what the GPU wrote). Returns the
    /// bytes written; a page the title wrote meanwhile keeps the title's
    /// bytes (logged once).
    // shortcut: a page the copy holds only in part (at its ends) has no
    // "copied" mark and is compared without the title-write check.
    pub(crate) fn copy_back_page(&self, page: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (page.max(start), (page + PAGE).min(end));
        if from >= to {
            return 0;
        }
        if let Some(t) = &self.tracked
            && t.changed(page / PAGE)
        {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    page = format_args!("{page:#x}"),
                    "the title and translated shaders both wrote a page of title memory in one submission: the title's bytes kept (logged once)"
                )
            });
            return 0;
        }
        let n = to - from;
        // SAFETY: inside the mapping; only the submitting thread writes it.
        let host = unsafe { std::slice::from_raw_parts(self.data.add(from - start), n) };
        let mut title = vec![0u8; n];
        if !crate::host::read_into(from as *const u8, &mut title) || title == host {
            return 0;
        }
        {
            let _writing = crate::watch::writing(from, n);
            crate::host::write_mapped(from as *mut u8, host.as_ptr(), n);
        }
        // Our write is not the title's: the copy holds the page as it is.
        if let Some(t) = &self.tracked {
            t.taken(&[page / PAGE]);
        }
        n
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let len = len.min(self.start + self.len - address);
        list.defer_refresh(self, address as usize, len as usize);
    }

    fn new(b: Backing, start: u64, len: u64) -> Arc<Shadow> {
        Shadow::new_at(b, start, len, None)
    }

    /// [`Shadow::new`] of a copy in a run of a shared buffer (`b.data` and
    /// `b.gpu` are the run's).
    fn new_at(b: Backing, start: u64, len: u64, slice: Option<Slice>) -> Arc<Shadow> {
        let tracked = crate::watch::track_copy(start as usize, len as usize, true);
        Shadow::new_inner(b, start, len, slice, tracked)
    }

    /// Fast constructor for [`exact`] copies inside an [`Arena`] chunk: skips
    /// `GetDesc()` (cached on the chunk) and reuses `parent`'s classified
    /// runtime pages when `exact_parent_pages` is enabled (avoiding per-copy
    /// `GetWriteWatch` / `VirtualQuery` kernel syscalls).
    fn new_exact(b: Backing, start: u64, len: u64, slice: Slice, parent: &Shadow) -> Arc<Shadow> {
        let tracked = if exact_parent_pages_on() {
            crate::watch::track_copy_from_parent(start as usize, len as usize, parent.tracked.as_ref())
        } else {
            crate::watch::track_copy(start as usize, len as usize, true)
        };
        Shadow::new_inner(b, start, len, Some(slice), tracked)
    }

    fn new_inner(
        b: Backing,
        start: u64,
        len: u64,
        slice: Option<Slice>,
        tracked: Option<crate::watch::Tracked>,
    ) -> Arc<Shadow> {
        let marks = tracked.as_ref().and_then(|_| marks().take(pages(start, len)));
        let shadow = Arc::new(Shadow {
            buffer: b.buffer,
            cpu: b.cpu,
            vram: b.vram,
            alloc_size: b.alloc_size,
            data: b.data,
            gpu: b.gpu,
            start,
            len,
            tracked,
            pending: Mutex::default(),
            before: Mutex::default(),
            marks,
            base: slice.map_or(0, |s| s.offset),
            slice,
            buffer_width: b.buffer_width,
            uav_ok: b.uav_ok,
            used: std::sync::atomic::AtomicU64::new(stamp()),
        });
        if let Some(base) = marks {
            self::marks().owners.insert(base, Arc::downgrade(&shadow));
        }
        if slice.is_none() {
            LIVE[0].fetch_add(len, std::sync::atomic::Ordering::Relaxed);
            LIVE[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        shadow
    }

    /// The view-mark entry (`victory_shader::emit`, "Write marks") of a
    /// view of this copy whose first byte is at title address `start`: the
    /// bit of that byte's page and its offset in the page. None where
    /// writes through it are not marked (memory not tracked, or no bits
    /// left): such views declare what they write ([`Shadow::gpu_writes`]).
    pub(crate) fn mark_entry(&self, start: u64) -> Option<(u32, u32)> {
        let base = self.marks?;
        let page = (start >> 16).checked_sub(self.start >> 16)?;
        Some((base + u32::try_from(page).ok()?, (start & 0xFFFF) as u32))
    }

    /// Whether writes through views of this copy are marked.
    pub(crate) fn marked(&self) -> bool {
        self.marks.is_some()
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    ///
    /// `marked`: the shaders mark the pages they write through this copy's
    /// views (`victory_shader::emit`, "Write marks"): no snapshot then, only
    /// the pages they marked are compared ([`Shadow::copy_back_marked`]).
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64, marked: bool) {
        let len = len.min(self.left(address));
        list.defer_gpu_write(self, address as usize, len as usize, marked && self.marked());
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// per copy and submission, segments covering the ranges the submission
    /// declares (the world declares overlapping views of its 174 MB heap
    /// dozens of times; one segment over all of them copied most of the
    /// heap), in reused memory (fresh snapshots cost ~2.3 million page
    /// faults per world frame).
    ///
    /// With `marked`, nothing is kept: the pages are armed instead, so that
    /// a title write there before the copy-back keeps the page's bytes from
    /// before it ([`crate::watch::Tracked::arm`]).
    pub(crate) fn writing(&self, address: usize, len: usize, marked: bool) {
        *self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry((address, address + len))
            .or_insert(0) += 1;
        if marked && let Some(t) = &self.tracked {
            t.arm(address, address + len);
            return;
        }
        let (from, to) = self.inside(address, len);
        if from >= to {
            return;
        }
        // SAFETY: inside the mapping.
        let host = |a: usize, b: usize| unsafe { std::slice::from_raw_parts(self.data.add(a), b - a) };
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let segments = &mut before.0;
        // The segments the range overlaps or touches.
        let first = segments.partition_point(|(at, bytes)| at + bytes.len() < from);
        let last = first + segments[first..].iter().take_while(|(at, _)| *at <= to).count();
        if let [(at, bytes)] = &segments[first..last]
            && *at <= from
            && to <= at + bytes.len()
        {
            return;
        }
        let start = segments.get(first).filter(|_| first < last).map_or(from, |s| s.0.min(from));
        let end = segments[first..last].last().map_or(to, |(at, bytes)| (at + bytes.len()).max(to));
        #[cfg(feature = "diagnostics")]
        let _timed = crate::watch::Timed(std::time::Instant::now(), crate::copystat::C::SnapshotUs);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::SnapshotBytes, (end - start) as u64);
        #[cfg(feature = "diagnostics")]
        crate::copystat::snapshot(self.start, self.len, (end - start) as u64);
        // Parts newly covered from the copy, the rest as it was taken.
        let mut grown = pooled(end - start);
        let mut at = start;
        for (taken, bytes) in segments.drain(first..last) {
            grown.extend_from_slice(host(at, taken));
            grown.extend_from_slice(&bytes);
            at = taken + bytes.len();
            give_back(bytes);
        }
        grown.extend_from_slice(host(at, end));
        segments.insert(first, (start, grown));
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). Returns the bytes
    /// written.
    pub(crate) fn copy_back(&self, address: usize, len: usize) -> usize {
        self.copy_back_or_not(address, len, true, 1)
    }

    pub(crate) fn copy_back_count(&self, address: usize, len: usize, count: u32) -> usize {
        self.copy_back_or_not(address, len, true, count)
    }

    /// After the submission ran: what its shaders wrote in the range stays
    /// in the copy and does not go into title memory (they computed it
    /// from memory with no copy, `crate::memory`).
    pub(crate) fn keep_writes(&self, address: usize, len: usize) {
        self.copy_back_or_not(address, len, false, 1);
    }

    pub(crate) fn keep_writes_count(&self, address: usize, len: usize, count: u32) {
        self.copy_back_or_not(address, len, false, count);
    }

    /// Task L (`copy_fast=1`): for an unmarked withheld range (`marked == false`),
    /// compares `self.data` against the existing pre-GPU `before` snapshot in 64 KiB
    /// pieces and calls `crate::memory::drop_withheld` ONLY for pieces where the GPU
    /// actually changed bytes (instead of retaking the entire 40 MB snapshot range).
    pub(crate) fn keep_writes_diff_count(&self, address: usize, len: usize, count: u32) {
        let mut to_drop: Vec<(usize, usize)> = Vec::new();
        let mut had_snapshot = false;
        {
            let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
            let (from, to) = self.inside(address, len);
            let start = self.start as usize;
            if let Some((taken, before)) =
                snapshot.0.iter().find(|(at, bytes)| *at <= from && to <= at + bytes.len())
                && from < to
            {
                had_snapshot = true;
                let before = &before[from - taken..to - taken];
                const PIECE: usize = 64 << 10;
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    // SAFETY: inside the mapping; GPU finished this submission.
                    let host = unsafe { std::slice::from_raw_parts(self.data.add(at), n) };
                    let old = &before[at - from..at - from + n];
                    if host != old {
                        match to_drop.last_mut() {
                            Some((a, l)) if *a + *l == start + at => *l += n,
                            _ => to_drop.push((start + at, n)),
                        }
                    }
                    at += n;
                }
            }
        }
        self.copy_back_or_not(address, len, false, count);
        if had_snapshot {
            for (a, n) in to_drop {
                crate::memory::drop_withheld(a, n);
            }
        } else {
            crate::memory::drop_withheld(address, len);
        }
    }

    fn copy_back_or_not(&self, address: usize, len: usize, back: bool, count: u32) -> usize {
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let (segments, compared) = &mut *snapshot;
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        if let Some((taken, before)) = segments.iter().find(|(at, bytes)| *at <= from && to <= at + bytes.len())
            && back
            && from < to
        {
            let before = &before[from - taken..to - taken];
            #[cfg(feature = "diagnostics")]
            let _timed = crate::watch::Timed(std::time::Instant::now(), crate::copystat::C::CompareUs);
            // By 64 KiB piece: the copy compared with its bytes before the
            // submission, title memory read only where the GPU wrote.
            const PIECE: usize = 64 << 10;
            let mut pieces: Vec<(usize, usize)> = Vec::with_capacity((to - from).div_ceil(PIECE));
            let mut at = from;
            while at < to {
                let n = (PIECE - (start + at) % PIECE).min(to - at);
                // A whole piece is compared once per submission, whichever
                // declared ranges overlap it: then what the GPU wrote there
                // went back.
                if n == PIECE && !compared.insert(start + at) {
                    at += n;
                    continue;
                }
                pieces.push((at, n));
                at += n;
            }
            let total_bytes: u64 = pieces.iter().map(|&(_, n)| n as u64).sum();
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::CompareBytes, total_bytes);
            let _ = total_bytes;
            // Find which pieces actually differ from `before` (usually 0 pieces).
            // Parallelize across worker threads when >= 256 KiB (4+ pieces);
            // `self.before` is locked and the GPU is done with `self.data`, so
            // read-only comparison across disjoint pieces is race-free.
            let changed_pieces: Vec<(usize, usize)> = if pieces.len() >= 4 {
                let data_addr = self.data as usize;
                let dirty: Vec<std::sync::atomic::AtomicBool> =
                    (0..pieces.len()).map(|_| std::sync::atomic::AtomicBool::new(false)).collect();
                let check = |i: usize| {
                    let (at, n) = pieces[i];
                    // SAFETY: inside the mapping; read-only while `self.before` is held and GPU is done.
                    let host = unsafe { std::slice::from_raw_parts((data_addr as *const u8).add(at), n) };
                    let old = &before[at - from..at - from + n];
                    if host != old {
                        dirty[i].store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                };
                if crate::texture::work_pool_threads() >= 2 {
                    crate::texture::in_parallel_work(pieces.len(), 1, check);
                } else {
                    crate::texture::in_parallel(pieces.len(), check);
                }
                pieces
                    .into_iter()
                    .enumerate()
                    .filter_map(|(i, p)| dirty[i].load(std::sync::atomic::Ordering::Relaxed).then_some(p))
                    .collect()
            } else {
                pieces
                    .into_iter()
                    .filter(|&(at, n)| {
                        // SAFETY: inside the mapping; read-only check.
                        let host = unsafe { std::slice::from_raw_parts(self.data.add(at), n) };
                        let old = &before[at - from..at - from + n];
                        host != old
                    })
                    .collect()
            };
            let mut synced = Vec::new();
            if !changed_pieces.is_empty() {
                let mut title = vec![0u8; PIECE];
                for (at, n) in changed_pieces {
                    // SAFETY: inside the mapping; only the submitting thread
                    // writes it.
                    let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                    let old = &before[at - from..at - from + n];
                    let title = &mut title[..n];
                    if crate::host::read_into((start + at) as *const u8, title) {
                        // Title memory with the GPU's bytes put in; the copy
                        // takes the title's bytes in turn.
                        if merge_gpu_writes(title, host, old) {
                            let _writing = crate::watch::writing(start + at, n);
                            crate::host::write_mapped((start + at) as *mut u8, title.as_ptr(), n);
                            written += n;
                        }
                        synced.push((start + at) / PAGE);
                    }
                }
            }
            // Pages made equal to title memory are current in the copy, so
            // our own write is not taken for the title's; others keep what
            // they had (a title write there shows at the next refresh).
            if !synced.is_empty()
                && let Some(t) = &self.tracked
            {
                let (first, last) = ((start + from).div_ceil(PAGE), (start + to) / PAGE);
                let whole: Vec<usize> = synced.into_iter().filter(|p| (first..last).contains(p)).collect();
                if !whole.is_empty() {
                    t.taken(&whole);
                }
            }
        }
        // Every submitted step that declared the range is done with it (or
        // decrement refcount across multi-flight batches), and the snapshot
        // clears with the last range.
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if let std::collections::hash_map::Entry::Occupied(mut e) =
            pending.entry((address, address + len))
        {
            if *e.get() <= count {
                e.remove();
            } else {
                *e.get_mut() -= count;
            }
        }
        if pending.is_empty() {
            compared.clear();
            for (_, bytes) in segments.drain(..) {
                give_back(bytes);
            }
            if let Some(t) = &self.tracked {
                t.disarm();
            }
        }
        written
    }

    /// After a submission whose shaders marked the 64 KiB title page at
    /// `page` as written through views of this copy: the bytes they changed
    /// go into title memory, and the copy takes the title's others. What
    /// they changed is what differs from the copy's bytes before the
    /// submission: title memory where the title has not written the page
    /// since the copy took it, else what the page held when the title first
    /// wrote it ([`crate::watch::Tracked::saved`], if the page was armed).
    /// Returns the bytes written.
    // shortcut: a page the title wrote that was not armed (a write through
    // the heap's views no list declared) keeps the title's bytes, losing
    // the shaders' there (counted).
    pub(crate) fn copy_back_marked(&self, page: usize) -> usize {
        let Some(t) = &self.tracked else {
            return 0;
        };
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (page.max(start), (page + PAGE).min(end));
        if from >= to {
            return 0;
        }
        // Our own write below must not save the page for this copy again.
        t.unarm(page / PAGE);
        let saved = t.saved(page / PAGE);
        if saved.is_none() && t.changed(page / PAGE) {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::MarkedKept, 1);
            return 0;
        }
        let n = to - from;
        // SAFETY: inside the mapping; only the submitting thread writes it.
        let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(from - start), n) };
        let mut title = vec![0u8; n];
        if !crate::host::read_into(from as *const u8, &mut title) {
            return 0;
        }
        let written = match &saved {
            // The title's bytes are the copy's from before: what differs is
            // the shaders'.
            None => (*host != title[..]).then_some(host.as_ptr()),
            Some(before) => {
                let before = &before[from - page..to - page];
                merge_gpu_writes(&mut title, host, before).then_some(title.as_ptr())
            }
        };
        if let Some(bytes) = written {
            let _writing = crate::watch::writing(from, n);
            crate::host::write_mapped(from as *mut u8, bytes, n);
        }
        // Equal to title memory now: taken, unless it holds the page in part.
        if from == page && to == page + PAGE {
            t.taken(&[page / PAGE]);
        }
        if let Some(buf) = saved {
            crate::watch::Tracked::recycle_saved(buf);
        }
        written.map_or(0, |_| n)
    }

    /// Whether the title wrote none of the copy's memory since the copy took
    /// it (tracked memory only): [`Shadow::update`] would copy nothing.
    pub(crate) fn clean(&self) -> bool {
        self.tracked.as_ref().is_some_and(crate::watch::Tracked::clean)
    }

    /// Its tracker's bit: `crate::watch::clean_bit` of it is
    /// [`Shadow::clean`] (none for memory that is not tracked: never clean).
    pub(crate) fn dirty_bit(&self) -> Option<u32> {
        self.tracked.as_ref().and_then(crate::watch::Tracked::bit)
    }

    /// Whether the title wrote any page of `[from, to)` since the copy took it
    /// (true if untracked). Used by `late_wait` to check refresh hazards against
    /// in-flight shader writes.
    pub(crate) fn has_dirty_pages_in(&self, from: usize, to: usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return false;
        }
        match &self.tracked {
            Some(t) => t.has_dirty_in(from, to),
            None => true,
        }
    }

    /// Whether an existing pre-GPU snapshot already covers `[address, address + len)`.
    pub(crate) fn snapshot_covers(&self, address: usize, len: usize) -> bool {
        let (from, to) = self.inside(address, len);
        if from >= to {
            return true;
        }
        let before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let segments = &before.0;
        let first = segments.partition_point(|(at, bytes)| at + bytes.len() < from);
        segments
            .get(first)
            .is_some_and(|(at, bytes)| *at <= from && to <= at + bytes.len())
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        if self.clean() {
            return 0;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        let mut busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .keys()
            .copied()
            .filter(|&(a, e)| a < to && e > from)
            .collect();
        if !busy.is_empty() {
            // Around ranges shaders are writing: the gaps, each as below
            // (in the world most submissions have such ranges; copying the
            // gaps whole cost ~1 s per frame). Under them, what the title
            // wrote since it was taken (`update_busy`).
            busy.sort_unstable();
            let (mut at, mut bytes) = (from, 0);
            for (a, e) in busy {
                let (a, e) = (a.max(from), e.min(to));
                if a > at {
                    bytes += self.update_free(at, a);
                }
                if e > a.max(at) {
                    bytes += self.update_busy(a.max(at), e);
                }
                at = at.max(e);
            }
            if at < to {
                bytes += self.update_free(at, to);
            }
            return bytes;
        }
        self.update_free(from, to)
    }

    /// [`Shadow::update`] of `[from, to)` where a list submitted earlier
    /// declared that shaders write. A submission waits for the one before it,
    /// so none of this submission's shaders has run yet: the pages the title
    /// wrote since they were taken are copied as anywhere else. Skipped, the
    /// title's constants there stayed stale for the whole submission (a
    /// dispatch read its sizes as zeros and looped until the device was
    /// removed). The same bytes go into the snapshot `writing` took, so
    /// copy-back neither takes them for the GPU's nor puts them back over a
    /// later title write.
    fn update_busy(&self, from: usize, to: usize) -> usize {
        let Some(t) = &self.tracked else {
            return 0;
        };
        let runs = t.take(from, to);
        if runs.is_empty() {
            return 0;
        }
        let start = self.start as usize;
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut copied = 0;
        for (a, b) in runs {
            copied += self.copy(a, b);
            let (a, b) = (a - start, b - start);
            for (at, bytes) in before.0.iter_mut() {
                let (s, e) = ((*at).max(a), (*at + bytes.len()).min(b));
                if s < e {
                    // SAFETY: inside the mapping.
                    let host = unsafe { std::slice::from_raw_parts(self.data.add(s), e - s) };
                    bytes[s - *at..e - *at].copy_from_slice(host);
                }
            }
        }
        copied
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes: the pages changed since taken, or all of it where the
    /// memory is not tracked.
    fn update_free(&self, from: usize, to: usize) -> usize {
        if let Some(t) = &self.tracked {
            #[cfg(feature = "diagnostics")]
            let started = std::time::Instant::now();
            let (runs, unmapped) = t.take_split(from, to);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::WatchUs, started.elapsed().as_micros() as u64);
            // Cut to the range: next to it shaders may be writing the copy.
            let runs_bytes: usize = runs.iter().map(|&(a, b)| b.saturating_sub(a)).sum();
            let mut copied: usize = if crate::texture::work_pool_threads() >= 2
                && runs.len() >= 2
                && runs_bytes >= (256 << 10)
            {
                let sum = std::sync::atomic::AtomicUsize::new(0);
                crate::texture::in_parallel_work(runs.len(), 1, |i| {
                    let (a, b) = runs[i];
                    sum.fetch_add(self.copy(a, b), std::sync::atomic::Ordering::Relaxed);
                });
                sum.load(std::sync::atomic::Ordering::Relaxed)
            } else {
                runs.into_iter().map(|(a, b)| self.copy(a, b)).sum()
            };
            for (a, b) in unmapped {
                // SAFETY: inside the mapping (`take_split` cuts to the buffer).
                unsafe { self.data.add(a - self.start as usize).write_bytes(0, b - a) };
                self.queue_vram_upload((a - self.start as usize) as u64, (b - a) as u64);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::Unmapped, (b - a) as u64);
            }
            // Parts on memory that is not the runtime's: whole, as below.
            for (a, b) in t.untracked(from, to) {
                #[cfg(feature = "diagnostics")]
                let started = std::time::Instant::now();
                copied += self.copy(a, b);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::WholeBytes, (b - a) as u64);
                    add(C::WholeUs, started.elapsed().as_micros() as u64);
                }
            }
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::Watches, 1);
                add(C::Checked, (to - from) as u64);
                add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
            }
            return copied;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        self.copy(from, to);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::WholeBytes, (to - from) as u64);
            add(C::WholeUs, started.elapsed().as_micros() as u64);
        }
        to - from
    }

    pub(crate) fn vram_readback(&self) -> Option<(usize, u64, u64, u64)> {
        self.vram.then_some((self.data as usize, self.base, self.start, self.len))
    }

    fn queue_vram_upload(&self, off: u64, len: u64) {
        if self.vram && len > 0 {
            VRAM_UPLOADS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(VramCopy {
                    dst: self.buffer.clone(),
                    dst_off: self.base + off,
                    // SAFETY: `off` is inside `[0, self.len)` of `self.data`.
                    src_ptr: unsafe { self.data.add(off as usize) } as usize,
                    len,
                    _cpu: self.cpu.clone(),
                });
        }
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    fn copy(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        let len = to.saturating_sub(from);
        if len == 0 {
            return 0;
        }
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        #[cfg(target_arch = "x86_64")]
        if crate::safecopy::copy_diff_on()
            && (self.vram || crate::host::host().is_none_or(|h| h.copies_cached()))
        {
            let started = std::time::Instant::now();
            if self.vram {
                // Upload only 4 KiB sub-ranges that actually changed.
                const CHUNK: usize = 4096;
                let mut off = 0usize;
                let mut total_written = 0usize;
                let mut pending_run: Option<(usize, usize)> = None;
                let mut ok = true;
                while off < len {
                    let n = CHUNK.min(len - off);
                    // SAFETY: inside `self.data`, handler installed by `copy_diff_on()`.
                    match unsafe {
                        crate::safecopy::copy_diff(
                            at.add(off),
                            (from + off) as *const u8,
                            n,
                        )
                    } {
                        Some(w) => {
                            if w > 0 {
                                total_written += w;
                                match pending_run {
                                    Some((a, b)) if b == off => pending_run = Some((a, off + n)),
                                    Some((a, b)) => {
                                        self.queue_vram_upload((from - start + a) as u64, (b - a) as u64);
                                        pending_run = Some((off, off + n));
                                    }
                                    None => pending_run = Some((off, off + n)),
                                }
                            }
                            off += n;
                        }
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    if let Some((a, b)) = pending_run {
                        self.queue_vram_upload((from - start + a) as u64, (b - a) as u64);
                    }
                    let us = started.elapsed().as_micros() as u64;
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::MoveUs, us);
                    COPY_DIFF_STATS[0].fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
                    COPY_DIFF_STATS[1].fetch_add(total_written as u64, std::sync::atomic::Ordering::Relaxed);
                    COPY_DIFF_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    COPY_DIFF_STATS[3].fetch_add(us, std::sync::atomic::Ordering::Relaxed);
                    return total_written;
                }
                if let Some((a, b)) = pending_run {
                    self.queue_vram_upload((from - start + a) as u64, (b - a) as u64);
                }
                // Fall back to safe page-by-page copy for the unmapped tail.
                let rem_from = from + off;
                let rem_len = len - off;
                crate::host::copy_mapped(unsafe { at.add(off) }, rem_from as *const u8, rem_len, false);
                self.queue_vram_upload((rem_from - start) as u64, rem_len as u64);
                return total_written + rem_len;
            } else {
                // SAFETY: inside `self.data`, handler installed by `copy_diff_on()`.
                if let Some(written) =
                    unsafe { crate::safecopy::copy_diff(at, from as *const u8, len) }
                {
                    let us = started.elapsed().as_micros() as u64;
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::MoveUs, us);
                    COPY_DIFF_STATS[0].fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
                    COPY_DIFF_STATS[1].fetch_add(written as u64, std::sync::atomic::Ordering::Relaxed);
                    COPY_DIFF_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    COPY_DIFF_STATS[3].fetch_add(us, std::sync::atomic::Ordering::Relaxed);
                    return written;
                }
            }
        }
        crate::host::copy_mapped(at, from as *const u8, len, false);
        self.queue_vram_upload((from - start) as u64, len as u64);
        len
    }
}

/// (rx580) Live copies of title memory in buffers of their own (bytes,
/// count), and of those the loose windows (bytes, count; never freed):
/// what grows the host's system-memory GPU use while the world streams.
pub(crate) static LIVE: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

impl Drop for Shadow {
    fn drop(&mut self) {
        if self.slice.is_none() {
            LIVE[0].fetch_sub(self.len, std::sync::atomic::Ordering::Relaxed);
            LIVE[1].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(slice) = self.slice {
            arena().give_back(slice);
        } else if self.vram && self.alloc_size > 0 {
            VRAM_BYTES.fetch_sub(self.alloc_size, std::sync::atomic::Ordering::Relaxed);
            VRAM_COPIES.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(base) = self.marks {
            let mut m = marks();
            m.owners.remove(&base);
            m.give_back(base, pages(self.start, self.len));
        }
    }
}

/// The 64 KiB title pages `[start, start + len)` touches.
fn pages(start: u64, len: u64) -> u32 {
    ((start + len.max(1) - 1) >> 16).saturating_sub(start >> 16) as u32 + 1
}

/// The bits of the buffer views' written-pages bitmap (`victory_shader::
/// emit`, "Write marks"): a run per tracked copy, a bit per title page it
/// touches, for as long as it lives.
#[derive(Default)]
struct Marks {
    /// Free runs below `end`, by first bit: their length.
    free: BTreeMap<u32, u32>,
    /// Bits handed out at some time: those past it are clear.
    end: u32,
    /// The copy holding each run, by its first bit.
    owners: BTreeMap<u32, std::sync::Weak<Shadow>>,
}

static MARKS: Mutex<Marks> = Mutex::new(Marks {
    free: BTreeMap::new(),
    end: 0,
    owners: BTreeMap::new(),
});

fn marks() -> std::sync::MutexGuard<'static, Marks> {
    MARKS.lock().unwrap_or_else(|e| e.into_inner())
}

impl Marks {
    /// A run of `n` bits: its first. None when the bitmap is full (the last
    /// bit takes the marks of offsets past it, so it is never handed out).
    fn take(&mut self, n: u32) -> Option<u32> {
        if let Some((&at, &len)) = self.free.iter().find(|&(_, &len)| len >= n) {
            self.free.remove(&at);
            if len > n {
                self.free.insert(at + n, len - n);
            }
            return Some(at);
        }
        if self.end + n < victory_shader::emit::VIEW_WRITE_BITS {
            self.end += n;
            return Some(self.end - n);
        }
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("no bits left in the views' written-pages bitmap: copies made now declare their shaders' writes"));
        None
    }

    /// The run of `n` bits at `at` is free again (joined to its neighbours).
    fn give_back(&mut self, mut at: u32, mut n: u32) {
        if let Some((&before, &len)) = self.free.range(..at).next_back()
            && before + len == at
        {
            self.free.remove(&before);
            (at, n) = (before, n + len);
        }
        if let Some(len) = self.free.remove(&(at + n)) {
            n += len;
        }
        self.free.insert(at, n);
    }
}

/// The buffer views' written-pages bitmap: the buffer, its mapping (bits
/// as dwords) and host GPU address.
struct Bitmap {
    _buffer: ID3D12Resource,
    vram: Option<ID3D12Resource>,
    bytes: u64,
    data: usize,
    gpu: u64,
}

// SAFETY: D3D12 resources are free-threaded; the mapping is read and cleared
// only between submissions, which run one at a time.
unsafe impl Send for Bitmap {}
// SAFETY: as above.
unsafe impl Sync for Bitmap {}

/// The bitmap of other shaders, or (`memory`) of shaders that use title
/// memory, whose marks go back only while it is not withheld
/// (`crate::memory::withholding`).
fn bitmap(memory: bool) -> Option<&'static Bitmap> {
    static BITMAPS: [std::sync::OnceLock<Option<Bitmap>>; 2] = [const { std::sync::OnceLock::new() }; 2];
    BITMAPS[usize::from(memory)]
        .get_or_init(|| {
            // Written pages, then one read mark per heap index.
            let bits = victory_shader::emit::VIEW_READS + victory_shader::emit::HEAP_VIEWS;
            let bytes = u64::from(bits / 8);
            let h = host()?;
            let (buffer, data) = h.shared_buffer(bytes)?;
            crate::host::name(&buffer, || "views' written pages and read slots".into());
            // SAFETY: our mapped buffer of `bytes` bytes.
            unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
            let vram = (h.vram_shadow_budget() > 0 && crate::host::admit_local_vram(bytes, true))
                .then(|| h.default_uav_buffer(bytes))
                .flatten();
            // SAFETY: a live buffer.
            let gpu = unsafe { vram.as_ref().unwrap_or(&buffer).GetGPUVirtualAddress() };
            Some(Bitmap {
                _buffer: buffer,
                vram,
                bytes,
                data: data as usize,
                gpu,
            })
        })
        .as_ref()
}

pub(crate) fn has_vram_bitmaps() -> bool {
    if !crate::host::vram_shadow_enabled() {
        return false;
    }
    [false, true]
        .into_iter()
        .filter_map(bitmap)
        .any(|b| b.vram.is_some())
}

pub(crate) fn sync_bitmaps_pre(list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList) {
    for b in [false, true].into_iter().filter_map(bitmap) {
        if let Some(vram) = &b.vram {
            // SAFETY: live bitmap buffers of `b.bytes`.
            unsafe { list.CopyBufferRegion(vram, 0, &b._buffer, 0, b.bytes) };
        }
    }
}

pub(crate) fn sync_bitmaps_post(list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList) {
    for b in [false, true].into_iter().filter_map(bitmap) {
        if let Some(vram) = &b.vram {
            // SAFETY: live bitmap buffers of `b.bytes`.
            unsafe { list.CopyBufferRegion(&b._buffer, 0, vram, 0, b.bytes) };
        }
    }
}

/// The host GPU address of the buffer views' written-pages bitmap, for the
/// root UAV of shaders that mark their writes (`memory`: shaders that use
/// title memory, see [`bitmap`]).
pub(crate) fn view_writes(memory: bool) -> Option<u64> {
    bitmap(memory).map(|b| b.gpu)
}

/// Heap slots whose texture views shaders read: the marks seen so far (a
/// slot's stays set in the bitmap until [`forget_read`]), and the slots to
/// clear at the next [`take_reads`].
static READS: Mutex<(Vec<u32>, Vec<u32>)> = Mutex::new((Vec::new(), Vec::new()));

/// After a submission: the heap slots its shaders first read texture views
/// at (`victory_shader::emit`, "Read marks"), each once until
/// [`forget_read`]. Clears the slots forgotten since first.
pub(crate) fn take_reads() -> Vec<u32> {
    let words = (victory_shader::emit::HEAP_VIEWS / 32) as usize;
    let first = (victory_shader::emit::VIEW_READS / 32) as usize;
    // Both bitmaps: shaders that use title memory mark their reads in theirs.
    let mut maps: Vec<&mut [u32]> = [false, true]
        .into_iter()
        .filter_map(bitmap)
        // SAFETY: the mapped bitmap's read marks; the GPU is done with them
        // (one submission runs at a time).
        .map(|b| unsafe { std::slice::from_raw_parts_mut((b.data as *mut u32).add(first), words) })
        .collect();
    if maps.is_empty() {
        return Vec::new();
    }
    let mut reads = READS.lock().unwrap_or_else(|e| e.into_inner());
    let (seen, forgotten) = &mut *reads;
    seen.resize(words, 0);
    for slot in forgotten.drain(..) {
        let (w, bit) = ((slot / 32) as usize, 1u32 << (slot % 32));
        if w < words {
            maps.iter_mut().for_each(|bits| bits[w] &= !bit);
            seen[w] &= !bit;
        }
    }
    let mut new = Vec::new();
    for (w, s) in seen.iter_mut().enumerate() {
        let mut fresh = maps.iter().fold(0, |x, bits| x | bits[w]) & !*s;
        *s |= fresh;
        while fresh != 0 {
            new.push(w as u32 * 32 + fresh.trailing_zeros());
            fresh &= fresh - 1;
        }
    }
    new
}

/// The heap slots shaders read texture views at since the last call (both
/// bitmaps), whose marks are cleared: what the title used (eviction stamps,
/// `crate::resource::evict`). Between submissions, after [`take_reads`]
/// has seen every mark: its own record of slots seen keeps a slot read
/// again from being reported as new.
pub(crate) fn reads_since() -> Vec<u32> {
    let words = (victory_shader::emit::HEAP_VIEWS / 32) as usize;
    let first = (victory_shader::emit::VIEW_READS / 32) as usize;
    let mut slots = Vec::new();
    for b in [false, true].into_iter().filter_map(bitmap) {
        // SAFETY: the mapped bitmap's read marks; no submission runs.
        let bits = unsafe { std::slice::from_raw_parts_mut((b.data as *mut u32).add(first), words) };
        for (w, word) in bits.iter_mut().enumerate() {
            let mut x = std::mem::take(word);
            while x != 0 {
                slots.push(w as u32 * 32 + x.trailing_zeros());
                x &= x - 1;
            }
        }
    }
    slots.sort_unstable();
    slots.dedup();
    slots
}

/// Before a submission runs: clears read-mark bits for slots forgotten during
/// heap sync or eviction (`forget_read`), so read marks set BY the upcoming
/// submission are preserved for `take_reads` instead of being erased after it.
pub(crate) fn flush_forgotten() {
    let words = (victory_shader::emit::HEAP_VIEWS / 32) as usize;
    let first = (victory_shader::emit::VIEW_READS / 32) as usize;
    let mut maps: Vec<&mut [u32]> = [false, true]
        .into_iter()
        .filter_map(bitmap)
        // SAFETY: the mapped bitmap's read marks; no submission runs.
        .map(|b| unsafe { std::slice::from_raw_parts_mut((b.data as *mut u32).add(first), words) })
        .collect();
    if maps.is_empty() {
        return;
    }
    let mut reads = READS.lock().unwrap_or_else(|e| e.into_inner());
    let (seen, forgotten) = &mut *reads;
    seen.resize(words, 0);
    for slot in forgotten.drain(..) {
        let (w, bit) = ((slot / 32) as usize, 1u32 << (slot % 32));
        if w < words {
            maps.iter_mut().for_each(|bits| bits[w] &= !bit);
            seen[w] &= !bit;
        }
    }
}

/// Heap slot `slot` now holds a texture view left null: its next read is
/// marked again.
pub(crate) fn forget_read(slot: u32) {
    READS.lock().unwrap_or_else(|e| e.into_inner()).1.push(slot);
}

/// After a submission: every page its shaders marked as written through
/// views goes back ([`Shadow::copy_back_marked`]), but for pages in
/// `withheld` (ranges of copies that lists whose writes stay out of title
/// memory declared) and, with `memory_withheld`, pages that shaders using
/// title memory marked; the bitmaps are cleared. Before the copy-backs of
/// declared ranges, which disarm the copies.
// shortcut: marks do not tell lists apart: a page that a withheld list and
// another both wrote through views goes back unless the withheld list
// declared it.
pub(crate) fn copy_back_marks(withheld: &[(Arc<Shadow>, usize, usize)], memory_withheld: bool) {
    let (mut marked, mut held) = (Vec::new(), Vec::new());
    for memory in [false, true] {
        let Some(b) = bitmap(memory) else {
            continue;
        };
        let words = (victory_shader::emit::VIEW_WRITE_BITS / 32) as usize;
        // SAFETY: the mapped bitmap; the GPU is done with it (one submission
        // runs at a time).
        let bits = unsafe { std::slice::from_raw_parts_mut(b.data as *mut u32, words) };
        // Marks of offsets past the bitmap land in its last bit, no copy's.
        bits[words - 1] = 0;
        let used = (marks().end as usize).div_ceil(32).min(words);
        for (w, word) in bits[..used].iter_mut().enumerate() {
            let mut x = std::mem::take(word);
            let into = if memory && memory_withheld { &mut held } else { &mut marked };
            while x != 0 {
                into.push((w * 32) as u32 + x.trailing_zeros());
                x &= x - 1;
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    let _timed = crate::watch::Timed(std::time::Instant::now(), crate::copystat::C::MarkedUs);
    marked.sort_unstable();
    marked.dedup();
    let page_of = |m: &Marks, n: u32| {
        let (&base, copy) = m.owners.range(..=n).next_back()?;
        let copy = copy.upgrade()?;
        let k = n - base;
        (k < pages(copy.start, copy.len)).then(|| {
            let page = (((copy.start >> 16) + u64::from(k)) << 16) as usize;
            (copy, page)
        })
    };
    // Held back: dropped from the copies (`crate::memory::drop_withheld`).
    if !held.is_empty() {
        let m = marks();
        for (_, page) in held.into_iter().filter_map(|n| page_of(&m, n)) {
            crate::memory::drop_withheld(page, PAGE);
        }
    }
    if marked.is_empty() {
        return;
    }
    let pages: Vec<(Arc<Shadow>, usize)> = {
        let m = marks();
        marked.iter().filter_map(|&n| page_of(&m, n)).collect()
    };
    let fast_copy = crate::watch::copy_fast();
    if !fast_copy && crate::watch::has_gpu_owned() {
        crate::watch::materialize_all_gpu_owned();
    }
    if land_fast_on() {
        let started = std::time::Instant::now();
        let mut candidates: Vec<(Arc<Shadow>, usize)> = Vec::with_capacity(pages.len());
        for (copy, page) in pages {
            let is_withheld = withheld
                .iter()
                .any(|(c, a, n)| Arc::ptr_eq(c, &copy) && *a < page + PAGE && page < a + n);
            if is_withheld {
                // Task L (`copy_fast=1`): retake exact 64 KiB pages written by non-memory
                // shaders into withheld ranges so `host.rs` does not retake whole 40-174 MB ranges.
                if fast_copy {
                    crate::memory::drop_withheld(page, PAGE);
                }
                continue;
            }
            candidates.push((copy, page));
        }
        if candidates.is_empty() {
            return;
        }
        // Task L (`copy_fast=1`): keep GPU-written, title-rarely-touched pages resident
        // in their host `Shadow` copy (`GPU_OWNED` + `PAGE_NOACCESS` lazy copy-back on
        // CPU read/write/drop) instead of copying ~27 MB/frame back to title memory.
        if fast_copy {
            let mut eager: Vec<(Arc<Shadow>, usize)> = Vec::new();
            let mut to_defer: Vec<(Arc<Shadow>, usize)> = Vec::new();
            for (copy, page) in candidates {
                let page_idx = page / PAGE;
                let Some(t) = &copy.tracked else {
                    continue;
                };
                let (start, end) = (copy.start as usize, (copy.start + copy.len) as usize);
                let whole = page >= start && page + PAGE <= end;
                if !copy.vram
                    && whole
                    && !crate::watch::is_cpu_read_page(page_idx)
                    && !crate::watch::has_aliases(page_idx)
                    && !t.changed(page_idx)
                    && !t.has_saved(page_idx)
                {
                    t.unarm(page_idx);
                    if crate::watch::is_gpu_owned_by(page_idx, &copy) {
                        // Already `PAGE_NOACCESS` and owned by this copy: zero work!
                        continue;
                    }
                    to_defer.push((copy, page_idx));
                } else {
                    eager.push((copy, page));
                }
            }
            if !to_defer.is_empty() {
                let deferred = crate::watch::defer_gpu_owned_pages(&to_defer);
                for (copy, page_idx) in to_defer {
                    if deferred.binary_search(&page_idx).is_err() {
                        eager.push((copy, page_idx * PAGE));
                    }
                }
            }
            candidates = eager;
            if candidates.is_empty() {
                return;
            }
        }
        enum Prepared {
            Skip,
            CleanOnly { idx: usize },
            WriteHost { idx: usize, from: usize, len: usize, host_ptr: usize, whole: bool },
            WriteMerged { idx: usize, from: usize, data: Vec<u8>, whole: bool },
        }
        let prep_one = |idx: usize, copy: &Shadow, page: usize| -> Prepared {
            let Some(t) = &copy.tracked else {
                return Prepared::Skip;
            };
            let (start, end) = (copy.start as usize, (copy.start + copy.len) as usize);
            let (from, to) = (page.max(start), (page + PAGE).min(end));
            if from >= to {
                return Prepared::Skip;
            }
            t.unarm(page / PAGE);
            let saved = t.saved(page / PAGE);
            if saved.is_none() && t.changed(page / PAGE) {
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::MarkedKept, 1);
                return Prepared::Skip;
            }
            let n = to - from;
            let whole = from == page && to == page + PAGE;
            // SAFETY: inside `copy.data`; GPU is done with this submission and each
            // candidate `(copy, page)` covers a disjoint page of `copy.data`.
            let host = unsafe { std::slice::from_raw_parts_mut(copy.data.add(from - start), n) };
            let mut title = vec![0u8; n];
            if !crate::host::read_into(from as *const u8, &mut title) {
                if let Some(buf) = saved {
                    crate::watch::Tracked::recycle_saved(buf);
                }
                return Prepared::Skip;
            }
            match saved {
                None => {
                    if *host != title[..] {
                        Prepared::WriteHost {
                            idx,
                            from,
                            len: n,
                            host_ptr: host.as_ptr() as usize,
                            whole,
                        }
                    } else if whole {
                        Prepared::CleanOnly { idx }
                    } else {
                        Prepared::Skip
                    }
                }
                Some(before) => {
                    let changed = merge_gpu_writes(&mut title, host, &before[from - page..to - page]);
                    crate::watch::Tracked::recycle_saved(before);
                    if changed {
                        Prepared::WriteMerged {
                            idx,
                            from,
                            data: title,
                            whole,
                        }
                    } else if whole {
                        Prepared::CleanOnly { idx }
                    } else {
                        Prepared::Skip
                    }
                }
            }
        };
        let results: Vec<Prepared> = if candidates.len() >= 4 {
            let slots: Vec<Mutex<Prepared>> =
                (0..candidates.len()).map(|_| Mutex::new(Prepared::Skip)).collect();
            let work = |i: usize| {
                let (ref copy, page) = candidates[i];
                let res = prep_one(i, copy, page);
                *slots[i].lock().unwrap_or_else(|e| e.into_inner()) = res;
            };
            if crate::texture::work_pool_threads() >= 2 {
                crate::texture::in_parallel_work(candidates.len(), 1, work);
            } else {
                crate::texture::in_parallel(candidates.len(), work);
            }
            slots
                .into_iter()
                .map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner()))
                .collect()
        } else {
            candidates
                .iter()
                .enumerate()
                .map(|(i, (copy, page))| prep_one(i, copy, *page))
                .collect()
        };
        let mut write_pages: Vec<usize> = Vec::new();
        let mut synced: Vec<(&crate::watch::Tracked, usize)> = Vec::new();
        let mut written_pages = 0u64;
        for res in &results {
            match *res {
                Prepared::Skip => {}
                Prepared::CleanOnly { idx } => {
                    if let Some(t) = candidates[idx].0.tracked.as_ref() {
                        synced.push((t, candidates[idx].1 / PAGE));
                    }
                }
                Prepared::WriteHost { idx, whole, .. } => {
                    write_pages.push(candidates[idx].1 / PAGE);
                    written_pages += 1;
                    if whole && let Some(t) = candidates[idx].0.tracked.as_ref() {
                        synced.push((t, candidates[idx].1 / PAGE));
                    }
                }
                Prepared::WriteMerged { idx, whole, .. } => {
                    write_pages.push(candidates[idx].1 / PAGE);
                    written_pages += 1;
                    if whole && let Some(t) = candidates[idx].0.tracked.as_ref() {
                        synced.push((t, candidates[idx].1 / PAGE));
                    }
                }
            }
        }
        let batch = crate::watch::writing_batch(&write_pages);
        let mut written_bytes = 0u64;
        for res in &results {
            match res {
                Prepared::WriteHost { from, len, host_ptr, .. } => {
                    crate::host::write_mapped(*from as *mut u8, *host_ptr as *const u8, *len);
                    written_bytes += *len as u64;
                }
                Prepared::WriteMerged { from, data, .. } => {
                    crate::host::write_mapped(*from as *mut u8, data.as_ptr(), data.len());
                    written_bytes += data.len() as u64;
                }
                Prepared::Skip | Prepared::CleanOnly { .. } => {}
            }
        }
        crate::watch::finish_landed_batch(batch, &synced);
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::add(crate::copystat::C::MarkedPages, candidates.len() as u64);
            crate::copystat::add(crate::copystat::C::MarkedBytes, written_bytes);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = written_bytes;
        LAND_FAST_STATS[0].fetch_add(candidates.len() as u64, std::sync::atomic::Ordering::Relaxed);
        LAND_FAST_STATS[1].fetch_add(written_pages, std::sync::atomic::Ordering::Relaxed);
        LAND_FAST_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        LAND_FAST_STATS[3].fetch_add(
            started.elapsed().as_micros() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        return;
    }
    for (copy, page) in pages {
        if withheld
            .iter()
            .any(|(c, a, n)| Arc::ptr_eq(c, &copy) && *a < page + PAGE && page < a + n)
        {
            continue;
        }
        let written = copy.copy_back_marked(page);
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::add(crate::copystat::C::MarkedPages, 1);
            crate::copystat::add(crate::copystat::C::MarkedBytes, written as u64);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = written;
    }
}

struct Entry {
    end: u64,
    shadow: Option<Arc<Shadow>>,
}

const SPAN_BLOCK: usize = 64;

struct BufSpan {
    start: u64,
    resource: usize,
    end: u64,
    /// `max(spans[0..=i].end)` — monotonically non-decreasing with index.
    prefix_max_end: u64,
}

struct BufferTable {
    map: BTreeMap<(u64, usize), Entry>,
    spans: Vec<BufSpan>,
    block_max: Vec<u64>,
    dirty: bool,
}

impl BufferTable {
    const fn new() -> Self {
        Self {
            map: BTreeMap::new(),
            spans: Vec::new(),
            block_max: Vec::new(),
            dirty: false,
        }
    }

    fn rebuild_spans(&mut self) {
        self.spans.clear();
        self.spans.reserve(self.map.len());
        self.block_max.clear();
        self.block_max.reserve(self.map.len().div_ceil(SPAN_BLOCK));
        let mut pmax = 0u64;
        let mut bmax = 0u64;
        for (&(start, resource), e) in &self.map {
            pmax = pmax.max(e.end);
            bmax = bmax.max(e.end);
            self.spans.push(BufSpan {
                start,
                resource,
                end: e.end,
                prefix_max_end: pmax,
            });
            if self.spans.len() % SPAN_BLOCK == 0 {
                self.block_max.push(bmax);
                bmax = 0;
            }
        }
        if self.spans.len() % SPAN_BLOCK != 0 {
            self.block_max.push(bmax);
        }
        self.dirty = false;
    }

    /// Finds the innermost (largest `(start, resource)`) buffer covering `[address, end)`
    /// without any 64-entry cap using binary search + 64-entry block-max skip + prefix-max
    /// early out. Returns `(found_key, depth_from_hi, skipped_max_end, next_start)`.
    fn find_span(&self, address: u64, end: u64) -> (Option<(u64, usize)>, usize, u64, u64) {
        let hi = self.spans.partition_point(|s| s.start <= address);
        let next_start = self.spans.get(hi).map_or(u64::MAX, |s| s.start);
        if hi == 0 {
            return (None, 0, 0, next_start);
        }
        if self.spans[hi - 1].prefix_max_end < end {
            return (None, hi, self.spans[hi - 1].prefix_max_end, next_start);
        }
        let mut skipped_max_end = 0u64;
        let tail_start = (hi - 1) & !(SPAN_BLOCK - 1);
        for i in (tail_start..hi).rev() {
            let s = &self.spans[i];
            if s.end >= end {
                return (Some((s.start, s.resource)), hi - i, skipped_max_end, next_start);
            }
            skipped_max_end = skipped_max_end.max(s.end);
        }
        let mut b = tail_start / SPAN_BLOCK;
        while b > 0 {
            b -= 1;
            let block_last = b * SPAN_BLOCK + (SPAN_BLOCK - 1);
            if self.spans[block_last].prefix_max_end < end {
                skipped_max_end = skipped_max_end.max(self.spans[block_last].prefix_max_end);
                break;
            }
            if self.block_max[b] < end {
                skipped_max_end = skipped_max_end.max(self.block_max[b]);
                continue;
            }
            let block_first = b * SPAN_BLOCK;
            for i in (block_first..=block_last).rev() {
                let s = &self.spans[i];
                if s.end >= end {
                    return (Some((s.start, s.resource)), hi - i, skipped_max_end, next_start);
                }
                skipped_max_end = skipped_max_end.max(s.end);
            }
        }
        (None, hi, skipped_max_end, next_start)
    }
}

/// Title buffers by (start address, resource), with their copy once made, plus
/// a lazily rebuilt prefix-max-end span index for `find_fix=1`.
static BUFFERS: std::sync::RwLock<BufferTable> = std::sync::RwLock::new(BufferTable::new());

fn buffers_read() -> std::sync::RwLockReadGuard<'static, BufferTable> {
    BUFFERS.read().unwrap_or_else(|e| e.into_inner())
}

fn buffers_write() -> std::sync::RwLockWriteGuard<'static, BufferTable> {
    BUFFERS.write().unwrap_or_else(|e| e.into_inner())
}

/// Counts buffer registrations, copies made, and title buffers released:
/// [`FIND_CACHE`] invalidates when it changes.
static GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Counts ONLY actual changes to [`all`] (a host `Shadow` created in `find` or
/// `loose`, a buffer with an existing `Shadow` unregistered, or an idle loose
/// shadow dropped). Does NOT bump when an unmaterialized buffer (`shadow: None`)
/// is registered or unregistered, so `memory::Shared` avoids spurious page-table
/// rewrites and `late_wait` GPU settles.
static TABLE_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Counts ONLY events that can invalidate an already-cached `(address, len, elem) -> Shadow`
/// mapping in `descriptor::host::PREP_BUF_CACHE`:
/// 1. `unregister` removing a buffer that had a materialized `Shadow`,
/// 2. `let_go_idle` dropping a `LOOSE` window,
/// 3. `register` inserting a new buffer whose range overlaps an existing materialized
///    `BUFFERS` shadow or `LOOSE` window.
/// Unmaterialized non-overlapping `register`/`unregister` (~2x/frame) and new shadow
/// materializations do NOT bump this generation.
static PREP_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The generation of `BUFFERS` + `LOOSE` (for `FIND_CACHE` and legacy callers).
pub(crate) fn generation() -> u64 {
    GENERATION.load(std::sync::atomic::Ordering::Acquire)
}

/// The generation of [`all`] (materialized host copies only).
pub(crate) fn table_generation() -> u64 {
    TABLE_GENERATION.load(std::sync::atomic::Ordering::Acquire)
}

/// The invalidation generation for `descriptor::host::PREP_BUF_CACHE` (`prep_cache_keep=1`).
pub(crate) fn prep_generation() -> u64 {
    PREP_GENERATION.load(std::sync::atomic::Ordering::Acquire)
}

fn changed() {
    GENERATION.fetch_add(1, std::sync::atomic::Ordering::Release);
}

fn table_changed() {
    TABLE_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Release);
}

fn prep_changed() {
    PREP_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Release);
}

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    let end = start.saturating_add(len);
    let buf_overlap = {
        let mut table = buffers_write();
        let overlap = end > start
            && table
                .map
                .range(..(end, 0))
                .rev()
                .any(|(_, e)| e.shadow.is_some() && e.end > start);
        table.map.insert(
            (start, resource),
            Entry {
                end,
                shadow: None,
            },
        );
        table.dirty = true;
        overlap
    };
    changed();
    if buf_overlap
        || (end > start
            && LOOSE
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .keys()
                .any(|&(s, l)| s < end && s.saturating_add(l) > start))
    {
        prep_changed();
    }
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    let removed = {
        let mut table = buffers_write();
        let r = table.map.remove(&(start, resource));
        if r.is_some() {
            table.dirty = true;
        }
        r
    };
    if let Some(removed) = removed {
        if let Some(ref shadow) = removed.shadow
            && crate::watch::has_gpu_owned()
        {
            crate::watch::materialize_gpu_owned_range(shadow.start as usize, shadow.len as usize);
        }
        changed();
        if removed.shadow.is_some() {
            table_changed();
            prep_changed();
        }
    }
}

struct FindCache {
    generation: u64,
    fix_mode: bool,
    /// `(safe_start, safe_end, shadow)` where every query `[a, e) ⊆ [safe_start, safe_end)`
    /// is guaranteed to resolve to `shadow` while generation matches.
    entries: Vec<(u64, u64, Arc<Shadow>)>,
}

#[inline]
fn find_fix_on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::find_fix()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_FIND_FIX").is_some_and(|v| v == "1"))
    }
}

fn exact_parent_pages_on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::exact_parent_pages()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var("VICTORY_EXACT_PARENT_PAGES").map_or(true, |v| {
                !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off")
            })
        })
    }
}

fn cache_loose_on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::cache_loose()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var("VICTORY_CACHE_LOOSE").map_or(true, |v| {
                !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off")
            })
        })
    }
}

const FIND_CACHE_MAX: usize = 64;

#[cfg(feature = "diagnostics")]
static FIND_STATS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Task I addendum 2 (`find_fix` stats):
/// `[0]` cap64_miss (when `find_fix=0`: containing buffer existed >64 entries back),
/// `[1]` cap64_saved (when `find_fix=1`: containing buffer rescued from >64 entries back),
/// `[2]` find_cache_clears (non-empty `FIND_CACHE` cleared on generation change).
#[cfg(feature = "diagnostics")]
static FIND_FIX_STATS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
static EXACT_STATS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

#[cfg(feature = "diagnostics")]
pub(crate) fn take_find_stats() -> [u64; 3] {
    use std::sync::atomic::Ordering::Relaxed;
    std::array::from_fn(|i| FIND_STATS[i].swap(0, Relaxed))
}

#[cfg(feature = "diagnostics")]
pub(crate) fn take_find_fix_stats() -> [u64; 3] {
    use std::sync::atomic::Ordering::Relaxed;
    std::array::from_fn(|i| FIND_FIX_STATS[i].swap(0, Relaxed))
}

#[cfg(feature = "diagnostics")]
pub(crate) fn take_exact_stats() -> [u64; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    std::array::from_fn(|i| EXACT_STATS[i].swap(0, Relaxed))
}

thread_local! {
    static FIND_CACHE: std::cell::RefCell<FindCache> = const {
        std::cell::RefCell::new(FindCache {
            generation: u64::MAX,
            fix_mode: false,
            entries: Vec::new(),
        })
    };
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use.
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    let fix = find_fix_on();
    let cur_gen = if fix {
        PREP_GENERATION.load(std::sync::atomic::Ordering::Acquire)
    } else {
        GENERATION.load(std::sync::atomic::Ordering::Acquire)
    };
    let cached = FIND_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if cache.fix_mode != fix {
            cache.entries.clear();
            cache.fix_mode = fix;
            cache.generation = cur_gen;
            return None;
        }
        if cache.generation != cur_gen {
            if !cache.entries.is_empty() {
                #[cfg(feature = "diagnostics")]
                FIND_FIX_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            cache.entries.clear();
            cache.generation = cur_gen;
            return None;
        }
        for i in 0..cache.entries.len() {
            let (s, e, _) = cache.entries[i];
            if address >= s && end <= e {
                let hit = cache.entries[i].2.clone();
                if i > 0 {
                    let entry = cache.entries.remove(i);
                    cache.entries.insert(0, entry);
                }
                return Some(hit);
            }
        }
        None
    });
    if cached.is_some() {
        #[cfg(feature = "diagnostics")]
        if crate::live::diag_timers() {
            FIND_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        return cached;
    }
    // Fast path under shared read lock (nearly every call during recording).
    let (key, loose_bounds) = {
        let table = if fix {
            let r = buffers_read();
            if r.dirty {
                drop(r);
                {
                    let mut w = buffers_write();
                    if w.dirty {
                        w.rebuild_spans();
                    }
                }
                buffers_read()
            } else {
                r
            }
        } else {
            buffers_read()
        };
        let (found_key, skipped_max_end, next_start) = if fix {
            let (fk, depth, sk_max, ns) = table.find_span(address, end);
            #[cfg(feature = "diagnostics")]
            if fk.is_some() && depth > 64 {
                FIND_FIX_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            (fk, sk_max, ns)
        } else {
            let map = &table.map;
            let mut skipped_max_end = 0u64;
            let mut found = None;
            let mut walked = 0usize;
            for (&k, e) in map.range(..=(address, usize::MAX)).rev().take(64) {
                walked += 1;
                if e.end >= end {
                    found = Some(k);
                    break;
                }
                skipped_max_end = skipped_max_end.max(e.end);
            }
            #[cfg(feature = "diagnostics")]
            if found.is_none()
                && walked == 64
                && map
                    .range(..=(address, usize::MAX))
                    .rev()
                    .skip(64)
                    .any(|(_, e)| e.end >= end)
            {
                FIND_FIX_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            let next_start = map
                .range((
                    std::ops::Bound::Excluded((address, usize::MAX)),
                    std::ops::Bound::Unbounded,
                ))
                .next()
                .map_or(u64::MAX, |(&(s, _), _)| s);
            (found, skipped_max_end, next_start)
        };
        match found_key.and_then(|k| table.map.get(&k).map(|e| (k, e))) {
            Some((k, e)) if e.shadow.is_some() => {
                let shadow = e.shadow.clone().unwrap();
                let safe_start = k.0.max(skipped_max_end);
                let safe_end = e.end.min(next_start);
                if safe_start <= address && end <= safe_end {
                    let cur_gen = if fix {
                        PREP_GENERATION.load(std::sync::atomic::Ordering::Acquire)
                    } else {
                        GENERATION.load(std::sync::atomic::Ordering::Acquire)
                    };
                    FIND_CACHE.with(|cell| {
                        let mut cache = cell.borrow_mut();
                        if cache.fix_mode != fix || cache.generation != cur_gen {
                            cache.entries.clear();
                            cache.fix_mode = fix;
                            cache.generation = cur_gen;
                        }
                        if cache.entries.len() >= FIND_CACHE_MAX {
                            cache.entries.pop();
                        }
                        cache.entries.insert(0, (safe_start, safe_end, shadow.clone()));
                    });
                }
                #[cfg(feature = "diagnostics")]
                if crate::live::diag_timers() {
                    FIND_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                return Some(shadow);
            }
            Some((k, _)) => (Some(k), (0, 0)),
            None => (None, (skipped_max_end, next_start)),
        }
    };
    let Some(key) = key else {
        #[cfg(feature = "diagnostics")]
        if crate::live::diag_timers() {
            FIND_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let shadow = loose(address, end)?;
        if cache_loose_on() {
            let safe_start = shadow.start.max(loose_bounds.0);
            let safe_end = (shadow.start + shadow.len).min(loose_bounds.1);
            if safe_start <= address && end <= safe_end {
                let cur_gen = if fix {
                    PREP_GENERATION.load(std::sync::atomic::Ordering::Acquire)
                } else {
                    GENERATION.load(std::sync::atomic::Ordering::Acquire)
                };
                FIND_CACHE.with(|cell| {
                    let mut cache = cell.borrow_mut();
                    if cache.fix_mode != fix || cache.generation != cur_gen {
                        cache.entries.clear();
                        cache.fix_mode = fix;
                        cache.generation = cur_gen;
                    }
                    if cache.entries.len() >= FIND_CACHE_MAX {
                        cache.entries.pop();
                    }
                    cache.entries.insert(0, (safe_start, safe_end, shadow.clone()));
                });
            }
        }
        return Some(shadow);
    };
    let mut table = buffers_write();
    let entry = table.map.get_mut(&key)?;
    if entry.shadow.is_none() {
        let len = entry.end - key.0;
        // Rounded up so that views ending in the buffer's last 256 bytes fit.
        // Shaders write some buffers (unordered access), so not upload memory.
        let alloc_size = len.next_multiple_of(1 << 16);
        let backing = alloc_backing(alloc_size, 128 << 20, false, || {
            format!("title buffer {:#x}+{len:#x}", key.0)
        })?;
        if len >= 16 << 20 {
            tracing::info!(
                start = format_args!("{:#x}", key.0),
                len,
                "large buffer copied to the host"
            );
        } else {
            tracing::debug!(
                start = format_args!("{:#x}", key.0),
                len,
                "buffer copied to the host"
            );
        }
        entry.shadow = Some(Shadow::new(backing, key.0, len));
        changed();
        table_changed();
    }
    entry.shadow.clone()
}

/// Titles also use memory outside any buffer object as GPU memory (Grand
/// Theft Auto VI's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// shortcut: copies of windows are never freed; key them to the title's
/// allocations if memory use grows.
const WINDOW: u64 = 4 << 20;

/// Copies of title memory outside buffers, by (start, length).
static LOOSE: std::sync::RwLock<BTreeMap<(u64, u64), Arc<Shadow>>> =
    std::sync::RwLock::new(BTreeMap::new());

fn loose(address: u64, end: u64) -> Option<Arc<Shadow>> {
    let start = address & !(WINDOW - 1);
    let len = end.next_multiple_of(WINDOW) - start;
    {
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        if let Some(shadow) = map.get(&(start, len)) {
            shadow.used.store(stamp(), std::sync::atomic::Ordering::Relaxed);
            return Some(shadow.clone());
        }
    }
    let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    if let Some(shadow) = map.get(&(start, len)) {
        shadow.used.store(stamp(), std::sync::atomic::Ordering::Relaxed);
        return Some(shadow.clone());
    }
    let backing = alloc_backing(len, 128 << 20, false, || {
        format!("title memory {start:#x}+{len:#x}")
    })?;
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len,
        "loose memory copied to the host"
    );
    let shadow = Shadow::new(backing, start, len);
    LIVE[2].fetch_add(len, std::sync::atomic::Ordering::Relaxed);
    LIVE[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    map.insert((start, len), shadow.clone());
    changed();
    table_changed();
    Some(shadow)
}

/// The copy a buffer view of `len` bytes at `address`, whose elements are
/// `element` bytes, reads: the innermost title buffer's ([`find`]), unless
/// the view does not start on an element of that copy. A host view counts
/// its first element from its buffer's start; a console view starts at any
/// address, and the title places structured views at ring positions inside
/// its big GPU heap (the meshlet culling's 456-byte constants, the colour
/// bakes' parameter blocks: refused, their slots read zeros, every meshlet
/// culled). Such a view gets a copy of its own bytes, starting at its
/// address (`true` with it), which lives while a heap slot made from the
/// view or a list holds it.
pub(crate) fn for_view(address: u64, len: u64, element: u64) -> Option<(Arc<Shadow>, bool)> {
    let shadow = find(address, len)?;
    if element == 0 || shadow.offset(address).is_multiple_of(element) {
        return Some((shadow, false));
    }
    #[cfg(feature = "diagnostics")]
    VIEWS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    exact(address, len, element, &shadow).map(|s| (s, true))
}

/// Asks for, and copies made of, views off their copy's elements, the
/// copies' bytes and the largest (diagnostics).
#[cfg(feature = "diagnostics")]
static VIEWS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Logs [`VIEWS`] per frame over `frames`.
#[cfg(feature = "diagnostics")]
pub(crate) fn log_views(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let [asks, made, bytes, largest] = [0, 1, 2, 3].map(|i| VIEWS[i].swap(0, Relaxed));
    let live = EXACT
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .1
        .values()
        .filter(|w| w.strong_count() > 0)
        .count();
    let (chunks, held) = {
        let a = arena();
        let held: u64 = a.chunks.iter().map(|c| c.width - c.free.values().sum::<u64>()).sum();
        (a.chunks.len(), held)
    };
    if asks > 0 {
        tracing::info!(
            "buffer views off their copy's elements: {:.0} asked for/frame, {:.0} copies made/frame ({:.1} KB), largest {largest} bytes, {live} live in {chunks} shared buffers ({:.1} MB held)",
            asks as f64 / frames,
            made as f64 / frames,
            bytes as f64 / frames / 1e3,
            held as f64 / 1e6
        );
    }
}

/// Copies of single views' bytes ([`for_view`]), by (start, length), held
/// by the heap slots made from them and the lists that use them: a copy is
/// found again for as long as a slot shows it, so draws refresh the copy
/// the GPU reads (a capped cache dropped copies slots still showed, and a
/// new copy of the same bytes took the refreshes). With the size the map
/// is next pruned of dead entries at.
#[allow(clippy::type_complexity)]
static EXACT: std::sync::RwLock<(usize, BTreeMap<(u64, u64, u64), std::sync::Weak<Shadow>>)> =
    std::sync::RwLock::new((0, BTreeMap::new()));

fn exact(address: u64, len: u64, element: u64, parent: &Shadow) -> Option<Arc<Shadow>> {
    {
        let guard = EXACT.read().unwrap_or_else(|e| e.into_inner());
        if let Some(shadow) = guard.1.get(&(address, len, element)).and_then(std::sync::Weak::upgrade) {
            #[cfg(feature = "diagnostics")]
            EXACT_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Some(shadow);
        }
    }
    // Allocate the arena slice and construct `Shadow` OUTSIDE `EXACT.write()`
    // so concurrent recording threads doing `EXACT.read()` never block on
    // arena allocation, `guards()`, or `watch` setup.
    let (backing, slice) = arena().take(len, element)?;
    let made = Shadow::new_exact(backing, address, len, slice, parent);
    let existing = {
        let mut guard = EXACT.write().unwrap_or_else(|e| e.into_inner());
        let (prune_at, map) = &mut *guard;
        if let Some(shadow) = map.get(&(address, len, element)).and_then(std::sync::Weak::upgrade) {
            #[cfg(feature = "diagnostics")]
            EXACT_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Some(shadow)
        } else {
            // Ring positions change every frame: entries die by the hundred.
            if map.len() >= *prune_at {
                map.retain(|_, w| w.strong_count() > 0);
                *prune_at = (2 * map.len()).max(1024);
            }
            map.insert((address, len, element), Arc::downgrade(&made));
            #[cfg(feature = "diagnostics")]
            {
                use std::sync::atomic::Ordering::Relaxed;
                EXACT_STATS[1].fetch_add(1, Relaxed);
                VIEWS[1].fetch_add(1, Relaxed);
                VIEWS[2].fetch_add(len, Relaxed);
                VIEWS[3].fetch_max(len, Relaxed);
            }
            None
        }
    };
    if let Some(shadow) = existing {
        // Drop our speculative copy outside `EXACT.write()`.
        drop(made);
        return Some(shadow);
    }
    Some(made)
}

/// A run of an [`Arena`] buffer: the buffer, where the run starts, its
/// bytes.
#[derive(Clone, Copy)]
struct Slice {
    chunk: usize,
    offset: u64,
    len: u64,
}

/// Shared buffers for the copies of single views ([`exact`]): they are
/// small (~2 KB on average) and come and go by the hundred a frame, and a
/// buffer of their own each cost a kernel call to make and one to free on
/// the title's threads and the submitting one (300-820 a frame), and 64 KiB
/// of memory each (~5,000 live).
struct Chunk {
    buffer: ID3D12Resource,
    cpu: Arc<CpuMem>,
    vram: bool,
    data: usize,
    gpu: u64,
    width: u64,
    uav_ok: bool,
    free: BTreeMap<u64, u64>,
}

#[derive(Default)]
struct Arena {
    /// Each buffer, its mapping, host address, width, uav_ok, and its free runs
    /// (offset → bytes).
    chunks: Vec<Chunk>,
}

/// Bytes of each arena buffer (a larger copy gets one of its size).
const CHUNK: u64 = 16 << 20;

static ARENA: Mutex<Arena> = Mutex::new(Arena { chunks: Vec::new() });

fn arena() -> std::sync::MutexGuard<'static, Arena> {
    ARENA.lock().unwrap_or_else(|e| e.into_inner())
}

impl Arena {
    /// A run of `len` bytes starting at a multiple of `element` (and of 256)
    /// in a shared buffer: the buffer, the run's mapping and host address.
    fn take(&mut self, len: u64, element: u64) -> Option<(Backing, Slice)> {
        let gcd = |mut a: u64, mut b: u64| {
            while b != 0 {
                (a, b) = (b, a % b);
            }
            a
        };
        let align = 256 / gcd(256, element.max(1)) * element.max(1);
        let len = len.max(1).next_multiple_of(4);
        let fits = |free: &BTreeMap<u64, u64>| {
            free.iter().find_map(|(&at, &n)| {
                let start = at.next_multiple_of(align);
                (start + len <= at + n).then_some((at, n, start))
            })
        };
        let found = self.chunks.iter().enumerate().find_map(|(c, chunk)| fits(&chunk.free).map(|f| (c, f)));
        let (chunk, (at, n, start)) = match found {
            Some(found) => found,
            None => {
                let size = CHUNK.max((len + align).next_multiple_of(1 << 16));
                let b = alloc_backing(size, CHUNK, true, || format!("title views {size:#x}"))?;
                let free = BTreeMap::from([(0, size)]);
                self.chunks.push(Chunk {
                    buffer: b.buffer,
                    cpu: b.cpu,
                    vram: b.vram,
                    data: b.data as usize,
                    gpu: b.gpu,
                    width: b.buffer_width,
                    uav_ok: b.uav_ok,
                    free,
                });
                let c = self.chunks.len() - 1;
                (c, fits(&self.chunks[c].free)?)
            }
        };
        let Chunk { buffer, cpu, vram, data, gpu, width, uav_ok, free } = &mut self.chunks[chunk];
        free.remove(&at);
        if start > at {
            free.insert(at, start - at);
        }
        if at + n > start + len {
            free.insert(start + len, at + n - start - len);
        }
        let slice = Slice { chunk, offset: start, len };
        let backing = Backing {
            buffer: buffer.clone(),
            cpu: cpu.clone(),
            vram: *vram,
            alloc_size: 0,
            // SAFETY: `start` is within the chunk's allocation.
            data: unsafe { (*data as *mut u8).add(start as usize) },
            gpu: *gpu + start,
            buffer_width: *width,
            uav_ok: *uav_ok,
        };
        Some((backing, slice))
    }

    /// A run goes back, joined to its free neighbours.
    fn give_back(&mut self, slice: Slice) {
        let Some(chunk) = self.chunks.get_mut(slice.chunk) else { return };
        let free = &mut chunk.free;
        let (mut at, mut n) = (slice.offset, slice.len);
        if let Some((&before, &m)) = free.range(..at).next_back()
            && before + m == at
        {
            free.remove(&before);
            (at, n) = (before, n + m);
        }
        if let Some(m) = free.remove(&(at + n)) {
            n += m;
        }
        free.insert(at, n);
    }
}

/// Every host copy of title memory made so far (buffers and windows).
pub(crate) fn all() -> Vec<Arc<Shadow>> {
    let mut all: Vec<Arc<Shadow>> = buffers_read()
        .map
        .values()
        .filter_map(|e| e.shadow.clone())
        .collect();
    all.extend(LOOSE.read().unwrap_or_else(|e| e.into_inner()).values().cloned());
    all
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers_read()
        .map
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(
        LOOSE
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A shader's read mark of heap slot `slot` in the bitmap of shaders
    /// that use title memory (`memory`) or of the others.
    pub(crate) fn mark_read(memory: bool, slot: u32) {
        let b = bitmap(memory).expect("a host GPU");
        let bit = victory_shader::emit::VIEW_READS + slot;
        // SAFETY: a bit of the mapped bitmap; no submission runs (the caller
        // holds the submission lock).
        unsafe { *(b.data as *mut u32).add((bit / 32) as usize) |= 1 << (bit % 32) };
    }

    /// The title writes a constant under a range an earlier list of the
    /// submission declared as written by shaders: the refresh before the
    /// submission runs still brings it to the copy, a shader's write still
    /// goes back, and a title write made after the refresh is not undone.
    #[test]
    fn title_writes_under_a_busy_range_are_copied() {
        let p = crate::watch::tests::pool(2);
        let len = 2 * PAGE;
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            unregister(p, p as u64);
            return; // no host GPU here
        };
        let title = |at: usize| (p + at) as *mut u8;
        let host = |at: usize| copy.read_host((p + at) as u64 & !3, 1)[0].to_le_bytes()[at % 4];
        copy.update(p, len);
        // An earlier list declares all of it as written by shaders.
        copy.writing(p, len, false);
        // SAFETY: (all title reads and writes below) bytes of our pool.
        unsafe { title(PAGE + 20).write_volatile(0x55) };
        assert!(copy.update(p + PAGE + 16, 16) > 0, "the title's write is copied");
        assert_eq!(host(PAGE + 20), 0x55, "the title's constant reaches the copy");
        // The shaders run: one byte written. The title writes meanwhile.
        copy.write_host((p + 10) as u64, &[0xaa]);
        // SAFETY: a byte of our pool.
        unsafe { title(PAGE + 20).write_volatile(0x66) };
        copy.copy_back(p, len);
        // SAFETY: bytes of our pool.
        unsafe {
            assert_eq!(title(10).read_volatile(), 0xaa, "the shader's write goes back");
            assert_eq!(title(PAGE + 20).read_volatile(), 0x66, "the title's later write stays");
        }
        unregister(p, p as u64);
    }

    /// A title buffer over a pool and, after it, a plain allocation (memory
    /// that is not the runtime's): the pool is tracked and guarded; the
    /// plain allocation's bytes are copied at each use and never guarded,
    /// so a value the title keeps there reaches the copy, and again after
    /// the title changes it.
    #[test]
    fn bytes_off_the_runtimes_memory_are_copied_at_each_use() {
        use crate::watch::tests::{MEM_WRITE_WATCH, free};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE,
            VirtualAlloc, VirtualFree, VirtualQuery,
        };
        // A pool page and a plain one right after it, in two pages found free
        // (other tests allocate meanwhile: tried again if taken).
        let (pool, plain) = (0..8)
            .find_map(|_| {
                // SAFETY: a fresh reservation, released at once; then
                // allocations where it was, freed below.
                unsafe {
                    let p = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
                    VirtualFree(p as *mut _, 0, MEM_RELEASE);
                    let at = |q: usize, kind: u32| {
                        VirtualAlloc(q as *const _, PAGE, MEM_RESERVE | MEM_COMMIT | kind, PAGE_READWRITE) as usize
                    };
                    let (pool, plain) = (at(p, MEM_WRITE_WATCH), at(p + PAGE, 0));
                    if p != 0 && pool == p && plain == p + PAGE {
                        return Some((pool, plain));
                    }
                    [pool, plain].into_iter().filter(|&q| q != 0).for_each(free);
                    None
                }
            })
            .expect("two free pages");
        let len = 2 * PAGE;
        register(pool, pool as u64, len as u64);
        let Some(copy) = find(pool as u64, len as u64) else {
            unregister(pool, pool as u64);
            [pool, plain].into_iter().for_each(free);
            return; // no host GPU here
        };
        let word = (plain + 64) as *mut u32;
        let protection = |p: usize| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
            info.Protect
        };
        // SAFETY: a word of our plain allocation.
        unsafe { word.write_volatile(0x1234) };
        copy.update(pool, len);
        assert_eq!(copy.read_host(word as u64, 1), [0x1234]);
        assert!(!copy.clean(), "never clean: part of it is not tracked");
        // SAFETY: as above.
        unsafe { word.write_volatile(0x5678) };
        copy.update(pool, len);
        assert_eq!(copy.read_host(word as u64, 1), [0x5678], "the title's change reaches the copy");
        assert_eq!(protection(pool), PAGE_READONLY, "the pool is guarded");
        assert_eq!(protection(plain), PAGE_READWRITE, "the plain allocation is not");
        unregister(pool, pool as u64);
        // The pages stay allocated (as the other tests' pools): a copy some
        // page table still holds must not name memory reused meanwhile.
    }

    /// Runs of the shared buffers start a whole number of elements (and of
    /// 256 bytes) in, do not overlap, and join again when given back.
    #[test]
    fn arena_runs_are_aligned_to_their_elements_and_join_again() {
        if host().is_none() {
            return; // no host GPU here
        }
        let mut arena = Arena::default();
        let (_, a) = arena.take(100, 456).unwrap();
        let (_, b) = arena.take(5000, 16).unwrap();
        let (_, c) = arena.take(4, 4).unwrap();
        assert!(a.offset % 456 == 0 && a.offset % 256 == 0 && b.offset % 256 == 0);
        let mut runs = [a, b, c].map(|s| (s.offset, s.offset + s.len));
        runs.sort_unstable();
        assert!(runs.windows(2).all(|w| w[0].1 <= w[1].0), "{runs:?}");
        for s in [b, a, c] {
            arena.give_back(s);
        }
        assert_eq!(arena.chunks.len(), 1);
        assert_eq!(arena.chunks[0].free.len(), 1, "one free run again");
        // Larger than a buffer: one of its own.
        let (_, d) = arena.take(CHUNK + 1, 4).unwrap();
        assert_eq!((arena.chunks.len(), d.chunk), (2, 1));
    }

    /// Ranges shaders write far apart are kept apart (not the copy between
    /// them); what the GPU wrote goes back once, whichever overlapping
    /// ranges declared it, and nothing else does.
    #[test]
    fn snapshots_cover_the_declared_ranges_and_writes_go_back_once() {
        let p = crate::watch::tests::pool(4);
        let len = 4 * PAGE;
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            unregister(p, p as u64);
            return; // no host GPU here
        };
        copy.update(p, len);
        let bytes = |s: &Shadow| s.before.lock().unwrap().0.iter().map(|(_, b)| b.len()).sum::<usize>();
        copy.writing(p + 16, 64, false);
        copy.writing(p + 3 * PAGE, 100, false);
        assert_eq!(bytes(&copy), 164, "two segments");
        copy.writing(p + PAGE, 2 * PAGE, false);
        copy.writing(p + PAGE, PAGE, false);
        copy.writing(p + 80, 8, false);
        assert_eq!(bytes(&copy), 72 + 2 * PAGE + 100, "merged where they overlap or touch");
        // The GPU writes inside two ranges.
        copy.write_host((p + 20) as u64, &[1, 2, 3]);
        copy.write_host((p + PAGE + 5) as u64, &[9]);
        assert_eq!(copy.copy_back(p + 16, 64), 64, "the range's part of the piece");
        assert_eq!(copy.copy_back(p + PAGE, 2 * PAGE), PAGE, "the piece written");
        assert_eq!(copy.copy_back(p + PAGE, PAGE), 0, "compared once");
        assert_eq!(copy.copy_back(p + 3 * PAGE, 100), 0);
        assert_eq!(copy.copy_back(p + 80, 8), 0);
        // SAFETY: our pool.
        let title = |at: usize| unsafe { (at as *const u8).read_volatile() };
        assert_eq!([title(p + 20), title(p + 21), title(p + 22), title(p + PAGE + 5)], [1, 2, 3, 9]);
        assert_eq!(bytes(&copy), 0, "the snapshot goes with the last range");
        unregister(p, p as u64);
    }

    /// Registering and unregistering a title buffer that never materialized a
    /// host `Shadow` bumps `generation()` (for `FIND_CACHE`) without bumping
    /// `table_generation()` (so `memory::Shared` does not rewrite the page table)
    /// or `prep_generation()` (so `prep_cache_keep=1` keeps `PREP_BUF_CACHE` warm).
    #[test]
    fn unmaterialized_buffer_does_not_bump_table_generation() {
        let g0 = generation();
        let t0 = table_generation();
        let p0 = prep_generation();
        let fake_res = 0xDEAD_BEEF_1234usize;
        let fake_addr = 0x7FFF_1000_0000u64;
        register(fake_res, fake_addr, 0x1000);
        assert!(generation() > g0, "register bumps FIND_CACHE generation");
        assert_eq!(table_generation(), t0, "register without shadow must not bump table_generation");
        assert_eq!(prep_generation(), p0, "non-overlapping register must not bump prep_generation");
        let g1 = generation();
        unregister(fake_res, fake_addr);
        assert!(generation() > g1, "unregister bumps FIND_CACHE generation");
        assert_eq!(table_generation(), t0, "unregister without shadow must not bump table_generation");
        assert_eq!(prep_generation(), p0, "unregister without shadow must not bump prep_generation");
    }

    #[test]
    fn find_span_rescues_buffer_beyond_64_inner_buffers() {
        let mut t = BufferTable::new();
        let outer_start = 0x1000_0000u64;
        let outer_end = 0x2000_0000u64;
        t.map.insert(
            (outer_start, 1),
            Entry {
                end: outer_end,
                shadow: None,
            },
        );
        // 100 small buffers inside the outer heap (more than the legacy .take(64) cap).
        for i in 0..100u64 {
            let s = outer_start + 0x1000 + i * 0x2000;
            t.map.insert(
                (s, (i + 2) as usize),
                Entry {
                    end: s + 0x1000,
                    shadow: None,
                },
            );
        }
        t.rebuild_spans();
        // Query past all 100 small buffers but still inside the outer heap.
        let q = outer_start + 0x1000 + 100 * 0x2000 + 0x500;
        let (fk, depth, sk_max, ns) = t.find_span(q, q + 0x100);
        assert_eq!(fk, Some((outer_start, 1)));
        assert_eq!(depth, 101);
        assert_eq!(sk_max, outer_start + 0x1000 + 99 * 0x2000 + 0x1000);
        assert_eq!(ns, u64::MAX);
        // Query inside inner buffer #50 returns inner buffer #50 (depth 1).
        let q_in = outer_start + 0x1000 + 50 * 0x2000 + 0x100;
        let (fk2, depth2, _, _) = t.find_span(q_in, q_in + 0x100);
        assert_eq!(fk2, Some((outer_start + 0x1000 + 50 * 0x2000, 52)));
        assert_eq!(depth2, 1);
        // Query outside outer heap returns None immediately via prefix_max_end.
        let (fk3, _, sk3, ns3) = t.find_span(outer_end + 0x100, outer_end + 0x200);
        assert_eq!(fk3, None);
        assert_eq!(sk3, outer_end);
        assert_eq!(ns3, u64::MAX);
    }

    /// Pages shaders marked (`copy_back_marks`, `victory_shader::emit`
    /// "Write marks") go back by the bytes the GPU changed. The title writes
    /// a marked page after the copy took it (the guard saves its bytes from
    /// before) and a page nobody marked: the shader's byte and the title's
    /// both stay in the first; the second keeps the title's, and the copy's
    /// byte there (no mark) is not put back. The bits are cleared.
    #[test]
    fn marked_pages_go_back_by_the_bytes_the_gpu_changed() {
        let p = crate::watch::tests::pool(3);
        let len = 3 * PAGE;
        register(p, p as u64, len as u64);
        let (Some(copy), Some(b)) = (find(p as u64, len as u64), bitmap(false)) else {
            unregister(p, p as u64);
            return; // no host GPU here
        };
        let base = copy.marks.expect("tracked memory gets mark bits") as usize;
        assert_eq!(copy.mark_entry(p as u64 + PAGE as u64 + 8), Some((base as u32 + 1, 8)));
        copy.update(p, len);
        copy.writing(p, len, true);
        assert!(copy.before.lock().unwrap().0.is_empty(), "no snapshot");
        // The shaders write a byte in each page; the title writes pages 1
        // and 2 meanwhile.
        copy.write_host((p + 10) as u64, &[0xaa]);
        copy.write_host((p + PAGE + 20) as u64, &[0xbb]);
        copy.write_host((p + 2 * PAGE + 30) as u64, &[0xcc]);
        let title = |at: usize| (p + at) as *mut u8;
        // SAFETY: (title writes and reads below) bytes of our pool.
        unsafe {
            title(PAGE + 40).write_volatile(0x11);
            title(2 * PAGE + 50).write_volatile(0x22);
        }
        // The shaders marked pages 0 and 1.
        let bits = b.data as *mut u32;
        for n in [base, base + 1] {
            // SAFETY: a dword of the mapped bitmap.
            unsafe { *bits.add(n / 32) |= 1 << (n % 32) };
        }
        copy_back_marks(&[], false);
        // SAFETY: bytes of our pool.
        let read = |at: usize| unsafe { title(at).read_volatile() };
        assert_eq!(read(10), 0xaa, "the shader's byte, page 0");
        assert_eq!((read(PAGE + 20), read(PAGE + 40)), (0xbb, 0x11), "both writers' bytes, page 1");
        assert_eq!((read(2 * PAGE + 30), read(2 * PAGE + 50)), (0, 0x22), "page 2 not marked");
        // SAFETY: dwords of the mapped bitmap.
        let left: u32 = (base / 32..=(base + 1) / 32).map(|w| unsafe { *bits.add(w) }).fold(0, |a, w| a | w);
        assert_eq!(left, 0, "bits cleared");
        assert_eq!(copy.copy_back(p, len), 0, "nothing kept to compare");
        unregister(p, p as u64);
    }

    /// Marks of shaders using title memory stay out of title memory while
    /// their results are held back, and are cleared; the other shaders'
    /// marks of the same submission go back.
    #[test]
    fn marks_of_shaders_using_title_memory_are_held_back() {
        let p = crate::watch::tests::pool(2);
        let len = 2 * PAGE;
        register(p, p as u64, len as u64);
        let (Some(copy), Some(others), Some(memory)) = (find(p as u64, len as u64), bitmap(false), bitmap(true)) else {
            unregister(p, p as u64);
            return; // no host GPU here
        };
        let base = copy.marks.expect("tracked memory gets mark bits") as usize;
        copy.update(p, len);
        copy.writing(p, len, true);
        copy.write_host((p + 10) as u64, &[0xaa]);
        copy.write_host((p + PAGE + 10) as u64, &[0xbb]);
        // Page 0 marked by another shader, page 1 by one using title memory.
        for (b, n) in [(others, base), (memory, base + 1)] {
            // SAFETY: a dword of the mapped bitmap.
            unsafe { *(b.data as *mut u32).add(n / 32) |= 1 << (n % 32) };
        }
        copy_back_marks(&[], true);
        // SAFETY: bytes of our pool.
        let read = |at: usize| unsafe { ((p + at) as *const u8).read_volatile() };
        assert_eq!((read(10), read(PAGE + 10)), (0xaa, 0), "page 1 held back");
        // SAFETY: a dword of the mapped bitmap.
        assert_eq!(unsafe { *(memory.data as *const u32).add((base + 1) / 32) } & 1 << ((base + 1) % 32), 0, "cleared");
        unregister(p, p as u64);
    }

    /// What a frame withheld leaves every host copy of its memory at the
    /// frame's end (run textures9's shape): in frame N a program using title
    /// memory writes a record into the copies and the frame misses, so it
    /// stays out of title memory but in the copies for the GPU; in frame
    /// N+1, which misses nothing, a program reading the record must see
    /// title memory's bytes, not frame N's, in a title buffer's copy and in
    /// an inner buffer's copy of the same pages alike.
    #[test]
    fn what_a_frame_withholds_leaves_the_copies_at_its_end() {
        let p = crate::watch::tests::pool(2);
        let len = 2 * PAGE;
        // SAFETY: a byte of our pool.
        unsafe { ((p + 16) as *mut u8).write_volatile(0x11) };
        register(p, p as u64, len as u64);
        register(p + 1, p as u64, PAGE as u64);
        let (Some(outer), Some(inner)) = (find(p as u64, len as u64), find(p as u64 + 16, 16)) else {
            unregister(p + 1, p as u64);
            unregister(p, p as u64);
            return; // no host GPU here
        };
        assert!(!Arc::ptr_eq(&outer, &inner));
        let byte = |c: &Shadow| c.read_host(p as u64 + 16, 1)[0] & 0xff;
        for c in [&outer, &inner] {
            let (start, n) = c.range();
            c.update(start as usize, n as usize);
            c.writing(start as usize, n as usize, false);
            c.write_host(p as u64 + 16, &[0x22]);
            c.keep_writes(start as usize, n as usize);
        }
        crate::memory::drop_withheld(p + 16, 4);
        assert_eq!((byte(&outer), byte(&inner)), (0x22, 0x22), "frame N: the GPU's copies keep it");
        crate::memory::log_frame();
        for c in [&outer, &inner] {
            let (start, n) = c.range();
            c.update(start as usize, n as usize);
        }
        assert_eq!((byte(&outer), byte(&inner)), (0x11, 0x11), "frame N+1: title memory's bytes");
        // SAFETY: as above.
        assert_eq!(unsafe { ((p + 16) as *const u8).read_volatile() }, 0x11, "title memory untouched");
        unregister(p + 1, p as u64);
        unregister(p, p as u64);
    }

    /// Mark bits are handed out in runs and come back joined.
    #[test]
    fn mark_runs_are_reused_and_joined() {
        let mut m = Marks::default();
        assert_eq!((m.take(3), m.take(2)), (Some(0), Some(3)));
        m.give_back(0, 3);
        assert_eq!(m.take(1), Some(0), "first fit");
        m.give_back(3, 2);
        assert_eq!(m.free.iter().collect::<Vec<_>>(), [(&1, &4)], "3-4 joins the free 1-2");
        m.give_back(0, 1);
        assert_eq!(m.free.iter().collect::<Vec<_>>(), [(&0, &5)], "and 0 joins them");
        assert_eq!(m.take(5), Some(0));
        assert_eq!(pages(0x1_fff0, 0x20), 2, "a range across a page boundary");
        assert_eq!(pages(0x2_0000, 0x1_0000), 1);
    }
}

/// (rx580) Now as frames begun (high half) and tenths of a second since
/// the first call (low half), for [`Shadow::used`].
fn stamp() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let tenths = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 / 100;
    (crate::frame::current() << 32) | (tenths & 0xffff_ffff)
}

/// How many references a host object has (its COM count): a buffer with
/// one is held by its copy alone, no descriptor slot (`HostHeap::kept`)
/// and no list (`HostList::keep`).
fn references(object: &impl windows::core::Interface) -> u32 {
    type Method = unsafe extern "system" fn(*mut std::ffi::c_void) -> u32;
    let raw = object.as_raw();
    // SAFETY: a live COM object, whose second and third methods add and
    // release a reference; the pair leaves the count as it was and the
    // release returns it.
    unsafe {
        let methods = *raw.cast::<*const [Method; 3]>();
        ((*methods)[1])(raw);
        ((*methods)[2])(raw)
    }
}

/// (rx580, from rx580-fps) Lets go of the copies of windows outside
/// buffers that nothing names any more: they were never freed, and the
/// world's streaming keeps asking for new ones (main7: 36 windows, 180 MB,
/// to 290, 1.3 GB, before the world was even shown; the host's system
/// memory GPU use reached 10 GB in four minutes and the device was lost).
/// A window leaves the table when no slot views its buffer and no list not
/// yet reset keeps it (its COM count is one), and nothing asked for it for
/// 4 frames and 10 s (2 s with under 4 GB of RAM free); its memory goes with
/// the last holder of the copy (the heaps' page tables, rewritten for the
/// new generation before their next submission).
/// The next read of that memory copies it again. Called at most once a
/// second before a submission, when the last one has run.
/// Off by default (`VICTORY_LOOSE_SWEEP=1` turns it on): see the switch.
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Off unless asked for: shaders read most windows through the heaps'
    // page tables (`crate::memory`), which never ask `loose` again, so
    // `used` goes stale for windows read every frame; letting those go
    // blacked out the world (main9). Needs page-table reads counted first.
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_LOOSE_SWEEP").is_some_and(|v| v == "1")) {
        return;
    }
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = stamp();
    let tenths = now & 0xffff_ffff;
    if tenths.saturating_sub(LAST.load(Relaxed)) < 10 {
        return;
    }
    LAST.store(tenths, Relaxed);
    let low_ram = {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        // SAFETY: plain data the call fills in.
        let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        // SAFETY: a sized structure.
        (unsafe { GlobalMemoryStatusEx(&mut m) } != 0) && m.ullAvailPhys < 4 << 30
    };
    let idle_tenths = if low_ram { 20 } else { 100 };
    let gone: Vec<Arc<Shadow>> = {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        let idle: Vec<(u64, u64)> = map
            .iter()
            .filter(|(_, s)| {
                let used = s.used.load(Relaxed);
                // Not `strong_count == 1`: every heap's page table
                // (`crate::memory`) holds every copy; it lets go when it is
                // rewritten for the new generation (`changed` below), before
                // the next submission that binds it, and until then its
                // `Arc` keeps the buffer alive. Lists and slots keep theirs
                // the same way, so a copy goes only when the last holder
                // does.
                (now >> 32).saturating_sub(used >> 32) >= 4
                    && tenths.saturating_sub(used & 0xffff_ffff) >= idle_tenths
                    && references(&s.buffer) == 1
            })
            .map(|(key, _)| *key)
            .collect();
        idle.into_iter().filter_map(|key| map.remove(&key)).collect()
    };
    if gone.is_empty() {
        return;
    }
    if crate::watch::has_gpu_owned() {
        for s in &gone {
            crate::watch::materialize_gpu_owned_range(s.start as usize, s.len as usize);
        }
    }
    let bytes: u64 = gone.iter().map(|s| s.len).sum();
    LIVE[2].fetch_sub(bytes, Relaxed);
    LIVE[3].fetch_sub(gone.len() as u64, Relaxed);
    changed();
    table_changed();
    prep_changed();
    tracing::debug!(windows = gone.len(), bytes, "idle copies of loose title memory let go");
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| tracing::info!(windows = gone.len(), bytes, "idle copies of loose title memory let go (first time)"));
}

/// Merges GPU-written bytes from `host` (relative to pre-submission `old`) into
/// `title`, and updates `host` to match the merged `title`. Returns true if any
/// byte of `title` changed. Uses AVX2 (32 bytes/iter) when available.
fn merge_gpu_writes(title: &mut [u8], host: &mut [u8], old: &[u8]) -> bool {
    let len = title.len().min(host.len()).min(old.len());
    #[cfg(target_arch = "x86_64")]
    if len >= 32 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support verified at runtime above; slices have at least `len` bytes.
        return unsafe { merge_gpu_writes_avx2(&mut title[..len], &mut host[..len], &old[..len]) };
    }
    merge_gpu_writes_scalar(&mut title[..len], &mut host[..len], &old[..len])
}

fn merge_gpu_writes_scalar(title: &mut [u8], host: &mut [u8], old: &[u8]) -> bool {
    let mut changed = false;
    for ((t, h), o) in title.iter_mut().zip(host.iter_mut()).zip(old) {
        if *h != *o && *t != *h {
            *t = *h;
            changed = true;
        }
        *h = *t;
    }
    changed
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn merge_gpu_writes_avx2(title: &mut [u8], host: &mut [u8], old: &[u8]) -> bool {
    use std::arch::x86_64::*;
    let len = title.len();
    let chunks = len / 32;
    let mut changed = false;
    let t_base = title.as_mut_ptr();
    let h_base = host.as_mut_ptr();
    let o_base = old.as_ptr();
    for i in 0..chunks {
        let off = i * 32;
        // SAFETY: `off + 32 <= len` for all three slices.
        unsafe {
            let tp = t_base.add(off).cast::<__m256i>();
            let hp = h_base.add(off).cast::<__m256i>();
            let op = o_base.add(off).cast::<__m256i>();
            let h = _mm256_loadu_si256(hp);
            let o = _mm256_loadu_si256(op);
            let t = _mm256_loadu_si256(tp);
            let eq_ho = _mm256_cmpeq_epi8(h, o);
            if _mm256_movemask_epi8(eq_ho) == -1i32 {
                // GPU wrote nothing in these 32 bytes; host takes title's bytes.
                _mm256_storeu_si256(hp, t);
            } else {
                // Where h == o (mask 0xFF): take t; where h != o (mask 0x00): take h.
                let merged = _mm256_blendv_epi8(h, t, eq_ho);
                let eq_mt = _mm256_cmpeq_epi8(merged, t);
                if _mm256_movemask_epi8(eq_mt) != -1i32 {
                    changed = true;
                    _mm256_storeu_si256(tp, merged);
                }
                _mm256_storeu_si256(hp, merged);
            }
        }
    }
    let tail = chunks * 32;
    if tail < len {
        changed |= merge_gpu_writes_scalar(&mut title[tail..], &mut host[tail..], &old[tail..]);
    }
    changed
}

#[cfg(test)]
mod merge_tests {
    use super::*;

    #[test]
    fn avx2_merge_matches_scalar_across_lengths() {
        for &len in &[0usize, 1, 7, 31, 32, 33, 63, 64, 65, 257, 4096] {
            let old: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(37) & 0xff) as u8).collect();
            let mut host_a = old.clone();
            let mut title_a = old.clone();
            for i in 0..len {
                if i % 5 == 0 {
                    host_a[i] = host_a[i].wrapping_add(13); // GPU wrote
                }
                if i % 7 == 0 {
                    title_a[i] = title_a[i].wrapping_add(29); // title wrote
                }
                if i % 11 == 0 {
                    let v = old[i].wrapping_add(5);
                    host_a[i] = v;
                    title_a[i] = v; // both wrote same byte
                }
            }
            let mut host_b = host_a.clone();
            let mut title_b = title_a.clone();
            let c_fast = merge_gpu_writes(&mut title_a, &mut host_a, &old);
            let c_ref = merge_gpu_writes_scalar(&mut title_b, &mut host_b, &old);
            assert_eq!(c_fast, c_ref, "changed flag mismatch at len={len}");
            assert_eq!(title_a, title_b, "title mismatch at len={len}");
            assert_eq!(host_a, host_b, "host mismatch at len={len}");
        }
    }
}
