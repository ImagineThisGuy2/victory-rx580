//! Title memory at raw GPU addresses (decision 0005, the unified-memory
//! item; the contract is `victory_shader::emit`'s "Title memory").
//! Translated shaders that read or write memory at addresses they compute
//! look each address up in a page table: per 64 KiB page below 2^40, the
//! heap index of a pair of raw views (SRV, UAV) of the host copy holding
//! the page (`crate::shadow`) and the low dword of that copy's title
//! address. The copies are the ones draws and dispatches use through views,
//! so what one shader writes through a view another reads at its address,
//! within a submission too.
//!
//! Each view heap has one page table, which every list using title memory
//! with that heap bound reads, and each host copy has a pair of views in
//! slots of the heap kept for it while it lives ([`HostHeap::pair`], past
//! the per-draw dynamic slots). At each submission with such a list the
//! table is rewritten if copies came or went since, and every copy it names
//! is brought up to date (page by page, as every refresh; once per
//! submission until a step writes title memory). Shaders mark the pages
//! they write in their list's bitmap; after the submission each marked page
//! goes back into title memory ([`crate::shadow::Shadow::copy_back_page`])
//! and the bitmap is cleared.
//!
//! Cost per submission with such a list: one change check of every host
//! copy (the refresh), copies of the pages the title wrote, a compare of
//! each 64 KiB page shaders wrote, and the table's rewrite when copies came
//! or went (two views per new copy); per list a bitmap of 256 KiB.
//!
//! Memory no copy holds reads 0 and takes no writes (null views,
//! bounds-checked); shaders mark such pages (or 256 MiB regions with no
//! block) in the bitmap and [`log_frame`] counts them.
//! shortcut: a page two copies share without either holding all of it is
//! the larger one's.
//! shortcut: a table names copies in at most [`CAPACITY`] 256 MiB regions;
//! past that, the smallest copies read as missing (logged once).

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::descriptor::host::HostHeap;
use crate::host::HostList;
use crate::shadow::Shadow;

/// Pages per level-2 block: 4096 pages of 64 KiB, 256 MiB.
const BLOCK: usize = 4096;
/// Level-1 entries: 2^40 bytes in 256 MiB blocks.
const LEVEL1: usize = 4096;
/// Level-2 blocks a table has room for besides the null one: copies in 512
/// distinct 256 MiB regions (the world's ~4,100 copies use a few dozen).
const CAPACITY: usize = 512;
/// The key of our own view heap ([`heap`]) among the title's.
pub(crate) const OURS: usize = usize::MAX;

/// A list's use of title memory with a view heap bound.
pub(crate) struct Map {
    /// The heap's page table's host GPU address (the root SRV).
    pub(crate) table: u64,
    /// The list's page bitmap's host GPU address (the root UAV).
    pub(crate) dirty: u64,
    /// Ranges that go back byte for byte instead (root UAVs, see
    /// [`Map::precise`]).
    precise: Arc<Mutex<Vec<(u64, u64)>>>,
}

impl Map {
    /// Shaders write `[address, address + len)` through a root UAV, which
    /// goes back by its bytes before and after the run
    /// ([`Shadow::gpu_writes`]): the marked pages it touches are left to
    /// that. A whole page from the copy would put back what it held at
    /// the submission over what the title (or DirectStorage, through
    /// physical pages no watch sees) wrote there since.
    /// shortcut: a marked page partly in such a range loses what shaders
    /// wrote in its other part.
    pub(crate) fn precise(&self, address: u64, len: u64) {
        self.precise
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((address, len));
    }
}

/// What a heap's page table names: the copies, the level-1 index of each
/// block (block 0 is the null one), and the copy each entry names.
#[derive(Default)]
struct Layout {
    copies: Vec<Arc<Shadow>>,
    /// Each copy's bit in the change tracker (`crate::watch::clean_bit`).
    bits: Vec<Option<u32>>,
    blocks: Vec<usize>,
    owner: Vec<Option<usize>>,
}

/// Number of upload staging slots in the page-table ring (`table_ring=1`).
const RING_SLOTS: usize = 4;

/// Task G `table_ring=1` switch (default OFF).
pub(crate) fn table_ring_on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::live::table_ring()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_TABLE_RING").is_some_and(|v| v == "1"))
    }
}

/// `[0]` spurious rewrites avoided (gen bumped without `table_generation`),
/// `[1]` ring-buffered mid-frame GPU copies,
/// `[2]` ring-full settles forced,
/// `[3]` deferred view-pair slots freed on settle.
static TABLE_RING_STATS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

#[cfg(feature = "diagnostics")]
pub(crate) fn take_table_ring_stats() -> [u64; 4] {
    std::array::from_fn(|i| TABLE_RING_STATS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// A view heap's page table, shared by every list using title memory with
/// the heap bound, and the view pairs of the copies it names.
struct Shared {
    /// The host heap it was made for (a heap made later at a released one's
    /// address is another).
    host: usize,
    table: ID3D12Resource,
    vram: Option<ID3D12Resource>,
    dirty: bool,
    data: usize,
    gpu: u64,
    /// Upload staging ring `(buffer, mapped_ptr)` used when `table_ring=1`
    /// rewrites the table while prior GPU flights are still in the air.
    ring: Vec<(ID3D12Resource, usize)>,
    ring_next: usize,
    ring_in_use: usize,
    /// Pending GPU copy into `vram` before the next submission runs:
    /// `Some(usize::MAX)` copies from `self.table`, `Some(i)` copies from `self.ring[i]`.
    pending_copy: Option<usize>,
    /// Removed view-pair slots deferred until `on_late_settled()` so in-flight
    /// GPU shaders reading an older page table never see recycled slots.
    retired_pairs: Vec<u32>,
    /// The pair of null views entries without a copy name.
    null: u32,
    /// Each copy's view pair (its first slot), by copy.
    pairs: HashMap<usize, u32>,
    /// The copies' generation it names ([`crate::shadow::generation`]).
    generation: u64,
    /// The materialized copies' generation it names ([`crate::shadow::table_generation`]).
    table_gen: u64,
    layout: Arc<Layout>,
}

/// Active VRAM dirty-page bitmaps `(vram, ram)` for the submission about to run
/// (`VICTORY_VRAM_SHADOW_MB > 0`, Marvisak PR #3312).
static ACTIVE_BITMAPS: Mutex<Vec<(ID3D12Resource, ID3D12Resource)>> = Mutex::new(Vec::new());

const BITMAP_BYTES: u64 = (((CAPACITY + 1) * BLOCK) / 8).next_multiple_of(256) as u64;

fn zeros_upload() -> Option<ID3D12Resource> {
    static ZEROS: std::sync::OnceLock<Option<ID3D12Resource>> = std::sync::OnceLock::new();
    ZEROS
        .get_or_init(|| {
            let (buf, data) = crate::host::host()?.upload_buffer(BITMAP_BYTES)?;
            // SAFETY: mapped upload buffer of `BITMAP_BYTES`.
            unsafe { std::ptr::write_bytes(data, 0, BITMAP_BYTES as usize) };
            Some(buf)
        })
        .clone()
}

pub(crate) fn queue_active_bitmap(vram: ID3D12Resource, ram: ID3D12Resource) {
    ACTIVE_BITMAPS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((vram, ram));
}

pub(crate) fn needs_vram_pre() -> bool {
    if !crate::host::vram_shadow_enabled() {
        return false;
    }
    !ACTIVE_BITMAPS.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
        || shared().iter().any(|(_, s)| s.dirty && s.vram.is_some())
}

pub(crate) fn needs_vram_post() -> bool {
    if !crate::host::vram_shadow_enabled() {
        return false;
    }
    !ACTIVE_BITMAPS.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
}

pub(crate) fn sync_vram_pre(list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList) {
    let bytes = (LEVEL1 + (CAPACITY + 1) * BLOCK * 2) as u64 * 4;
    for (_, s) in shared().iter_mut() {
        if let Some(slot) = s.pending_copy.take() {
            s.dirty = false;
            if let Some(vram) = &s.vram {
                let src = if slot == usize::MAX { &s.table } else { &s.ring[slot].0 };
                // SAFETY: live table buffers of `bytes`.
                unsafe { list.CopyBufferRegion(vram, 0, src, 0, bytes) };
            }
        } else if s.dirty {
            s.dirty = false;
            if let Some(vram) = &s.vram {
                // SAFETY: live table buffers of `bytes`.
                unsafe { list.CopyBufferRegion(vram, 0, &s.table, 0, bytes) };
            }
        }
    }
    if let Some(zeros) = zeros_upload() {
        let active = ACTIVE_BITMAPS.lock().unwrap_or_else(|e| e.into_inner());
        for (vram, _) in active.iter() {
            // SAFETY: live buffers of `BITMAP_BYTES`.
            unsafe { list.CopyBufferRegion(vram, 0, &zeros, 0, BITMAP_BYTES) };
        }
    }
}

/// Whether any `Shared` page table has a pending ring/staging copy into VRAM
/// (for `table_ring=1` when `vram_shadow_mb == 0`).
pub(crate) fn has_pending_table_copy() -> bool {
    shared()
        .iter()
        .any(|(_, s)| s.vram.is_some() && (s.pending_copy.is_some() || s.dirty))
}

/// Records `CopyBufferRegion` for any pending `Shared` page-table staging
/// updates into their fixed-VA VRAM page tables.
pub(crate) fn record_pending_table_copies(
    list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
) {
    let bytes = (LEVEL1 + (CAPACITY + 1) * BLOCK * 2) as u64 * 4;
    for (_, s) in shared().iter_mut() {
        let src_slot = s.pending_copy.take().or_else(|| s.dirty.then_some(usize::MAX));
        if let Some(slot) = src_slot {
            s.dirty = false;
            if let Some(vram) = &s.vram {
                let src = if slot == usize::MAX { &s.table } else { &s.ring[slot].0 };
                // SAFETY: live table buffers of `bytes`.
                unsafe { list.CopyBufferRegion(vram, 0, src, 0, bytes) };
            }
        }
    }
}

/// Called after `late_wait` settles all in-flight GPU work: resets ring-slot
/// occupancy and frees any view-pair slots retired during mid-frame rewrites.
pub(crate) fn on_late_settled() {
    let to_free: Vec<(usize, usize, Vec<u32>)> = {
        let mut guard = shared();
        let mut out = Vec::new();
        for (key, s) in guard.iter_mut() {
            s.ring_in_use = 0;
            if !s.retired_pairs.is_empty() {
                out.push((*key, s.host, std::mem::take(&mut s.retired_pairs)));
            }
        }
        out
    };
    let mut freed = 0u64;
    for (key, expected_host, slots) in to_free {
        let _ = with_heap(key, |heap| {
            if std::ptr::from_ref(heap) as usize != expected_host {
                return;
            }
            for slot in slots {
                heap.raw_pair_at(slot, None, 0);
                heap.free_pair(slot);
                freed += 1;
            }
        });
    }
    if freed > 0 {
        TABLE_RING_STATS[3].fetch_add(freed, std::sync::atomic::Ordering::Relaxed);
    }
}

pub(crate) fn sync_vram_post(list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList) {
    let mut active = ACTIVE_BITMAPS.lock().unwrap_or_else(|e| e.into_inner());
    for (vram, ram) in active.drain(..) {
        // SAFETY: live buffers of `BITMAP_BYTES`.
        unsafe { list.CopyBufferRegion(&ram, 0, &vram, 0, BITMAP_BYTES) };
    }
}

// SAFETY: `data` is the persistent mapping of `table`, written only under
// the lock; D3D12 resources are free-threaded.
unsafe impl Send for Shared {}

/// Page tables by view heap (the title heap's address, or [`OURS`]).
static SHARED: Mutex<Vec<(usize, Shared)>> = Mutex::new(Vec::new());

fn shared() -> std::sync::MutexGuard<'static, Vec<(usize, Shared)>> {
    SHARED.lock().unwrap_or_else(|e| e.into_inner())
}

/// (rx580) The title released view heap `key`: its page table goes (16.8 MB
/// of upload memory, and an `Arc` of every host copy of title memory,
/// which kept idle copies alive). Lists that bound it hold the table's
/// buffer until they are reset. Before this a released heap's table stayed
/// until a new heap happened to be made at the same address.
pub(crate) fn forget(key: usize) {
    let gone: Vec<(usize, Shared)> = {
        let mut shared = shared();
        let (gone, kept) = std::mem::take(&mut *shared).into_iter().partition(|(k, _)| *k == key);
        *shared = kept;
        gone
    };
    if !gone.is_empty() {
        TABLES_GONE.fetch_add(gone.len() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

/// (rx580) Page tables let go with their heap ([`forget`]).
pub(crate) static TABLES_GONE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// (rx580) Page tables alive (one per view heap that shaders used title
/// memory with).
pub(crate) fn tables_alive() -> usize {
    shared().len()
}

/// Runs `f` on the host heap behind view heap `key` while it cannot go
/// away; None if it is gone or has no host heap.
fn with_heap<R>(key: usize, f: impl FnOnce(&HostHeap) -> R) -> Option<R> {
    if key == OURS {
        return heap().map(f);
    }
    crate::descriptor::with_host(key, f)
}

/// Since the last frame line: draws and dispatches with shaders using title
/// memory (by pipeline), page tables written, pages copied back, pages and
/// 256 MiB regions missed (no copy), and the first missed addresses.
#[derive(Default)]
struct Stats {
    uses: std::collections::BTreeMap<String, u64>,
    tables: u64,
    written: u64,
    /// Pages shaders wrote that were not copied back: their list read
    /// memory with no copy, so what they computed is not the console's.
    withheld: u64,
    /// The same for ranges written through views (bytes).
    withheld_bytes: u64,
    missed_pages: u64,
    missed_regions: u64,
    first_missed: Vec<u64>,
}

static STATS: std::sync::Mutex<Option<Stats>> = std::sync::Mutex::new(None);

fn stats<R>(f: impl FnOnce(&mut Stats) -> R) -> R {
    f(STATS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default())
}

/// `bytes` of a range shaders wrote through a view did not go back into
/// title memory: their list read memory with no copy.
pub(crate) fn note_withheld(bytes: u64) {
    stats(|s| s.withheld_bytes += bytes);
}

/// A draw or dispatch of `pipeline` uses title memory.
pub(crate) fn note_use(pipeline: &str) {
    stats(|s| *s.uses.entry(pipeline.to_owned()).or_default() += 1);
}

/// Frames presented, and the last one in which a list using title memory
/// read or wrote memory with no copy ([`MISS_NEVER`] if none has).
static FRAMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MISSED_IN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(MISS_NEVER);
const MISS_NEVER: u64 = u64::MAX;

/// Whether a list using title memory in the submission being completed
/// read or wrote memory with no copy (completions run one at a time).
static SUBMISSION_MISSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A submission's lists ran: whether one using title memory read or wrote
/// memory with no copy.
pub(crate) fn note_submission(missed: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    SUBMISSION_MISSED.store(missed, Relaxed);
    if missed {
        MISSED_IN.store(FRAMES.load(Relaxed), Relaxed);
    }
}

/// Whether what lists using title memory wrote stays out of title memory
/// (in the host copies, for the GPU): some such list missed memory this
/// frame or the one before. A list that missed computed from zeros, and
/// the lists after it compute from its results in the host copies, the
/// BVH builder's write addresses among them, so withholding only the lists
/// that missed broke the title's own data (run drops1: an AABB's +inf/-inf
/// in a pointer the title followed). The frame before counts too: its
/// lists' results are read in this one, before this frame's first miss.
pub(crate) fn withholding() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    withheld_in(FRAMES.load(Relaxed), MISSED_IN.load(Relaxed))
}

fn withheld_in(frame: u64, missed: u64) -> bool {
    missed != MISS_NEVER && frame <= missed.saturating_add(1)
}

/// Title memory whose host copies hold what shaders wrote this frame and
/// the frame withheld ([`withholding`]; ranges).
static DROPPED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// Shaders wrote `[address, address + len)` of title memory in host copies
/// and the submission withheld it: the copies take title memory's bytes
/// again at their next refresh, from right after the submission if a list
/// of it missed (its results would feed the frame's later submissions:
/// garbage BVH nodes over meshlet buffers, run shards20), else from the
/// frame's end ([`retake_dropped`]).
pub(crate) fn drop_withheld(address: usize, len: usize) {
    if SUBMISSION_MISSED.load(std::sync::atomic::Ordering::Relaxed) {
        crate::watch::retake(address, len);
    } else {
        DROPPED.lock().unwrap_or_else(|e| e.into_inner()).push((address, len));
    }
}

/// At a frame's end: what the frame withheld leaves the host copies, so
/// that results computed from memory with no copy (garbage record arrays
/// and node pointers of the BVH builder) do not feed later frames whose
/// writes go back (a box16 node's f16 bounds over a title object, run
/// textures9). Each copy holding such memory takes it from title memory at
/// its next refresh, through its tracker.
fn retake_dropped() {
    let dropped = std::mem::take(&mut *DROPPED.lock().unwrap_or_else(|e| e.into_inner()));
    for (address, len) in dropped {
        crate::watch::retake(address, len);
    }
}

/// Logs what title memory did since the last call, if anything: a line per
/// presented frame while shaders use it.
pub(crate) fn log_frame() {
    FRAMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    retake_dropped();
    let s = stats(std::mem::take);
    if s.uses.is_empty() && s.written + s.withheld + s.withheld_bytes + s.missed_pages + s.missed_regions == 0 {
        return;
    }
    let mut uses: Vec<(&String, &u64)> = s.uses.iter().collect();
    uses.sort_by(|a, b| b.1.cmp(a.1));
    let uses: Vec<String> = uses.iter().take(32).map(|(p, n)| format!("{n} {p}")).collect();
    let missed: Vec<String> = s.first_missed.iter().map(|a| format!("{a:#x}")).collect();
    tracing::info!(
        "title memory this frame: {} draws/dispatches ({}), {} page tables, {} pages \
         copied back, {} withheld and {:.1} MB of views kept (their list read memory with no copy), missed {} pages \
         and {} 256 MiB regions with no copy (first: {})",
        s.uses.values().sum::<u64>(),
        uses.join(", "),
        s.tables,
        s.written,
        s.withheld,
        s.withheld_bytes as f64 / 1e6,
        s.missed_pages,
        s.missed_regions,
        missed.join(" ")
    );
}

/// Our view heap for lists that bind none of the title's (dynamic slots
/// only).
pub(crate) fn heap() -> Option<&'static crate::descriptor::host::HostHeap> {
    static HEAP: std::sync::OnceLock<Option<crate::descriptor::host::HostHeap>> =
        std::sync::OnceLock::new();
    HEAP.get_or_init(|| crate::descriptor::host::HostHeap::new(false, 0))
        .as_ref()
}

/// The page table for host copies of title memory `copies` (start,
/// bytes), copy k's view pair at heap index `pairs[k]`, `null` the null
/// pair: the table's dwords, the level-1 index of each block, and the copy
/// each entry names. At most [`CAPACITY`] blocks besides the null one.
fn table(copies: &[(u64, u64)], pairs: &[u32], null: u32) -> (Vec<u32>, Vec<usize>, Vec<Option<usize>>) {
    let mut order: Vec<usize> = (0..copies.len()).collect();
    order.sort_by_key(|&k| std::cmp::Reverse(copies[k].1));
    let mut level1 = vec![0u32; LEVEL1];
    // Block 0 is the null block (no copy).
    let mut blocks = vec![usize::MAX];
    let mut owner: Vec<Option<(usize, bool)>> = vec![None; BLOCK];
    let mut full = false;
    for &k in &order {
        let (start, len) = copies[k];
        if len == 0 || start + len > 1 << 40 {
            continue;
        }
        for page in start >> 16..=(start + len - 1) >> 16 {
            let l1 = (page >> 12) as usize;
            if level1[l1] == 0 {
                if blocks.len() > CAPACITY {
                    full = true;
                    continue;
                }
                level1[l1] = blocks.len() as u32;
                blocks.push(l1);
                owner.resize(owner.len() + BLOCK, None);
            }
            let entry = level1[l1] as usize * BLOCK + (page & 0xFFF) as usize;
            // Larger copies come first: a copy holding the whole page takes
            // it from them; one holding part of it only takes it if free.
            let whole = page << 16 >= start && (page + 1) << 16 <= start + len;
            if whole || owner[entry].is_none() {
                owner[entry] = Some((k, whole));
            }
        }
    }
    if full {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(CAPACITY, "title memory copies in more 256 MiB regions than a page table has room for: the rest read as missing"));
    }
    let mut dwords = level1;
    for o in &owner {
        let entry = match *o {
            Some((k, _)) => [pairs[k], copies[k].0 as u32],
            None => [null, 0],
        };
        dwords.extend(entry);
    }
    (dwords, blocks, owner.into_iter().map(|o| o.map(|o| o.0)).collect())
}

impl Shared {
    /// A page table for `heap`, named nothing yet (written at the first
    /// submission that uses it).
    fn new(heap: &HostHeap) -> Option<Shared> {
        let bytes = (LEVEL1 + (CAPACITY + 1) * BLOCK * 2) as u64 * 4;
        let h = crate::host::host()?;
        let (table, data) = h.upload_buffer(bytes)?;
        crate::host::name(&table, || "title memory page table".into());
        let null = heap.pair()?;
        heap.raw_pair_at(null, None, 0);
        let want_vram = h.vram_shadow_budget() > 0 || table_ring_on();
        let vram = (want_vram && crate::host::admit_local_vram(bytes, true))
            .then(|| h.default_uav_buffer(bytes))
            .flatten();
        // SAFETY: a live buffer.
        let gpu = unsafe { vram.as_ref().unwrap_or(&table).GetGPUVirtualAddress() };
        Some(Shared {
            host: std::ptr::from_ref(heap) as usize,
            table,
            vram,
            dirty: false,
            data: data as usize,
            gpu,
            ring: Vec::new(),
            ring_next: 0,
            ring_in_use: 0,
            pending_copy: None,
            retired_pairs: Vec::new(),
            null,
            pairs: HashMap::new(),
            generation: u64::MAX,
            table_gen: u64::MAX,
            layout: Arc::default(),
        })
    }

    /// Names every host copy there is now (`now_gen` / `now_table`): view pairs
    /// made for new copies, those of copies gone made null and given back (or
    /// deferred into `retired_pairs` when `flying` with `table_ring=1`), the
    /// table rewritten.
    fn rewrite(&mut self, heap: &HostHeap, now_gen: u64, now_table: u64, flying: bool) {
        let use_ring = flying && table_ring_on() && self.vram.is_some() && self.ring_in_use < RING_SLOTS;
        let copies = crate::shadow::all();
        let live: HashSet<usize> = copies.iter().map(|c| Arc::as_ptr(c) as usize).collect();
        self.pairs.retain(|copy, &mut slot| {
            let keep = live.contains(copy);
            if !keep {
                if use_ring {
                    self.retired_pairs.push(slot);
                } else {
                    heap.raw_pair_at(slot, None, 0);
                    heap.free_pair(slot);
                }
            }
            keep
        });
        let (mut named, mut slots) = (Vec::with_capacity(copies.len()), Vec::with_capacity(copies.len()));
        for c in copies {
            let key = Arc::as_ptr(&c) as usize;
            let slot = match self.pairs.get(&key) {
                Some(&slot) => slot,
                None => {
                    let Some(slot) = heap.pair() else {
                        static ONCE: std::sync::Once = std::sync::Once::new();
                        ONCE.call_once(|| tracing::warn!("no descriptor slots for a title memory copy's views: it reads as missing"));
                        continue;
                    };
                    heap.raw_pair_at(slot, Some(&c.buffer), c.range().1.next_multiple_of(4));
                    self.pairs.insert(key, slot);
                    slot
                }
            };
            named.push(c);
            slots.push(slot);
        }
        let ranges: Vec<(u64, u64)> = named.iter().map(|c| c.range()).collect();
        let (dwords, blocks, owner) = table(&ranges, &slots, self.null);
        let wrote_ring = if use_ring {
            let bytes = (LEVEL1 + (CAPACITY + 1) * BLOCK * 2) as u64 * 4;
            let slot = self.ring_next;
            let ok = if slot < self.ring.len() {
                true
            } else if let Some(h) = crate::host::host()
                && let Some((buf, ptr)) = h.upload_buffer(bytes)
            {
                crate::host::name(&buf, || format!("title memory page table ring {slot}"));
                self.ring.push((buf, ptr as usize));
                true
            } else {
                false
            };
            if ok && slot < self.ring.len() {
                let dst = self.ring[slot].1 as *mut u32;
                // SAFETY: ring upload buffer has room for `CAPACITY` blocks; this
                // slot is not read by any in-flight GPU submission (`ring_in_use < RING_SLOTS`).
                unsafe { std::ptr::copy_nonoverlapping(dwords.as_ptr(), dst, dwords.len()) };
                self.pending_copy = Some(slot);
                self.ring_next = (slot + 1) % RING_SLOTS;
                self.ring_in_use += 1;
                TABLE_RING_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            } else {
                false
            }
        } else {
            false
        };
        if !wrote_ring {
            self.dirty = true;
            if self.vram.is_some() {
                self.pending_copy = Some(usize::MAX);
            }
            // SAFETY: the mapping has room for `CAPACITY` blocks, which `table`
            // keeps to; no submission runs (or GPU settled before this path).
            unsafe { std::ptr::copy_nonoverlapping(dwords.as_ptr(), self.data as *mut u32, dwords.len()) };
        }
        tracing::debug!(copies = ranges.len(), blocks = blocks.len() - 1, ring = wrote_ring, "title memory page table");
        self.layout = Arc::new(Layout {
            bits: named.iter().map(|c| c.dirty_bit()).collect(),
            copies: named,
            blocks,
            owner,
        });
        self.generation = now_gen;
        self.table_gen = now_table;
        stats(|s| s.tables += 1);
    }
}

/// The page table of view heap `key`, as the last submission using it
/// left it.
fn layout(key: usize) -> Arc<Layout> {
    shared()
        .iter()
        .find(|(k, _)| *k == key)
        .map(|(_, s)| s.layout.clone())
        .unwrap_or_default()
}

/// Whether `prepare(key, ...)` would overwrite the in-use page table upload
/// buffer (cannot safely overwrite while an earlier flight is reading it on the GPU).
pub(crate) fn needs_rewrite(key: usize) -> bool {
    let ring = table_ring_on();
    let now_gen = crate::shadow::generation();
    let now_table = crate::shadow::table_generation();
    with_heap(key, |heap| {
        let shared = shared();
        let host = std::ptr::from_ref(heap) as usize;
        let Some((_, s)) = shared.iter().find(|(k, s)| *k == key && s.host == host) else {
            return false;
        };
        if !ring {
            return s.generation != now_gen;
        }
        if s.table_gen == now_table {
            if s.generation != now_gen {
                TABLE_RING_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            return false;
        }
        if s.vram.is_some() {
            if s.ring_in_use < RING_SLOTS {
                return false;
            }
            TABLE_RING_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        true
    })
    .unwrap_or(false)
}

/// Task L (`copy_fast=1`): per-frame byte budget for cold/large `memory::prepare`
/// page-table refreshes so entering a new area spreads uploads across frames instead
/// of a 1-2 GB single-frame spike. Direct draw-bound buffers (`Step::Refresh`) and
/// small buffers (`<= 256 KiB`) are never throttled.
const MEMORY_FRAME_BUDGET: u64 = 48 << 20;
const MEMORY_SMALL_LIMIT: u64 = 256 << 10;
static MEMORY_FRAME_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MEMORY_CURSOR: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub(crate) fn reset_frame_budget() {
    MEMORY_FRAME_BYTES.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// At submission, for a list using title memory with view heap `key`
/// bound: the heap's page table names every host copy there is, each
/// brought up to date (`add` takes a copy's range, once per submission
/// until a step writes title memory).
pub(crate) fn prepare(key: usize, mut add: impl FnMut(&Arc<Shadow>, usize, usize)) {
    let ring = table_ring_on();
    let layout = with_heap(key, |heap| {
        let mut shared = shared();
        let host = std::ptr::from_ref(heap) as usize;
        let (_, s) = shared.iter_mut().find(|(k, s)| *k == key && s.host == host)?;
        let now_gen = crate::shadow::generation();
        let now_table = crate::shadow::table_generation();
        if ring {
            if s.table_gen != now_table {
                s.rewrite(heap, now_gen, now_table, crate::host::late_flying());
            } else if s.generation != now_gen {
                s.generation = now_gen;
                TABLE_RING_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        } else if s.generation != now_gen {
            s.rewrite(heap, now_gen, now_table, false);
        }
        Some(s.layout.clone())
    })
    .flatten();
    // Copies the title has not written since they took it are passed by
    // without touching them (the table names every copy, ~4,700 in the world).
    let fast = crate::watch::copy_fast();
    for l in layout.iter() {
        if !fast {
            for (c, bit) in l.copies.iter().zip(&l.bits) {
                if !crate::watch::clean_bit(*bit) {
                    let (start, len) = c.range();
                    add(c, start as usize, len as usize);
                }
            }
            continue;
        }
        let n = l.copies.len();
        if n == 0 {
            continue;
        }
        let start_idx = MEMORY_CURSOR.load(std::sync::atomic::Ordering::Relaxed) % n;
        let mut next_cursor = start_idx;
        let mut budget_hit = false;
        for step in 0..n {
            let i = (start_idx + step) % n;
            let bit = l.bits[i];
            if crate::watch::clean_bit(bit) {
                continue;
            }
            let c = &l.copies[i];
            let dirty_pages = c.dirty_pages();
            if dirty_pages == 0 {
                continue;
            }
            let dirty_bytes = (dirty_pages as u64) * (crate::watch::PAGE as u64);
            if dirty_bytes <= MEMORY_SMALL_LIMIT {
                let (start, len) = c.range();
                add(c, start as usize, len as usize);
                continue;
            }
            if budget_hit {
                continue;
            }
            let used = MEMORY_FRAME_BYTES.load(std::sync::atomic::Ordering::Relaxed);
            if used >= MEMORY_FRAME_BUDGET {
                budget_hit = true;
                next_cursor = i;
                continue;
            }
            let rem = MEMORY_FRAME_BUDGET - used;
            if dirty_bytes <= rem {
                MEMORY_FRAME_BYTES.fetch_add(dirty_bytes, std::sync::atomic::Ordering::Relaxed);
                let (start, len) = c.range();
                add(c, start as usize, len as usize);
                next_cursor = (i + 1) % n;
            } else {
                // Brand-new or heavily dirtied large buffer (e.g. 50-174 MiB):
                // stream a contiguous slice of dirty pages within the frame budget
                // (>= 4 MiB guaranteed progress) and resume from here next frame.
                let max_pages = (rem / crate::watch::PAGE as u64).max(64) as usize;
                if let Some((a, b)) = c.dirty_slice(max_pages) {
                    MEMORY_FRAME_BYTES.fetch_add(
                        (max_pages as u64) * (crate::watch::PAGE as u64),
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    add(c, a, b - a);
                }
                budget_hit = true;
                next_cursor = i;
            }
        }
        MEMORY_CURSOR.store(next_cursor, std::sync::atomic::Ordering::Relaxed);
    }
}

/// `list` uses title memory with view heap `key` bound: the heap's page
/// table (made on first use) and a page bitmap of the list's, the table
/// brought up to date at each submission of the list, its written pages
/// copied back after.
pub(crate) fn bind(list: &HostList, key: usize) -> Option<Map> {
    let table = with_heap(key, |heap| {
        let mut shared = shared();
        let host = std::ptr::from_ref(heap) as usize;
        if let Some((_, s)) = shared.iter_mut().find(|(k, s)| *k == key && s.host == host) {
            // If `table_ring=1` was toggled live after `Shared::new()`, lazily
            // promote to a fixed-VA VRAM page table so newly recorded lists use
            // ring-buffered GPU copies within 1 frame (no restart needed).
            if table_ring_on() && s.vram.is_none() {
                let bytes = (LEVEL1 + (CAPACITY + 1) * BLOCK * 2) as u64 * 4;
                if let Some(h) = crate::host::host()
                    && crate::host::admit_local_vram(bytes, true)
                    && let Some(vram) = h.default_uav_buffer(bytes)
                {
                    // SAFETY: a live buffer.
                    s.gpu = unsafe { vram.GetGPUVirtualAddress() };
                    s.vram = Some(vram);
                    s.pending_copy = Some(usize::MAX);
                }
            }
            list.keep(s.vram.as_ref().unwrap_or(&s.table));
            return Some(s.gpu);
        }
        // A released heap's table goes with it (lists that name it hold it).
        shared.retain(|(k, _)| *k != key);
        let s = Shared::new(heap)?;
        list.keep(s.vram.as_ref().unwrap_or(&s.table));
        let gpu = s.gpu;
        shared.push((key, s));
        Some(gpu)
    })
    .flatten()?;
    let bits = (CAPACITY + 1) * BLOCK;
    let h = crate::host::host()?;
    let (bitmap, data) = h.shared_buffer(BITMAP_BYTES)?;
    crate::host::name(&bitmap, || "title memory written pages".into());
    let words = bits / 32;
    // SAFETY: our mapped buffer of at least `words` dwords.
    unsafe { std::ptr::write_bytes(data.cast::<u32>(), 0, words) };
    let vram_bitmap = (h.vram_shadow_budget() > 0 && crate::host::admit_local_vram(BITMAP_BYTES, true))
        .then(|| h.default_uav_buffer(BITMAP_BYTES))
        .flatten();
    // SAFETY: a live buffer.
    let dirty = unsafe { vram_bitmap.as_ref().unwrap_or(&bitmap).GetGPUVirtualAddress() };
    list.keep(&bitmap);
    if let Some(vram) = vram_bitmap {
        list.keep(&vram);
        let ram = bitmap.clone();
        list.defer_host(move || queue_active_bitmap(vram.clone(), ram.clone()));
    }
    list.defer_memory(key);
    let precise: Arc<Mutex<Vec<(u64, u64)>>> = Arc::default();
    let byte_for_byte = precise.clone();
    let data = data as usize;
    list.defer_missed(move || {
        let l = layout(key);
        // SAFETY: the bitmap is mapped and the list's run is over.
        let marks = unsafe { std::slice::from_raw_parts(data as *const u32, words) };
        marks.iter().enumerate().any(|(w, &mark)| {
            (0..32).filter(|b| mark >> b & 1 != 0).any(|b| {
                let entry = w * 32 + b;
                entry / BLOCK == 0 || l.blocks.get(entry / BLOCK).is_none() || l.owner.get(entry).is_none_or(|o| o.is_none())
            })
        })
    });
    list.defer_after(move || {
        let Layout { copies, blocks, owner, .. } = &*layout(key);
        let precise = byte_for_byte.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the bitmap is mapped and the list's run is over.
        let marks = unsafe { std::slice::from_raw_parts_mut(data as *mut u32, words) };
        let (mut pages, mut regions, mut missed) = (0, 0, Vec::new());
        let mut writes = Vec::new();
        for (w, mark) in marks.iter_mut().enumerate() {
            let mut bits = std::mem::take(mark);
            while bits != 0 {
                let entry = w * 32 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let (block, page) = (entry / BLOCK, entry % BLOCK);
                // Block 0's bits are 256 MiB regions with no block.
                let Some(&l1) = blocks.get(block).filter(|_| block != 0) else {
                    regions += 1;
                    missed.push((entry as u64) << 28);
                    continue;
                };
                let at = (l1 << 28 | page << 16) as u64;
                match owner.get(entry) {
                    Some(_) if precise.iter().any(|&(a, n)| a < at + (1 << 16) && at < a + n) => {}
                    Some(Some(k)) => writes.push((*k, at)),
                    _ => {
                        pages += 1;
                        missed.push(at);
                    }
                }
            }
        }
        // What shaders computed from memory with no copy (read as zeros) is
        // not the console's: it does not go into title memory, where it broke
        // the title's own data (garbage pointers in title threads, run c1),
        // nor while any list using title memory misses ([`withholding`]).
        let withheld = if pages + regions > 0 || withholding() { writes.len() as u64 } else { 0 };
        if withheld > 0 {
            for &(_, at) in &writes {
                drop_withheld(at as usize, 1 << 16);
            }
        }
        let mut written = 0;
        for &(k, at) in writes.iter().take_while(|_| withheld == 0) {
            let n = copies[k].copy_back_page(at as usize);
            tracing::debug!(
                page = format_args!("{at:#x}"),
                copy = format_args!("{:#x?}", copies[k].range()),
                bytes = n,
                "title memory page written back"
            );
            written += 1;
        }
        stats(|s| {
            s.written += written;
            s.withheld += withheld;
            s.missed_pages += pages;
            s.missed_regions += regions;
            let room = 4usize.saturating_sub(s.first_missed.len());
            s.first_missed.extend(missed.into_iter().take(room));
        });
    });
    Some(Map {
        table,
        dirty,
        precise,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes of lists using title memory are held back from a frame with a
    /// miss through the next one, then go back again.
    #[test]
    fn a_miss_holds_back_its_frame_and_the_next() {
        assert!(!withheld_in(0, MISS_NEVER));
        assert!(!withheld_in(u64::MAX, MISS_NEVER));
        assert!(withheld_in(7, 7));
        assert!(withheld_in(8, 7), "the next frame reads this one's results");
        assert!(!withheld_in(9, 7));
    }

    /// The shader's lookup (`victory_shader` lowering) over a table's
    /// dwords: the view index and the byte offset in that view.
    fn look_up(dwords: &[u32], address: u64) -> (u32, u32) {
        let (lo, hi) = (address as u32, (address >> 32) as u32);
        let inside = hi < 256;
        let l1 = if inside { hi << 4 | lo >> 28 } else { 0 };
        let block = if inside { dwords[l1 as usize] } else { 0 };
        let entry = block << 12 | (lo >> 16 & 0xFFF);
        let at = 4096 + 2 * entry as usize;
        (dwords[at], lo.wrapping_sub(dwords[at + 1]))
    }

    #[test]
    fn addresses_find_the_copy_holding_them() {
        // A 4 MiB window, a buffer inside it from 0x40_0000+0x1_8000
        // (pages in part), and a buffer above 4 GiB.
        let copies = [
            (0x40_0000, 0x40_0000),
            (0x41_8000, 0x3_0000),
            (0xd_1234_0000, 0x2_0000),
        ];
        let (dwords, blocks, owner) = table(&copies, &[102, 104, 106], 100);
        // Window, whole pages of the inner buffer, the high buffer.
        assert_eq!(look_up(&dwords, 0x40_0010), (102, 0x10));
        assert_eq!(look_up(&dwords, 0x42_0004), (104, 0x8004));
        assert_eq!(look_up(&dwords, 0xd_1235_fffc), (106, 0x1_fffc));
        // Pages the inner buffer holds in part stay the window's.
        assert_eq!(look_up(&dwords, 0x41_8000), (102, 0x1_8000));
        assert_eq!(look_up(&dwords, 0x44_0000), (102, 0x4_0000));
        // No copy, and above 2^40: the null pair, which reads nothing.
        assert_eq!(look_up(&dwords, 0x9000_0000).0, 100);
        assert_eq!(look_up(&dwords, 0x200_0000_0000).0, 100);
        // Entries map back to their copy and page.
        let entry = |a: u64| blocks.iter().position(|&l| l == (a >> 28) as usize).unwrap() * BLOCK
            + (a >> 16 & 0xFFF) as usize;
        assert_eq!(owner[entry(0x42_0000)], Some(1));
        assert_eq!(owner[entry(0xd_1234_0000)], Some(2));
        assert_eq!(blocks.len(), 3, "null, low 256 MiB, the high buffer's");
    }

    /// Copies in more regions than a table has room for: the largest are
    /// named, the rest read as missing; the table fits its buffer.
    #[test]
    fn a_full_table_names_the_largest_copies() {
        let copies: Vec<(u64, u64)> = (0..CAPACITY as u64 + 2).map(|k| (k << 28, 0x1_0000 + k)).collect();
        let pairs: Vec<u32> = (0..copies.len() as u32).map(|k| 10 + 2 * k).collect();
        let (dwords, blocks, _) = table(&copies, &pairs, 4);
        assert_eq!(blocks.len(), CAPACITY + 1);
        assert_eq!(dwords.len(), LEVEL1 + (CAPACITY + 1) * BLOCK * 2);
        assert_eq!(look_up(&dwords, (CAPACITY as u64 + 1) << 28).0, pairs[CAPACITY + 1]);
        assert_eq!(look_up(&dwords, 0).0, 4, "the smallest copy is left out");
    }

    /// Reads 4 dwords of title memory at (`lo`, `hi`) through the page
    /// table and the heap's views, as translated shaders do, into `dst`
    /// from byte `at`.
    const SOURCE: &str = r#"
#define RS "DescriptorTable(SRV(t0, numDescriptors=unbounded)), SRV(t0, space=2), UAV(u0), RootConstants(num32BitConstants=3, b0)"
ByteAddressBuffer views[] : register(t0);
ByteAddressBuffer table : register(t0, space2);
RWByteAddressBuffer dst : register(u0);
cbuffer c : register(b0) { uint lo; uint hi; uint at; }
[RootSignature(RS)]
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint a = lo + id.x * 4;
    bool inside = hi < 256;
    uint l1 = inside ? (hi << 4 | a >> 28) : 0;
    uint block = inside ? table.Load(l1 * 4) : 0;
    uint entry = block << 12 | (a >> 16 & 0xFFF);
    uint2 e = table.Load2((4096 + 2 * entry) * 4);
    dst.Store(at + id.x * 4, views[NonUniformResourceIndex(e.x)].Load(a - e.y));
}
"#;

    fn pipeline(source: &str) -> (
        windows::Win32::Graphics::Direct3D12::ID3D12RootSignature,
        windows::Win32::Graphics::Direct3D12::ID3D12PipelineState,
    ) {
        use windows::Win32::Graphics::Direct3D::Fxc::{D3DCOMPILE_ENABLE_UNBOUNDED_DESCRIPTOR_TABLES, D3DCompile};
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::core::s;
        let host = crate::host::host().unwrap();
        let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
        // SAFETY: the source and names outlive the call; the errors are text.
        unsafe {
            let made = D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                s!("memory"),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                D3DCOMPILE_ENABLE_UNBOUNDED_DESCRIPTOR_TABLES,
                0,
                &mut code,
                Some(&mut errors),
            );
            let text = errors.map(|e| String::from_utf8_lossy(std::slice::from_raw_parts(e.GetBufferPointer().cast::<u8>(), e.GetBufferSize())).into_owned());
            assert!(made.is_ok(), "{text:?}");
        }
        let code = code.unwrap();
        // SAFETY: the blob's own bytes; a compiled shader with its root
        // signature inside.
        unsafe {
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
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

    /// A copy's view pair, in view heap `key`'s table.
    fn pair_of(key: usize, copy: &Arc<Shadow>) -> Option<u32> {
        shared()
            .iter()
            .find(|(k, _)| *k == key)?
            .1
            .pairs
            .get(&(Arc::as_ptr(copy) as usize))
            .copied()
    }

    /// Two lists of a submission read title memory through one page table;
    /// the copies' views stay where they are for later lists and
    /// submissions, also when another copy comes; none takes a per-draw
    /// dynamic slot.
    #[test]
    fn lists_share_a_table_and_copies_keep_their_views() {
        use crate::watch::PAGE;
        let (Some(host), Some(views)) = (crate::host::host(), heap()) else {
            return; // no host GPU here
        };
        let (root, pso) = pipeline(SOURCE);
        let (out, at) = host.shared_buffer(256).unwrap();
        // SAFETY: a live buffer.
        let out_gpu = unsafe { out.GetGPUVirtualAddress() };
        // Title memory (below 2^40, as the runtime places it): 1, 2 and
        // (from the second submission on) 1 page, write-watched as its pools.
        let pool = |pages: usize| -> usize {
            use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
            (0..256u64)
                .map(|k| 0x40_0000_0000 + (k << 28))
                // SAFETY: a fresh allocation where nothing is mapped, or none.
                .map(|hint| unsafe { VirtualAlloc(hint as *const _, pages * PAGE, MEM_RESERVE | MEM_COMMIT | crate::watch::tests::MEM_WRITE_WATCH, PAGE_READWRITE) } as usize)
                .find(|&p| p != 0)
                .expect("memory below 2^40")
        };
        let memory = [pool(1), pool(2), pool(1)];
        let copy = |p: usize, pages: usize| {
            crate::shadow::register(p, p as u64, (pages * PAGE) as u64);
            crate::shadow::find(p as u64, (pages * PAGE) as u64).unwrap()
        };
        let (a, b) = (copy(memory[0], 1), copy(memory[1], 2));
        let lists = [host.new_list().unwrap(), host.new_list().unwrap()];
        // Each list reads 4 dwords at its address into its 16 bytes of `out`.
        let record = |reads: [usize; 2]| -> Vec<Map> {
            let maps: Vec<Map> = lists.iter().map(|l| bind(l, OURS).expect("a page table")).collect();
            for (k, (list, &address)) in lists.iter().zip(&reads).enumerate() {
                let constants = [address as u32, (address >> 32) as u32, 16 * k as u32];
                // SAFETY: an open list, live objects of ours.
                unsafe {
                    list.list.SetDescriptorHeaps(&[Some(views.heap.clone())]);
                    list.list.SetComputeRootSignature(&root);
                    list.list.SetComputeRootDescriptorTable(0, views.gpu(0));
                    list.list.SetComputeRootShaderResourceView(1, maps[k].table);
                    list.list.SetComputeRootUnorderedAccessView(2, out_gpu);
                    list.list.SetComputeRoot32BitConstants(3, 3, constants.as_ptr().cast(), 0);
                    list.list.SetPipelineState(&pso);
                    list.list.Dispatch(1, 1, 1);
                }
                list.close();
            }
            maps
        };
        // The title writes after recording, before submitting.
        let fill = |p: usize, base: u32| {
            for k in 0..4 {
                // SAFETY: our pool (a guarded page faults into the handler).
                unsafe { (p as *mut u32).add(k).write_volatile(base + k as u32) };
            }
        };
        let read = || -> Vec<u32> {
            // SAFETY: the mapped output, the GPU done with it.
            unsafe { std::slice::from_raw_parts(at.cast::<u32>(), 8).to_vec() }
        };
        let maps = record([memory[0] + 16, memory[1] + PAGE]);
        assert_eq!(maps[0].table, maps[1].table, "one table for the heap");
        assert_ne!(maps[0].dirty, maps[1].dirty, "a bitmap per list");
        fill(memory[0] + 16, 0x100);
        fill(memory[1] + PAGE, 0x200);
        host.execute(&[&lists[0], &lists[1]]);
        assert_eq!(read(), [0x100, 0x101, 0x102, 0x103, 0x200, 0x201, 0x202, 0x203]);
        let pairs = (pair_of(OURS, &a).unwrap(), pair_of(OURS, &b).unwrap());
        assert!(pairs.0 >= 1 << 18 && pairs.1 >= 1 << 18, "past the dynamic slots");
        // A second submission, after a third copy came.
        let c = copy(memory[2], 1);
        for list in &lists {
            list.reset();
        }
        record([memory[2] + 32, memory[0] + 16]);
        fill(memory[2] + 32, 0x300);
        fill(memory[0] + 16, 0x400);
        host.execute(&[&lists[0], &lists[1]]);
        assert_eq!(read(), [0x300, 0x301, 0x302, 0x303, 0x400, 0x401, 0x402, 0x403]);
        assert_eq!((pair_of(OURS, &a).unwrap(), pair_of(OURS, &b).unwrap()), pairs, "views kept");
        assert!(pair_of(OURS, &c).is_some());
        for (&p, copy) in memory.iter().zip([a, b, c]) {
            crate::shadow::unregister(p, p as u64);
            drop(copy);
        }
    }

    /// Writes `value` at (`lo`, `hi`) through the page table, marking its
    /// page as translated shaders do, and with `missing_hi` non-zero reads
    /// (`missing_lo`, `missing_hi`), marking it if no copy holds it.
    const WRITE: &str = r#"
#define RS "DescriptorTable(UAV(u0, numDescriptors=unbounded)), SRV(t0, space=2), UAV(u0, space=2), RootConstants(num32BitConstants=5, b0)"
RWByteAddressBuffer views[] : register(u0);
ByteAddressBuffer table : register(t0, space2);
RWByteAddressBuffer dirty : register(u0, space2);
cbuffer c : register(b0) { uint lo; uint hi; uint value; uint missing_lo; uint missing_hi; }
void access(uint a, uint h, bool write) {
    bool inside = h < 256;
    uint l1 = inside ? (h << 4 | a >> 28) : 0;
    uint block = inside ? table.Load(l1 * 4) : 0;
    uint entry = block << 12 | (a >> 16 & 0xFFF);
    uint2 e = table.Load2((4096 + 2 * entry) * 4);
    bool miss = e.x == table.Load(4096 * 4);
    uint n = miss && block == 0 ? l1 : entry;
    if (write || miss) {
        dirty.InterlockedOr(n >> 5 << 2, 1u << (n & 31));
    }
    if (write && !miss) {
        views[NonUniformResourceIndex(e.x + 1)].Store(a - e.y, value);
    }
}
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    access(lo, hi, true);
    if (missing_hi != 0) {
        access(missing_lo, missing_hi, false);
    }
}
"#;

    /// What a submission that missed memory wrote through the page table
    /// leaves the host copies right after it, so the next submission reads
    /// title memory's bytes (run shards20: garbage BVH nodes over meshlet
    /// buffers until the frame's end); one that missed nothing leaves its
    /// writes in the copies.
    #[test]
    fn a_submission_that_missed_leaves_the_copies_at_once() {
        use crate::watch::PAGE;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let (Some(host), Some(views)) = (crate::host::host(), heap()) else {
            return; // no host GPU here
        };
        let ((write_root, writer), (read_root, reader)) = (pipeline(WRITE), pipeline(SOURCE));
        let (out, out_cpu) = host.shared_buffer(256).unwrap();
        // SAFETY: a live buffer.
        let out_gpu = unsafe { out.GetGPUVirtualAddress() };
        // A page of title memory below 2^40, write-watched as the pools.
        let p = (0..256u64)
            .map(|k| 0x50_0000_0000 + (k << 28))
            // SAFETY: a fresh allocation where nothing is mapped, or none.
            .map(|hint| unsafe { VirtualAlloc(hint as *const _, PAGE, MEM_RESERVE | MEM_COMMIT | crate::watch::tests::MEM_WRITE_WATCH, PAGE_READWRITE) } as usize)
            .find(|&p| p != 0)
            .expect("memory below 2^40");
        let at = p + 16;
        // SAFETY: our pool, not guarded yet.
        unsafe { (at as *mut u32).write_volatile(0x11) };
        crate::shadow::register(p, p as u64, PAGE as u64);
        let copy = crate::shadow::find(p as u64, PAGE as u64).unwrap();
        let list = host.new_list().unwrap();
        // One submission of one dispatch; the list is open again after it.
        let submit = |root: &windows::Win32::Graphics::Direct3D12::ID3D12RootSignature,
                      pso: &windows::Win32::Graphics::Direct3D12::ID3D12PipelineState,
                      uav: Option<u64>,
                      constants: &[u32]| {
            let map = bind(&list, OURS).expect("a page table");
            // SAFETY: an open list, live objects of ours.
            unsafe {
                list.list.SetDescriptorHeaps(&[Some(views.heap.clone())]);
                list.list.SetComputeRootSignature(root);
                list.list.SetComputeRootDescriptorTable(0, views.gpu(0));
                list.list.SetComputeRootShaderResourceView(1, map.table);
                list.list.SetComputeRootUnorderedAccessView(2, uav.unwrap_or(map.dirty));
                list.list.SetComputeRoot32BitConstants(3, constants.len() as u32, constants.as_ptr().cast(), 0);
                list.list.SetPipelineState(pso);
                list.list.Dispatch(1, 1, 1);
            }
            list.close();
            host.execute(&[&list]);
            list.reset();
        };
        let write = |value: u32, miss: bool| {
            // Memory no copy holds, in a 256 MiB region with no block.
            let missing: u64 = if miss { 0xff_f000_0000 } else { 0 };
            let constants = [at as u32, (at >> 32) as u32, value, missing as u32, (missing >> 32) as u32];
            submit(&write_root, &writer, None, &constants);
        };
        let read = || -> u32 {
            submit(&read_root, &reader, Some(out_gpu), &[at as u32, (at >> 32) as u32, 0]);
            // SAFETY: the mapped output, the GPU done with it.
            unsafe { out_cpu.cast::<u32>().read_volatile() }
        };
        // SAFETY: our pool.
        let title = || unsafe { (at as *const u32).read_volatile() };
        write(0x33, true);
        // Another test's submission may have refreshed the copy already.
        let held = copy.read_host(at as u64, 1)[0];
        assert!(!copy.clean() || held == 0x11, "the written page counts as changed at once");
        assert_eq!(title(), 0x11, "nothing went back");
        assert_eq!(read(), 0x11, "the next submission reads title memory's bytes");
        // Unless another test ends a frame meanwhile (its retake is right).
        let frame = FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        write(0x44, false);
        let kept = read();
        if FRAMES.load(std::sync::atomic::Ordering::Relaxed) == frame {
            assert_eq!(kept, 0x44, "a submission that missed nothing keeps its writes");
        }
        crate::shadow::unregister(p, p as u64);
        drop(copy);
    }
}
