//! Live runtime tuning (`VICTORY_LIVE_FILE`, diagnostics builds only).
//!
//! Polls a plain `key=value` text file at most once per second (on mtime/size
//! change) so settings can be toggled without restarting the title:
//!
//! - `gi_standin` = `off` | `0` | `1` | `v` | `r,g,b` | `r,g,b,a`
//! - `gi_standin_skip` = `0` | `1`
//! - `root_view_lenient` = `0` | `1`
//! - `indirect_rest` = `0` | `1`
//! - `mesh_test` = `all` | `skip` | `keep:<hex-digits>`
//! - `show_after` = `0` | `1` (show neutral 1x1 grey until new texture's upload submission finishes)
//! - `skip_shaders` = `` | `off` | `<hex>,<hex>,...` (live shader skip list; 8..=16 hex prefix or full hash)
//! - `guard_rest` = `0` | `1` (3000 us) | `<microseconds>` (leave faulted guard page open during rest)
//! - `open_one_view` = `0` | `1` (write fault opens faulting view only, leaving aliases read-only)
//! - `same_records` = `0` | `1` (skip writing identical descriptor records onto guarded heap pages)
//! - `declare_once` = `0` | `1` (deduplicate HostList::defer_gpu_write until title memory is written)
//! - `mesh_batch` = `0` | `1` (8) | `2..=32` (batch indirect mesh fallback draws into 3-phase passes)
//! - `safe_copy` = `0` | `1` (user-space rep movsb copies instead of ReadProcessMemory syscalls)
//! - `sync_in_place` = `0` | `1` (AVX2 32-byte in-place descriptor heap diff instead of full page scan)
//! - `join_barriers` = `0` | `1` (coalesce consecutive ResourceBarrier calls on host command lists)
//! - `async_submit` = `0` | `1` (run host GPU submissions on a background worker thread)
//! - `skip_draw_tables` = `0` | `1` (leave per-draw table descriptor slots to their draws in sync_heaps)
//! - `one_flight` = `0` | `1` (non-blocking Host::execute with 1 flight in air + landing thread copy-back)
//! - `present_queue` = `0` | `1` (queue PresentX on worker lane with frames_most=1 so next frame overlaps)
//! - `fast_record` = `0` | `1` (lock-free HostHeap::mirror fast path via made_fast atomics)
//! - `indirect_clamp` = `0` | `1` (clamp ExecuteIndirect arguments on GPU; default 1, 0 = bypass)
//! - `indirect_window` = `0` | `1` (clamp consecutive single-record indirect draws in one window; default 0)
//! - `thin` = startup-only via `VICTORY_THIN=1` (live toggle ignored to avoid reset race)
//! - `shot` = `1` (saves `live_<n>_<settings>.png` on the next present and resets to `shot=0`)

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant, SystemTime};

/// Default dim sky-tinted linear HDR ambient used by `gi_standin=1`.
pub(crate) const GI_STANDIN_DEFAULT: [f32; 4] = [0.04, 0.05, 0.07, 1.0];

// Lock-free hot-path state (initialized once from environment variables, then
// updated only when the live file changes).
static INIT: OnceLock<()> = OnceLock::new();
static GI_ON: AtomicBool = AtomicBool::new(false);
static GI_RGBA: [AtomicU32; 4] = [
    AtomicU32::new(0),
    AtomicU32::new(0),
    AtomicU32::new(0),
    AtomicU32::new(0),
];
static GI_SKIP: AtomicBool = AtomicBool::new(false);
static ROOT_VIEW_LENIENT: AtomicBool = AtomicBool::new(false);
static INDIRECT_REST: AtomicU32 = AtomicU32::new(1);
/// `0` = all meshes run; `0x1_0000` = skip all; `0x2_0000 | mask` = keep nibbles in `mask`.
static MESH_TEST: AtomicU32 = AtomicU32::new(0);
static SHOW_AFTER: AtomicBool = AtomicBool::new(false);
static SKIP_SHADERS_ACTIVE: AtomicBool = AtomicBool::new(false);
static SKIP_SHADERS_GEN: AtomicU64 = AtomicU64::new(1);
static SKIP_SHADERS: RwLock<Vec<String>> = RwLock::new(Vec::new());
static SKIP_SHADERS_COUNT: AtomicU64 = AtomicU64::new(0);
static GUARD_REST_US: AtomicU64 = AtomicU64::new(3000);
static OPEN_ONE_VIEW: AtomicBool = AtomicBool::new(true);
static SAME_RECORDS: AtomicBool = AtomicBool::new(true);
static DECLARE_ONCE: AtomicBool = AtomicBool::new(true);
static MESH_BATCH: AtomicU32 = AtomicU32::new(0);
static SAFE_COPY: AtomicBool = AtomicBool::new(false);
static SYNC_IN_PLACE: AtomicBool = AtomicBool::new(false);
static JOIN_BARRIERS: AtomicBool = AtomicBool::new(false);
static ASYNC_SUBMIT: AtomicBool = AtomicBool::new(false);
static SKIP_DRAW_TABLES: AtomicBool = AtomicBool::new(false);
static ONE_FLIGHT: AtomicBool = AtomicBool::new(false);
static PRESENT_QUEUE: AtomicBool = AtomicBool::new(false);
static FAST_RECORD: AtomicBool = AtomicBool::new(false);
static INDIRECT_CLAMP: AtomicBool = AtomicBool::new(true);
static INDIRECT_WINDOW: AtomicBool = AtomicBool::new(false);
static THIN: AtomicBool = AtomicBool::new(false);
static AUDIO: AtomicBool = AtomicBool::new(true);
static EXACT_PARENT_PAGES: AtomicBool = AtomicBool::new(true);
static CACHE_LOOSE: AtomicBool = AtomicBool::new(true);
// main33 ports (all default OFF; vram_shadow_mb is startup-only)
static PORT_GUARD: AtomicBool = AtomicBool::new(false);
static WATCH_INTERVALS: AtomicBool = AtomicBool::new(false);
static PARALLEL_FLUSH: AtomicBool = AtomicBool::new(false);
static PORT_JOURNAL: AtomicBool = AtomicBool::new(false);
/// Bit 0 = heaps (parallel multi-heap sync), bit 1 = short (per-batch view dedup).
static MIRROR_FAST: AtomicU32 = AtomicU32::new(0);
static INDIRECT_KEEP_READABLE: AtomicBool = AtomicBool::new(false);
static VRAM_SHADOW_MB: AtomicU64 = AtomicU64::new(0);
static POOL_RECLAIM: AtomicBool = AtomicBool::new(false);
/// Reserve MiB kept free below local VRAM budget (`0` = disabled; `1` = 1024 MiB).
static VRAM_GATE_MB: AtomicU64 = AtomicU64::new(0);
/// Skip `Viewed::set_seen` on draw-table buffer slots (already refreshed by `readable`).
static SKIP_DRAW_VIEWED: AtomicBool = AtomicBool::new(false);
/// Prewarm heap (bindless) refreshes while the previous flight runs (`prewarm_heaps`).
static PREWARM_HEAPS: AtomicBool = AtomicBool::new(false);
/// Test: occlusion queries answer "hidden" (0 samples) instead of "visible" (`query_zero`).
static QUERY_ZERO: AtomicBool = AtomicBool::new(false);
/// GPU timing of every list's commands, live (`gpu_timing`; lists run one by one while on).
static GPU_TIMING: AtomicBool = AtomicBool::new(false);
/// Mesh fallback batches span viewport/scissor/blend/stencil changes (`batch_state`).
static BATCH_STATE: AtomicBool = AtomicBool::new(false);
/// Mesh fallback pool budget per list and pool in MiB (`mesh_pool_mb`, 1..=256; 0 = env/default).
static MESH_POOL_MB: AtomicU64 = AtomicU64::new(0);
/// Merge compatible mesh-fallback items into one `ExecuteIndirect` per run (`ei_merge`: 0 off, 1 same-roots, 2 +user_data).
static EI_MERGE: AtomicU32 = AtomicU32::new(0);
/// Flatten mesh-fallback runs into one compute + one draw per run (`ei_flat`: 0 off, 1 flatten).
static EI_FLAT: AtomicU32 = AtomicU32::new(0);
/// Reorder provably order-independent runs inside a mesh-fallback batch to merge
/// interleaved same-pipeline draws (`ei_flat_sort`: 0 off, 1 strict, 2 +LE/GE/prepass-EQ).
static EI_FLAT_SORT: AtomicU32 = AtomicU32::new(0);
/// Default recency floor (presented frames) protecting recently used textures from
/// budget eviction (`evict_floor`: 0 = old behaviour, default 8).
pub(crate) const DEFAULT_EVICT_FLOOR: u64 = 8;
/// Minimum frames since last use before budget eviction may give up a host texture.
static EVICT_FLOOR: AtomicU64 = AtomicU64::new(DEFAULT_EVICT_FLOOR);
/// Stamp `already_made` placed texture rebinds so `bindless::uploads` uploads them
/// on the same frame (`stamp_rebound`: 0 off default, 1 on).
static STAMP_REBOUND: AtomicBool = AtomicBool::new(false);
/// Stamp brand-new un-uploaded textures unconditionally even when `show_after` is off
/// (`stamp_new_tex`: 0 off default, 1 on).
static STAMP_NEW_TEX: AtomicBool = AtomicBool::new(false);
/// Task F: fast watch path (`watch_fast`: 0 off default, 1 on).
static WATCH_FAST: AtomicBool = AtomicBool::new(false);
/// Task F: adaptive hot-page guard rest in ms (`hot_rest_ms`: 0 off default, 1..=2000).
static HOT_REST_MS: AtomicU64 = AtomicU64::new(0);
/// Task F: AVX2 compare-and-copy only changed bytes in `Shadow::copy` (`copy_diff`: 0 off default, 1 on).
static COPY_DIFF: AtomicBool = AtomicBool::new(false);
/// Task F: parallel compare + batched guard open/re-guard in `copy_back_marks` (`land_fast`: 0 off default, 1 on).
static LAND_FAST: AtomicBool = AtomicBool::new(false);
/// Task F Phase 2B: multi-flight GPU pipelining (`late_wait`: 0 off default, 1 on).
/// Keeps multiple submissions in flight on the GPU, predicts bottom-of-pipe `ValueWait`s,
/// and settles together only on real CPU-visible hazards, logging per-reason wait ms.
static LATE_WAIT: AtomicBool = AtomicBool::new(false);
/// Task G: eliminate `table` settles via `shadow::table_generation()` + ring-buffered
/// page table upload (`table_ring`: 0 off default, 1 on).
static TABLE_RING: AtomicBool = AtomicBool::new(false);
/// Task G: fast O(written_shadows) hazard check in `late_blocked` instead of rescanning
/// bindless/memory hulls every submission (`late_fast`: 0 off default, 1 on).
static LATE_FAST: AtomicBool = AtomicBool::new(false);
/// Task G: per-thread CPU staging descriptor cache (`CopyDescriptorsSimple`) for buffer
/// views + `readable_seen` reuse on `mirror_for_draw` (`list_views`: 0 off default, 1 on).
static LIST_VIEWS: AtomicBool = AtomicBool::new(false);
/// Task H: skip `sync_heaps_for_submission` on submissions with zero `Step::Heap`
/// lists (`sync_needed`: 0 off default, 1 on).
static SYNC_NEEDED: AtomicBool = AtomicBool::new(false);
/// Task H: copy unaligned root CBVs on GPU via per-list `DEFAULT` scratch instead
/// of CPU `Step::Fill` (`gpu_root_cbv`: 0 off default, 1 on).
static GPU_ROOT_CBV: AtomicBool = AtomicBool::new(false);
/// Task H: execute non-overlapping shadowed `CopyBufferRegion` on GPU instead of
/// CPU `Step::Copy` (`gpu_buf_copy`: 0 off default, 1 on).
static GPU_BUF_COPY: AtomicBool = AtomicBool::new(false);
/// Task H: throttle `evict_unused()` to every 16 frames while VRAM < 82% of budget
/// (`evict_throttle`: 0 off default, 1 on).
static EVICT_THROTTLE: AtomicBool = AtomicBool::new(false);
/// Task I: persistent 4-thread work-stealing pool for `sync_heaps` (`mirror_stale`)
/// instead of per-call OS thread spawn/join (`sync_pool`: 0 off default, 1 on).
static SYNC_POOL: AtomicBool = AtomicBool::new(false);
/// Task I: optional hard cap on merged `mesh_batch` size (`mesh_batch_cap`: 0 off default, 1..=512).
static MESH_BATCH_CAP: AtomicU32 = AtomicU32::new(0);
/// Task I addendum: keep `prep_buf_cache` across non-overlapping unmaterialized
/// `shadow::register`/`unregister` (`prep_generation()`) and use FIFO eviction
/// instead of clear-all (`prep_cache_keep`: 0 off default, 1 on).
static PREP_CACHE_KEEP: AtomicBool = AtomicBool::new(false);
/// Task I addendum 2: remove the `.take(64)` cap in `shadow::find` via an O(log N)
/// prefix-max-end block-skip span index and key `FIND_CACHE` on `prep_generation()`
/// (`find_fix`: 0 off default, 1 on).
static FIND_FIX: AtomicBool = AtomicBool::new(false);
/// Task J: persistent submit-thread worker pool (`work_pool`: 0 off default, 1 auto
/// `(cores-2).clamp(2,4)`, or `2..=5` explicit total threads) replacing single-threaded
/// `in_parallel` on 4-6 core CPUs across `Batch::flush`, `Shadow::update_free`,
/// texture detile, copy-back, and `make_read`.
static WORK_POOL: AtomicU32 = AtomicU32::new(0);
/// Task J: pre-refresh non-overlapping read-only buffers of the waiting piece during
/// `late_wait` GPU settles (`late_prewarm`: 0 off default, 1 on).
static LATE_PREWARM: AtomicBool = AtomicBool::new(false);
/// Task K: combined fast guards switch enabling zero-lock VP/save + 64-shard `GUARDS`
/// + merged/skipped `VirtualProtect` runs (`fast_guards`: 0 off default, 1 on).
static FAST_GUARDS: AtomicBool = AtomicBool::new(false);
/// Task L: combined fast copy switch enabling `copy_sub` + `copy_lazy` + `copy_budget`
/// (`copy_fast`: 0 off default, 1 on).
static COPY_FAST: AtomicBool = AtomicBool::new(false);
/// Task L part 1: dirty sub-ranges only + exact withheld retake + AVX2 `copy_diff` (`copy_sub`: 0 off default, 1 on).
static COPY_SUB: AtomicBool = AtomicBool::new(false);
/// Task L part 2: parallel batched `land_fast` + sub-page exact-diff copy-back + skip clean `taken` (`copy_lazy`: 0 off default, 1 on).
static COPY_LAZY: AtomicBool = AtomicBool::new(false);
/// Task L part 3: per-frame new-area upload budgets for cold `memory::prepare` + new heap textures (`copy_budget`: 0 off default, 1 on).
static COPY_BUDGET: AtomicBool = AtomicBool::new(false);
/// Task M: maximum texture dimension for BC-compressed streamed world textures
/// (`tex_cap`: `0` off default, or `256` | `512` | `1024`, or any POT `64..=4096`).
static TEX_CAP: AtomicU32 = AtomicU32::new(0);
/// Task M: optional tighter cap for BC4/BC5 auxiliary maps (`tex_cap_aux`: `0` = auto `tex_cap / 2`, or POT `64..=4096`).
static TEX_CAP_AUX: AtomicU32 = AtomicU32::new(0);
/// Task M: dynamically halve `tex_cap` / `tex_cap_aux` (floor 128) when VRAM >= 90% of budget (`tex_cap_pressure`: 0 off default, 1 on).
static TEX_CAP_PRESSURE: AtomicBool = AtomicBool::new(false);
/// Monotonically bumped whenever `tex_cap`, `tex_cap_aux`, or `tex_cap_pressure` changes live.
static TEX_CAP_GEN: AtomicU64 = AtomicU64::new(1);
/// Task N (PR #3615): promote hot `MEM_WRITE_WATCH` buffer pages to batched
/// `GetWriteWatch` polling instead of `PAGE_READONLY` guard faults (`write_watch`: 0 off default, 1 on).
static WRITE_WATCH: AtomicBool = AtomicBool::new(false);
/// Task K: 64-shard cache-aligned 2 MiB `GUARDS` + zero-lock-across-`VirtualProtect`/`save`
/// + lock-free `BUSY_RANGES` fast path (`guards_shard`: 0 off default, 1 on).
static GUARDS_SHARD: AtomicBool = AtomicBool::new(false);
/// Task K: frame-based hot-page rest keeping repeatedly written pages unprotected
/// for `N` whole frames (`hot_frames`: 0 off default, 1..=60).
static HOT_FRAMES: AtomicU64 = AtomicU64::new(0);
/// Run mesh-fallback Phase 1+2 compute passes on an async compute queue (`async_mesh`).
static ASYNC_MESH: AtomicBool = AtomicBool::new(false);
/// Draw eligible mesh programs directly as vertex shaders (`ms_vs`).
static MS_VS: AtomicBool = AtomicBool::new(false);
/// Test: every mesh fallback record runs one group (`mesh_g1`; breaks the picture).
static MESH_G1: AtomicBool = AtomicBool::new(false);
/// Enable per-call `mirror_diag` / `prepare_diag` QPC timers (default true; 0 cuts QPC overhead).
static DIAG_TIMERS: AtomicBool = AtomicBool::new(true);
static SHOT_PENDING: AtomicBool = AtomicBool::new(false);
static SHOT_SEQ: AtomicU32 = AtomicU32::new(0);

struct PollState {
    path: PathBuf,
    last_check: Option<Instant>,
    last_stamp: Option<(SystemTime, u64)>,
}

static POLL: OnceLock<Mutex<PollState>> = OnceLock::new();

fn default_path() -> PathBuf {
    if let Some(p) = std::env::var_os("VICTORY_LIVE_FILE")
        && !p.is_empty()
    {
        return PathBuf::from(p);
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        return PathBuf::from(local)
            .join("RpfViewer")
            .join("boot")
            .join("live.txt");
    }
    PathBuf::from("live.txt")
}

/// Ensures environment defaults are loaded into the live atomics.
pub(crate) fn init() {
    INIT.get_or_init(|| {
        if let Ok(raw) = std::env::var("VICTORY_GI_STANDIN")
            && let Some(rgba) = parse_gi_standin(&raw)
        {
            store_gi_standin(Some(rgba));
            tracing::info!(
                ?rgba,
                "VICTORY_GI_STANDIN active: final gather diffuse light outputs cleared to it"
            );
        }
        let skip = std::env::var("VICTORY_GI_STANDIN_SKIP")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        GI_SKIP.store(skip, Relaxed);
        let lenient = std::env::var("VICTORY_ROOT_VIEW_LENIENT")
            .is_ok_and(|v| v.trim() != "0" && !v.trim().eq_ignore_ascii_case("false") && !v.trim().eq_ignore_ascii_case("off"));
        ROOT_VIEW_LENIENT.store(lenient, Relaxed);
        let rest = u32::from(
            std::env::var("VICTORY_INDIRECT_REST")
                .map_or(true, |v| v.trim() != "0" && !v.trim().eq_ignore_ascii_case("false")),
        );
        INDIRECT_REST.store(rest, Relaxed);
        if let Ok(raw) = std::env::var("VICTORY_MESH_TEST")
            && let Some(mode) = parse_mesh_test(&raw)
        {
            MESH_TEST.store(mode, Relaxed);
        }
        let show_after = std::env::var("VICTORY_SHOW_AFTER")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        SHOW_AFTER.store(show_after, Relaxed);
        let guard_rest_us = std::env::var("VICTORY_GUARD_REST")
            .ok()
            .and_then(|v| parse_guard_rest_us(&v))
            .unwrap_or(3000);
        GUARD_REST_US.store(guard_rest_us, Relaxed);
        let open_one_view = std::env::var("VICTORY_OPEN_ONE_VIEW")
            .map_or(true, |v| parse_bool(&v).unwrap_or(true));
        OPEN_ONE_VIEW.store(open_one_view, Relaxed);
        let same_records = std::env::var("VICTORY_SAME_RECORDS")
            .map_or(true, |v| parse_bool(&v).unwrap_or(true));
        SAME_RECORDS.store(same_records, Relaxed);
        let declare_once = std::env::var("VICTORY_DECLARE_ONCE")
            .map_or(true, |v| parse_bool(&v).unwrap_or(true));
        DECLARE_ONCE.store(declare_once, Relaxed);
        let mesh_batch = std::env::var("VICTORY_MESH_BATCH")
            .ok()
            .and_then(|v| parse_mesh_batch(&v))
            .unwrap_or(0);
        MESH_BATCH.store(mesh_batch, Relaxed);
        let safe_copy = std::env::var("VICTORY_SAFE_COPY")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        SAFE_COPY.store(safe_copy, Relaxed);
        let sync_in_place = std::env::var("VICTORY_SYNC_IN_PLACE")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        SYNC_IN_PLACE.store(sync_in_place, Relaxed);
        let join_barriers = std::env::var("VICTORY_JOIN_BARRIERS")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        JOIN_BARRIERS.store(join_barriers, Relaxed);
        let async_submit = std::env::var("VICTORY_ASYNC_SUBMIT")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        ASYNC_SUBMIT.store(async_submit, Relaxed);
        let skip_draw_tables = std::env::var("VICTORY_SKIP_DRAW_TABLES")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        SKIP_DRAW_TABLES.store(skip_draw_tables, Relaxed);
        let one_flight = std::env::var("VICTORY_ONE_FLIGHT")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        ONE_FLIGHT.store(one_flight, Relaxed);
        let present_queue = std::env::var("VICTORY_PRESENT_QUEUE")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        PRESENT_QUEUE.store(present_queue, Relaxed);
        let fast_record = std::env::var("VICTORY_FAST_RECORD")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        FAST_RECORD.store(fast_record, Relaxed);
        let indirect_clamp = crate::indirect::parse_clamp_enabled(
            std::env::var_os("VICTORY_INDIRECT_CLAMP").as_deref(),
        );
        INDIRECT_CLAMP.store(indirect_clamp, Relaxed);
        let indirect_window = std::env::var("VICTORY_INDIRECT_WINDOW")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        INDIRECT_WINDOW.store(indirect_window, Relaxed);
        let thin = std::env::var("VICTORY_THIN")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        THIN.store(thin, Relaxed);
        let audio = std::env::var("VICTORY_AUDIO")
            .map_or(true, |v| parse_bool(&v).unwrap_or(true));
        AUDIO.store(audio, Relaxed);
        let exact_parent_pages = std::env::var("VICTORY_EXACT_PARENT_PAGES")
            .map_or(true, |v| parse_bool(&v).unwrap_or(true));
        EXACT_PARENT_PAGES.store(exact_parent_pages, Relaxed);
        let cache_loose = std::env::var("VICTORY_CACHE_LOOSE")
            .map_or(true, |v| parse_bool(&v).unwrap_or(true));
        CACHE_LOOSE.store(cache_loose, Relaxed);
        let port_guard = std::env::var("VICTORY_PORT_GUARD")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        PORT_GUARD.store(port_guard, Relaxed);
        let watch_intervals = std::env::var("VICTORY_WATCH_INTERVALS")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        WATCH_INTERVALS.store(watch_intervals, Relaxed);
        let parallel_flush = std::env::var("VICTORY_PARALLEL_FLUSH")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        PARALLEL_FLUSH.store(parallel_flush, Relaxed);
        let port_journal = std::env::var("VICTORY_PORT_JOURNAL")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        PORT_JOURNAL.store(port_journal, Relaxed);
        let mirror_fast = std::env::var("VICTORY_MIRROR_FAST")
            .ok()
            .and_then(|v| parse_mirror_fast(&v))
            .unwrap_or(0);
        MIRROR_FAST.store(mirror_fast, Relaxed);
        let indirect_keep_readable = std::env::var("VICTORY_INDIRECT_KEEP_READABLE")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        INDIRECT_KEEP_READABLE.store(indirect_keep_readable, Relaxed);
        let vram_shadow_mb = std::env::var("VICTORY_VRAM_SHADOW_MB")
            .ok()
            .and_then(|v| parse_mb_switch(&v, 512))
            .unwrap_or(0);
        VRAM_SHADOW_MB.store(vram_shadow_mb, Relaxed);
        let pool_reclaim = std::env::var("VICTORY_POOL_RECLAIM")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        POOL_RECLAIM.store(pool_reclaim, Relaxed);
        let vram_gate_mb = std::env::var("VICTORY_VRAM_GATE")
            .ok()
            .and_then(|v| parse_mb_switch(&v, 1024))
            .unwrap_or(0);
        VRAM_GATE_MB.store(vram_gate_mb, Relaxed);
        let skip_draw_viewed = std::env::var("VICTORY_SKIP_DRAW_VIEWED")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        SKIP_DRAW_VIEWED.store(skip_draw_viewed, Relaxed);
        PREWARM_HEAPS.store(
            std::env::var("VICTORY_PREWARM_HEAPS").is_ok_and(|v| parse_bool(&v).unwrap_or(false)),
            Relaxed,
        );
        let diag_timers = std::env::var("VICTORY_DIAG_TIMERS")
            .map_or(true, |v| parse_bool(&v).unwrap_or(true));
        DIAG_TIMERS.store(diag_timers, Relaxed);
        let ei_merge = std::env::var("VICTORY_EI_MERGE")
            .ok()
            .and_then(|v| parse_ei_merge(&v))
            .unwrap_or(0);
        EI_MERGE.store(ei_merge, Relaxed);
        let ei_flat = std::env::var("VICTORY_EI_FLAT")
            .ok()
            .and_then(|v| parse_ei_flat(&v))
            .unwrap_or(0);
        EI_FLAT.store(ei_flat, Relaxed);
        let ei_flat_sort = std::env::var("VICTORY_EI_FLAT_SORT")
            .ok()
            .and_then(|v| parse_ei_flat_sort(&v))
            .unwrap_or(0);
        EI_FLAT_SORT.store(ei_flat_sort, Relaxed);
        let evict_floor = std::env::var("VICTORY_EVICT_FLOOR")
            .ok()
            .and_then(|v| parse_evict_floor(&v))
            .unwrap_or(DEFAULT_EVICT_FLOOR);
        EVICT_FLOOR.store(evict_floor, Relaxed);
        let stamp_rebound = std::env::var("VICTORY_STAMP_REBOUND")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        STAMP_REBOUND.store(stamp_rebound, Relaxed);
        let stamp_new_tex = std::env::var("VICTORY_STAMP_NEW_TEX")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        STAMP_NEW_TEX.store(stamp_new_tex, Relaxed);
        let watch_fast = std::env::var("VICTORY_WATCH_FAST")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        WATCH_FAST.store(watch_fast, Relaxed);
        let hot_rest_ms = std::env::var("VICTORY_HOT_REST_MS")
            .ok()
            .and_then(|v| parse_hot_rest_ms(&v))
            .unwrap_or(0);
        HOT_REST_MS.store(hot_rest_ms, Relaxed);
        let copy_diff = std::env::var("VICTORY_COPY_DIFF")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        COPY_DIFF.store(copy_diff, Relaxed);
        let land_fast = std::env::var("VICTORY_LAND_FAST")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        LAND_FAST.store(land_fast, Relaxed);
        let late_wait = std::env::var("VICTORY_LATE_WAIT")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        LATE_WAIT.store(late_wait, Relaxed);
        let table_ring = std::env::var("VICTORY_TABLE_RING")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        TABLE_RING.store(table_ring, Relaxed);
        let late_fast = std::env::var("VICTORY_LATE_FAST")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        LATE_FAST.store(late_fast, Relaxed);
        let list_views = std::env::var("VICTORY_LIST_VIEWS")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        LIST_VIEWS.store(list_views, Relaxed);
        let sync_needed = std::env::var("VICTORY_SYNC_NEEDED")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        SYNC_NEEDED.store(sync_needed, Relaxed);
        let gpu_root_cbv = std::env::var("VICTORY_GPU_ROOT_CBV")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        GPU_ROOT_CBV.store(gpu_root_cbv, Relaxed);
        let gpu_buf_copy = std::env::var("VICTORY_GPU_BUF_COPY")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        GPU_BUF_COPY.store(gpu_buf_copy, Relaxed);
        let evict_throttle = std::env::var("VICTORY_EVICT_THROTTLE")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        EVICT_THROTTLE.store(evict_throttle, Relaxed);
        let sync_pool = std::env::var("VICTORY_SYNC_POOL")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        SYNC_POOL.store(sync_pool, Relaxed);
        let mesh_batch_cap = std::env::var("VICTORY_MESH_BATCH_CAP")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok().filter(|&n| n <= 512))
            .unwrap_or(0);
        MESH_BATCH_CAP.store(mesh_batch_cap, Relaxed);
        let prep_cache_keep = std::env::var("VICTORY_PREP_CACHE_KEEP")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        PREP_CACHE_KEEP.store(prep_cache_keep, Relaxed);
        let find_fix = std::env::var("VICTORY_FIND_FIX")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        FIND_FIX.store(find_fix, Relaxed);
        let work_pool = std::env::var("VICTORY_WORK_POOL")
            .ok()
            .and_then(|v| parse_work_pool(&v))
            .unwrap_or(0);
        WORK_POOL.store(work_pool, Relaxed);
        let late_prewarm = std::env::var("VICTORY_LATE_PREWARM")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        LATE_PREWARM.store(late_prewarm, Relaxed);
        let fast_guards = std::env::var("VICTORY_FAST_GUARDS")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        FAST_GUARDS.store(fast_guards, Relaxed);
        let copy_fast = std::env::var("VICTORY_COPY_FAST")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        COPY_FAST.store(copy_fast, Relaxed);
        let copy_sub = std::env::var("VICTORY_COPY_SUB")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        COPY_SUB.store(copy_sub, Relaxed);
        let copy_lazy = std::env::var("VICTORY_COPY_LAZY")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        COPY_LAZY.store(copy_lazy, Relaxed);
        let copy_budget = std::env::var("VICTORY_COPY_BUDGET")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        COPY_BUDGET.store(copy_budget, Relaxed);
        let tex_cap = std::env::var("VICTORY_TEX_CAP")
            .or_else(|_| std::env::var("VICTORY_TEXTURE_MAX_DIM"))
            .ok()
            .and_then(|v| parse_tex_cap(&v))
            .unwrap_or(0);
        TEX_CAP.store(tex_cap, Relaxed);
        let tex_cap_aux = std::env::var("VICTORY_TEX_CAP_AUX")
            .or_else(|_| std::env::var("VICTORY_TEXTURE_MAX_DIM_AUX"))
            .ok()
            .and_then(|v| parse_tex_cap_aux(&v))
            .unwrap_or(0);
        TEX_CAP_AUX.store(tex_cap_aux, Relaxed);
        let tex_cap_pressure = std::env::var("VICTORY_TEX_CAP_PRESSURE")
            .or_else(|_| std::env::var("VICTORY_TEXTURE_PRESSURE_CAP"))
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        TEX_CAP_PRESSURE.store(tex_cap_pressure, Relaxed);
        let write_watch = std::env::var("VICTORY_WRITE_WATCH")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        WRITE_WATCH.store(write_watch, Relaxed);
        let guards_shard = std::env::var("VICTORY_GUARDS_SHARD")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        GUARDS_SHARD.store(guards_shard, Relaxed);
        let hot_frames = std::env::var("VICTORY_HOT_FRAMES")
            .ok()
            .and_then(|v| parse_hot_frames(&v))
            .unwrap_or(0);
        HOT_FRAMES.store(hot_frames, Relaxed);
        let async_mesh = std::env::var("VICTORY_ASYNC_MESH")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        ASYNC_MESH.store(async_mesh, Relaxed);
        let ms_vs = std::env::var("VICTORY_MS_VS")
            .is_ok_and(|v| parse_bool(&v).unwrap_or(false));
        MS_VS.store(ms_vs, Relaxed);
        let path = default_path();
        tracing::info!(path = %path.display(), "live tuning file watching");
        let _ = POLL.set(Mutex::new(PollState {
            path,
            last_check: None,
            last_stamp: None,
        }));
    });
}

fn store_gi_standin(v: Option<[f32; 4]>) {
    match v {
        Some(rgba) => {
            for (slot, c) in GI_RGBA.iter().zip(rgba) {
                slot.store(c.to_bits(), Relaxed);
            }
            GI_ON.store(true, Relaxed);
        }
        None => {
            GI_ON.store(false, Relaxed);
        }
    }
}

pub(crate) fn gi_standin() -> Option<[f32; 4]> {
    init();
    if !GI_ON.load(Relaxed) {
        return None;
    }
    Some(std::array::from_fn(|i| f32::from_bits(GI_RGBA[i].load(Relaxed))))
}

pub(crate) fn gi_standin_skip() -> bool {
    init();
    GI_SKIP.load(Relaxed)
}

pub(crate) fn root_view_lenient() -> bool {
    init();
    ROOT_VIEW_LENIENT.load(Relaxed)
}

pub(crate) fn indirect_rest() -> u32 {
    init();
    INDIRECT_REST.load(Relaxed)
}

/// Raw `mesh_test` encoding: `0` all, `0x1_0000` skip all, `0x2_0000 | mask` keep nibbles.
pub(crate) fn mesh_test_mode() -> u32 {
    init();
    MESH_TEST.load(Relaxed)
}

pub(crate) fn mesh_hash_allowed(hash: &str) -> bool {
    let mode = mesh_test_mode();
    if mode == 0 {
        return true;
    }
    if mode == 0x1_0000 {
        return false;
    }
    let mask = mode & 0xFFFF;
    let Some(last) = hash.as_bytes().last().copied() else {
        return true;
    };
    let nibble = match last {
        b'0'..=b'9' => last - b'0',
        b'a'..=b'f' => 10 + (last - b'a'),
        b'A'..=b'F' => 10 + (last - b'A'),
        _ => return true,
    };
    (mask >> nibble) & 1 != 0
}

pub(crate) fn show_after() -> bool {
    init();
    SHOW_AFTER.load(Relaxed)
}

pub(crate) fn skip_shaders_active() -> bool {
    SKIP_SHADERS_ACTIVE.load(Relaxed)
}

/// Monotonically increasing generation bumped whenever live `skip_shaders`
/// changes, so `Pipeline` can cache its match status with lock-free atomics.
pub(crate) fn skip_shaders_gen() -> u64 {
    SKIP_SHADERS_GEN.load(std::sync::atomic::Ordering::Acquire)
}

/// First shader hash matching the live `skip_shaders` list (8..=16 hex prefix or full hash).
pub(crate) fn skip_shader_hit<'a>(hashes: impl IntoIterator<Item = &'a str>) -> Option<&'a str> {
    if !SKIP_SHADERS_ACTIVE.load(Relaxed) {
        return None;
    }
    let pats = SKIP_SHADERS.read().unwrap_or_else(|e| e.into_inner());
    if pats.is_empty() {
        return None;
    }
    for hash in hashes {
        if pats.iter().any(|p| hash.starts_with(p.as_str())) {
            return Some(hash);
        }
    }
    None
}

pub(crate) fn note_skipped_command() {
    SKIP_SHADERS_COUNT.fetch_add(1, Relaxed);
}

pub(crate) fn take_skipped_commands() -> u64 {
    SKIP_SHADERS_COUNT.swap(0, Relaxed)
}

pub(crate) fn skip_shaders_summary() -> String {
    let pats = SKIP_SHADERS.read().unwrap_or_else(|e| e.into_inner());
    if pats.is_empty() {
        "off".into()
    } else {
        pats.join(",")
    }
}

pub(crate) fn guard_rest_us() -> u64 {
    init();
    GUARD_REST_US.load(Relaxed)
}

pub(crate) fn open_one_view() -> bool {
    init();
    OPEN_ONE_VIEW.load(Relaxed)
}

pub(crate) fn same_records() -> bool {
    init();
    SAME_RECORDS.load(Relaxed)
}

pub(crate) fn declare_once() -> bool {
    init();
    DECLARE_ONCE.load(Relaxed)
}

/// Max indirect mesh fallback calls batched together (`0` = disabled, default `0`).
pub(crate) fn mesh_batch() -> u32 {
    init();
    MESH_BATCH.load(Relaxed)
}

pub(crate) fn safe_copy() -> bool {
    init();
    SAFE_COPY.load(Relaxed)
}

pub(crate) fn sync_in_place() -> bool {
    init();
    SYNC_IN_PLACE.load(Relaxed)
}

pub(crate) fn join_barriers() -> bool {
    init();
    JOIN_BARRIERS.load(Relaxed)
}

pub(crate) fn async_submit() -> bool {
    init();
    ASYNC_SUBMIT.load(Relaxed)
}

pub(crate) fn skip_draw_tables() -> bool {
    init();
    SKIP_DRAW_TABLES.load(Relaxed)
}

pub(crate) fn one_flight() -> bool {
    init();
    ONE_FLIGHT.load(Relaxed)
}

pub(crate) fn present_queue() -> bool {
    init();
    PRESENT_QUEUE.load(Relaxed)
}

pub(crate) fn fast_record() -> bool {
    init();
    FAST_RECORD.load(Relaxed)
}

pub(crate) fn indirect_clamp() -> bool {
    init();
    INDIRECT_CLAMP.load(Relaxed)
}

pub(crate) fn indirect_window() -> bool {
    init();
    INDIRECT_WINDOW.load(Relaxed)
}

pub(crate) fn thin() -> bool {
    init();
    THIN.load(Relaxed)
}

pub(crate) fn audio_enabled() -> bool {
    init();
    AUDIO.load(Relaxed)
}

pub(crate) fn exact_parent_pages() -> bool {
    init();
    EXACT_PARENT_PAGES.load(Relaxed)
}

pub(crate) fn cache_loose() -> bool {
    init();
    CACHE_LOOSE.load(Relaxed)
}

pub(crate) fn port_guard() -> bool {
    init();
    PORT_GUARD.load(Relaxed)
}

pub(crate) fn watch_intervals() -> bool {
    init();
    WATCH_INTERVALS.load(Relaxed)
}

pub(crate) fn parallel_flush() -> bool {
    init();
    PARALLEL_FLUSH.load(Relaxed)
}

pub(crate) fn port_journal() -> bool {
    init();
    PORT_JOURNAL.load(Relaxed)
}

/// Bit 0 = parallel heaps, bit 1 = short batch dedup.
pub(crate) fn mirror_fast() -> u32 {
    init();
    MIRROR_FAST.load(Relaxed)
}

pub(crate) fn indirect_keep_readable() -> bool {
    init();
    INDIRECT_KEEP_READABLE.load(Relaxed)
}

/// Startup-only VRAM shadow budget in MiB (`0` = disabled).
pub(crate) fn vram_shadow_mb() -> u64 {
    init();
    VRAM_SHADOW_MB.load(Relaxed)
}

pub(crate) fn pool_reclaim() -> bool {
    init();
    POOL_RECLAIM.load(Relaxed)
}

/// Reserve MiB kept below local VRAM budget (`0` = disabled).
pub(crate) fn vram_gate_mb() -> u64 {
    init();
    VRAM_GATE_MB.load(Relaxed)
}

pub(crate) fn mesh_pool_mb() -> Option<u64> {
    init();
    Some(MESH_POOL_MB.load(Relaxed)).filter(|&mb| mb > 0)
}

pub(crate) fn batch_state() -> bool {
    init();
    BATCH_STATE.load(Relaxed)
}

pub(crate) fn ei_merge() -> u32 {
    init();
    EI_MERGE.load(Relaxed)
}

pub(crate) fn ei_flat() -> u32 {
    init();
    EI_FLAT.load(Relaxed)
}

pub(crate) fn ei_flat_sort() -> u32 {
    init();
    EI_FLAT_SORT.load(Relaxed)
}

pub(crate) fn evict_floor() -> u64 {
    init();
    EVICT_FLOOR.load(Relaxed)
}

pub(crate) fn stamp_rebound() -> bool {
    init();
    STAMP_REBOUND.load(Relaxed)
}

pub(crate) fn stamp_new_tex() -> bool {
    init();
    STAMP_NEW_TEX.load(Relaxed)
}

pub(crate) fn watch_fast() -> bool {
    init();
    WATCH_FAST.load(Relaxed)
}

pub(crate) fn hot_rest_ms() -> u64 {
    init();
    HOT_REST_MS.load(Relaxed)
}

pub(crate) fn copy_diff() -> bool {
    init();
    COPY_DIFF.load(Relaxed)
}

pub(crate) fn land_fast() -> bool {
    init();
    LAND_FAST.load(Relaxed)
}

pub(crate) fn late_wait() -> bool {
    init();
    LATE_WAIT.load(Relaxed)
}

pub(crate) fn table_ring() -> bool {
    init();
    TABLE_RING.load(Relaxed)
}

pub(crate) fn late_fast() -> bool {
    init();
    LATE_FAST.load(Relaxed)
}

pub(crate) fn list_views() -> bool {
    init();
    LIST_VIEWS.load(Relaxed)
}

pub(crate) fn sync_needed() -> bool {
    init();
    SYNC_NEEDED.load(Relaxed)
}

pub(crate) fn gpu_root_cbv() -> bool {
    init();
    GPU_ROOT_CBV.load(Relaxed)
}

pub(crate) fn gpu_buf_copy() -> bool {
    init();
    GPU_BUF_COPY.load(Relaxed)
}

pub(crate) fn evict_throttle() -> bool {
    init();
    EVICT_THROTTLE.load(Relaxed)
}

pub(crate) fn sync_pool() -> bool {
    init();
    SYNC_POOL.load(Relaxed)
}

pub(crate) fn mesh_batch_cap() -> u32 {
    init();
    MESH_BATCH_CAP.load(Relaxed)
}

#[inline]
pub(crate) fn prep_cache_keep() -> bool {
    init();
    PREP_CACHE_KEEP.load(Relaxed)
}

#[inline]
pub(crate) fn find_fix() -> bool {
    init();
    FIND_FIX.load(Relaxed)
}

#[inline]
pub(crate) fn work_pool() -> u32 {
    init();
    WORK_POOL.load(Relaxed)
}

#[inline]
pub(crate) fn late_prewarm() -> bool {
    init();
    LATE_PREWARM.load(Relaxed)
}

#[inline]
pub(crate) fn fast_guards() -> bool {
    init();
    FAST_GUARDS.load(Relaxed)
}

#[inline]
pub(crate) fn copy_fast() -> bool {
    init();
    COPY_FAST.load(Relaxed)
}

#[inline]
pub(crate) fn copy_sub() -> bool {
    init();
    COPY_SUB.load(Relaxed) || COPY_FAST.load(Relaxed)
}

#[inline]
pub(crate) fn copy_lazy() -> bool {
    init();
    COPY_LAZY.load(Relaxed) || COPY_FAST.load(Relaxed)
}

#[inline]
pub(crate) fn copy_budget() -> bool {
    init();
    COPY_BUDGET.load(Relaxed) || COPY_FAST.load(Relaxed)
}

/// Task M: primary BC texture dimension cap (`0` = off; e.g. `256`, `512`, `1024`).
#[inline]
pub(crate) fn tex_cap() -> u32 {
    init();
    TEX_CAP.load(Relaxed)
}

/// Task M: raw BC4/BC5 auxiliary texture cap (`0` = auto `tex_cap / 2`).
#[inline]
pub(crate) fn tex_cap_aux() -> u32 {
    init();
    TEX_CAP_AUX.load(Relaxed)
}

/// Task M: effective BC4/BC5 auxiliary cap (`tex_cap_aux` if explicitly set, else
/// `(tex_cap / 2).max(64)` when `tex_cap > 0`, else `0`).
#[inline]
pub(crate) fn effective_tex_cap_aux() -> u32 {
    init();
    let aux = TEX_CAP_AUX.load(Relaxed);
    if aux > 0 {
        aux
    } else {
        let cap = TEX_CAP.load(Relaxed);
        if cap > 0 { (cap / 2).max(64) } else { 0 }
    }
}

/// Task M: step down `tex_cap` / `tex_cap_aux` further when VRAM >= 90% of budget.
#[inline]
pub(crate) fn tex_cap_pressure() -> bool {
    init();
    TEX_CAP_PRESSURE.load(Relaxed)
}

/// Monotonic generation bumped whenever any `tex_cap*` switch changes live.
#[inline]
pub(crate) fn tex_cap_gen() -> u64 {
    init();
    TEX_CAP_GEN.load(std::sync::atomic::Ordering::Acquire)
}

/// Task N (PR #3615): hot `MEM_WRITE_WATCH` buffer page promotion (`0` off default, `1` on).
#[inline]
pub(crate) fn write_watch() -> bool {
    init();
    WRITE_WATCH.load(Relaxed)
}

fn parse_tex_cap(val: &str) -> Option<u32> {
    let t = val.trim().to_ascii_lowercase();
    match t.as_str() {
        "0" | "off" | "false" | "no" | "none" => Some(0),
        _ => t
            .parse::<u32>()
            .ok()
            .filter(|&n| (64..=4096).contains(&n) && n.is_power_of_two()),
    }
}

fn parse_tex_cap_aux(val: &str) -> Option<u32> {
    let t = val.trim().to_ascii_lowercase();
    match t.as_str() {
        "0" | "off" | "false" | "no" | "auto" => Some(0),
        _ => t
            .parse::<u32>()
            .ok()
            .filter(|&n| (64..=4096).contains(&n) && n.is_power_of_two()),
    }
}

#[inline]
pub(crate) fn guards_shard() -> bool {
    init();
    GUARDS_SHARD.load(Relaxed)
}

#[inline]
pub(crate) fn hot_frames() -> u64 {
    init();
    HOT_FRAMES.load(Relaxed)
}

fn parse_hot_frames(val: &str) -> Option<u64> {
    match val.trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => Some(0),
        "on" | "true" | "yes" => Some(4),
        s => s.parse::<u64>().ok().filter(|&n| n <= 60),
    }
}

fn parse_work_pool(val: &str) -> Option<u32> {
    match val.trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => Some(0),
        "1" | "on" | "true" | "yes" | "auto" => Some(1),
        s => s.parse::<u32>().ok().filter(|&n| (2..=5).contains(&n)),
    }
}

pub(crate) fn async_mesh() -> bool {
    init();
    ASYNC_MESH.load(Relaxed)
}

pub(crate) fn ms_vs() -> bool {
    init();
    MS_VS.load(Relaxed)
}

pub(crate) fn mesh_g1() -> bool {
    init();
    MESH_G1.load(Relaxed)
}

pub(crate) fn gpu_timing() -> bool {
    init();
    GPU_TIMING.load(Relaxed)
}

pub(crate) fn query_zero() -> bool {
    init();
    QUERY_ZERO.load(Relaxed)
}

pub(crate) fn prewarm_heaps() -> bool {
    init();
    PREWARM_HEAPS.load(Relaxed)
}

pub(crate) fn skip_draw_viewed() -> bool {
    init();
    SKIP_DRAW_VIEWED.load(Relaxed)
}

#[inline]
pub(crate) fn diag_timers() -> bool {
    init();
    DIAG_TIMERS.load(Relaxed)
}

/// Consumes a pending live screenshot request and returns `(name, fallback_dir)`.
pub(crate) fn take_shot_name() -> Option<(String, PathBuf)> {
    if !SHOT_PENDING.swap(false, Relaxed) {
        return None;
    }
    let n = SHOT_SEQ.fetch_add(1, Relaxed) + 1;
    let name = format!("live_{n:03}_{}", settings_slug());
    let fallback_dir = POLL
        .get()
        .and_then(|m| m.lock().ok().map(|s| s.path.clone()))
        .unwrap_or_else(default_path)
        .parent()
        .map(|p| p.join("live_shots"))
        .unwrap_or_else(|| PathBuf::from("live_shots"));
    Some((name, fallback_dir))
}

/// Compact filename-safe summary of current live settings.
pub(crate) fn settings_slug() -> String {
    let gi = match gi_standin() {
        None => "gi-off".to_string(),
        Some(c) if (c[0] - c[1]).abs() < 1e-4 && (c[1] - c[2]).abs() < 1e-4 => {
            format!("gi-{:.2}", c[0])
        }
        Some(c) => format!("gi-{:.2}_{:.2}_{:.2}", c[0], c[1], c[2]),
    };
    let skip = u8::from(gi_standin_skip());
    let len = u8::from(root_view_lenient());
    let rest = indirect_rest();
    let show = u8::from(show_after());
    let mesh = format_mesh_test(mesh_test_mode());
    let mut slug = if mesh == "all" {
        format!("{gi}_skip{skip}_len{len}_rest{rest}_sa{show}")
    } else {
        format!("{gi}_skip{skip}_len{len}_rest{rest}_sa{show}_mesh-{mesh}")
    };
    if skip_shaders_active() {
        let pats = SKIP_SHADERS.read().unwrap_or_else(|e| e.into_inner());
        if !pats.is_empty() {
            let short: Vec<&str> = pats
                .iter()
                .take(3)
                .map(|s| &s[..s.len().min(8)])
                .collect();
            slug.push_str("_sksh-");
            slug.push_str(&short.join("-"));
            if pats.len() > 3 {
                slug.push_str(&format!("+{}", pats.len() - 3));
            }
        }
    }
    slug
}

/// Polls `VICTORY_LIVE_FILE` at most once per second; reloads if mtime or size changed.
pub(crate) fn poll() {
    init();
    let Some(lock) = POLL.get() else { return };
    let Ok(mut state) = lock.try_lock() else { return };
    let now = Instant::now();
    if state
        .last_check
        .is_some_and(|t| now.duration_since(t) < Duration::from_secs(1))
    {
        return;
    }
    state.last_check = Some(now);
    let Ok(meta) = std::fs::metadata(&state.path) else {
        return;
    };
    let Ok(mtime) = meta.modified() else {
        return;
    };
    let stamp = (mtime, meta.len());
    if state.last_stamp == Some(stamp) {
        return;
    }
    let Ok(text) = std::fs::read_to_string(&state.path) else {
        return;
    };
    state.last_stamp = Some(stamp);
    let reset_shot = apply_text(&text);
    if reset_shot {
        // Rewrite `shot=...` back to `shot=0` and update cached stamp so our own
        // rewrite does not trigger a redundant re-parse.
        let updated = clear_shot_line(&text);
        if std::fs::write(&state.path, updated).is_ok()
            && let Ok(m2) = std::fs::metadata(&state.path)
            && let Ok(t2) = m2.modified()
        {
            state.last_stamp = Some((t2, m2.len()));
        }
    }
}

/// Applies `key=value` lines; returns true if `shot=1` was seen and should be reset.
fn apply_text(text: &str) -> bool {
    init();
    let mut saw_shot = false;
    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim().to_ascii_lowercase();
        let val = v.trim();
        match key.as_str() {
            "gi_standin" => {
                let parsed = parse_gi_standin_opt(val);
                if let Some(next) = parsed {
                    let prev = gi_standin();
                    if prev != next {
                        store_gi_standin(next);
                        tracing::info!(
                            "live: gi_standin={} applied",
                            format_gi_standin(next)
                        );
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid gi_standin ignored");
                }
            }
            "gi_standin_skip" => {
                if let Some(next) = parse_bool(val) {
                    let prev = GI_SKIP.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: gi_standin_skip={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid gi_standin_skip ignored");
                }
            }
            "root_view_lenient" => {
                if let Some(next) = parse_bool(val) {
                    let prev = ROOT_VIEW_LENIENT.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: root_view_lenient={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid root_view_lenient ignored");
                }
            }
            "indirect_rest" => {
                if let Some(next) = parse_bool(val) {
                    let next_u = u32::from(next);
                    let prev = INDIRECT_REST.swap(next_u, Relaxed);
                    if prev != next_u {
                        tracing::info!("live: indirect_rest={next_u} applied");
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid indirect_rest ignored");
                }
            }
            "mesh_test" => {
                if let Some(next) = parse_mesh_test(val) {
                    let prev = MESH_TEST.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!(
                            "live: mesh_test={} applied",
                            format_mesh_test(next)
                        );
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid mesh_test ignored");
                }
            }
            "show_after" => {
                if let Some(next) = parse_bool(val) {
                    let prev = SHOW_AFTER.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: show_after={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid show_after ignored");
                }
            }
            "skip_shaders" => {
                if let Some(next) = parse_skip_shaders(val) {
                    let mut cur = SKIP_SHADERS.write().unwrap_or_else(|e| e.into_inner());
                    if *cur != next {
                        let summary = if next.is_empty() {
                            "off".to_string()
                        } else {
                            next.join(",")
                        };
                        SKIP_SHADERS_ACTIVE.store(!next.is_empty(), Relaxed);
                        *cur = next;
                        drop(cur);
                        SKIP_SHADERS_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
                        tracing::info!("live: skip_shaders={summary} applied");
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid skip_shaders ignored (expect 8..=16 hex hashes)");
                }
            }
            "guard_rest" => {
                if let Some(next) = parse_guard_rest_us(val) {
                    let prev = GUARD_REST_US.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: guard_rest={next}us applied");
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid guard_rest ignored");
                }
            }
            "open_one_view" => {
                if let Some(next) = parse_bool(val) {
                    let prev = OPEN_ONE_VIEW.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: open_one_view={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid open_one_view ignored");
                }
            }
            "same_records" => {
                if let Some(next) = parse_bool(val) {
                    let prev = SAME_RECORDS.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: same_records={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid same_records ignored");
                }
            }
            "declare_once" => {
                if let Some(next) = parse_bool(val) {
                    let prev = DECLARE_ONCE.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: declare_once={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid declare_once ignored");
                }
            }
            "mesh_batch" => {
                if let Some(next) = parse_mesh_batch(val) {
                    let prev = MESH_BATCH.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: mesh_batch={next} applied");
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid mesh_batch ignored (0 | 1 | 2..=32)");
                }
            }
            "safe_copy" => {
                if let Some(next) = parse_bool(val) {
                    let prev = SAFE_COPY.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: safe_copy={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid safe_copy ignored");
                }
            }
            "sync_in_place" => {
                if let Some(next) = parse_bool(val) {
                    let prev = SYNC_IN_PLACE.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: sync_in_place={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid sync_in_place ignored");
                }
            }
            "join_barriers" => {
                if let Some(next) = parse_bool(val) {
                    let prev = JOIN_BARRIERS.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: join_barriers={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid join_barriers ignored");
                }
            }
            "async_submit" => {
                if let Some(next) = parse_bool(val) {
                    let prev = ASYNC_SUBMIT.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: async_submit={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid async_submit ignored");
                }
            }
            "skip_draw_tables" => {
                if let Some(next) = parse_bool(val) {
                    let prev = SKIP_DRAW_TABLES.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: skip_draw_tables={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid skip_draw_tables ignored");
                }
            }
            "one_flight" => {
                if let Some(next) = parse_bool(val) {
                    let prev = ONE_FLIGHT.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: one_flight={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid one_flight ignored");
                }
            }
            "present_queue" => {
                if let Some(next) = parse_bool(val) {
                    let prev = PRESENT_QUEUE.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: present_queue={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid present_queue ignored");
                }
            }
            "fast_record" => {
                if let Some(next) = parse_bool(val) {
                    let prev = FAST_RECORD.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: fast_record={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid fast_record ignored");
                }
            }
            "indirect_clamp" => {
                if let Some(next) = parse_bool(val) {
                    let prev = INDIRECT_CLAMP.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: indirect_clamp={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid indirect_clamp ignored");
                }
            }
            "indirect_window" => {
                if let Some(next) = parse_bool(val) {
                    let prev = INDIRECT_WINDOW.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: indirect_window={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid indirect_window ignored");
                }
            }
            "thin" => {
                if let Some(next) = parse_bool(val) {
                    if next != THIN.load(Relaxed) {
                        tracing::warn!(
                            requested = u8::from(next),
                            active = u8::from(THIN.load(Relaxed)),
                            "live: thin is startup-only (set VICTORY_THIN=1 before launch); ignoring live toggle"
                        );
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid thin ignored");
                }
            }
            "audio" => {
                if let Some(next) = parse_bool(val) {
                    let prev = AUDIO.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: audio={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid audio ignored");
                }
            }
            "exact_parent_pages" => {
                if let Some(next) = parse_bool(val) {
                    let prev = EXACT_PARENT_PAGES.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: exact_parent_pages={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid exact_parent_pages ignored");
                }
            }
            "cache_loose" => {
                if let Some(next) = parse_bool(val) {
                    let prev = CACHE_LOOSE.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: cache_loose={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid cache_loose ignored");
                }
            }
            "port_guard" => {
                if let Some(next) = parse_bool(val) {
                    let prev = PORT_GUARD.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: port_guard={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid port_guard ignored");
                }
            }
            "watch_intervals" => {
                if let Some(next) = parse_bool(val) {
                    let prev = WATCH_INTERVALS.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: watch_intervals={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid watch_intervals ignored");
                }
            }
            "parallel_flush" => {
                if let Some(next) = parse_bool(val) {
                    let prev = PARALLEL_FLUSH.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: parallel_flush={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid parallel_flush ignored");
                }
            }
            "port_journal" => {
                if let Some(next) = parse_bool(val) {
                    let prev = PORT_JOURNAL.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: port_journal={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid port_journal ignored");
                }
            }
            "mirror_fast" => {
                if let Some(next) = parse_mirror_fast(val) {
                    let prev = MIRROR_FAST.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: mirror_fast={} applied", format_mirror_fast(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid mirror_fast ignored (0|heaps|short|all)");
                }
            }
            "indirect_keep_readable" => {
                if let Some(next) = parse_bool(val) {
                    let prev = INDIRECT_KEEP_READABLE.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: indirect_keep_readable={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid indirect_keep_readable ignored");
                }
            }
            "vram_shadow_mb" => {
                if let Some(next) = parse_mb_switch(val, 512) {
                    if next != VRAM_SHADOW_MB.load(Relaxed) {
                        tracing::warn!(
                            requested = next,
                            active = VRAM_SHADOW_MB.load(Relaxed),
                            "live: vram_shadow_mb is startup-only (set VICTORY_VRAM_SHADOW_MB before launch); ignoring live toggle"
                        );
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid vram_shadow_mb ignored");
                }
            }
            "pool_reclaim" => {
                if let Some(next) = parse_bool(val) {
                    let prev = POOL_RECLAIM.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: pool_reclaim={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid pool_reclaim ignored");
                }
            }
            "vram_gate" => {
                if let Some(next) = parse_mb_switch(val, 1024) {
                    let prev = VRAM_GATE_MB.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: vram_gate={next}MB applied");
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid vram_gate ignored (0|1|<MB>)");
                }
            }
            "mesh_pool_mb" => {
                if let Ok(next) = val.trim().parse::<u64>()
                    && next <= 256
                {
                    let prev = MESH_POOL_MB.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: mesh_pool_mb={next} applied");
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid mesh_pool_mb ignored (0..=256)");
                }
            }
            "batch_state" => {
                if let Some(next) = parse_bool(val) {
                    let prev = BATCH_STATE.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: batch_state={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid batch_state ignored");
                }
            }
            "ei_merge" => {
                if let Some(next) = parse_ei_merge(val) {
                    let prev = EI_MERGE.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: ei_merge={next} applied");
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid ei_merge ignored (0|1|2)");
                }
            }
            "ei_flat" => {
                if let Some(next) = parse_ei_flat(val) {
                    let prev = EI_FLAT.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: ei_flat={next} applied");
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid ei_flat ignored (0|1)");
                }
            }
            "ei_flat_sort" => {
                if let Some(next) = parse_ei_flat_sort(val) {
                    let prev = EI_FLAT_SORT.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: ei_flat_sort={next} applied");
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid ei_flat_sort ignored (0|1|2)");
                }
            }
            "evict_floor" => {
                if let Some(next) = parse_evict_floor(val) {
                    let prev = EVICT_FLOOR.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: evict_floor={next} applied");
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid evict_floor ignored (0..=10000)");
                }
            }
            "stamp_rebound" => {
                if let Some(next) = parse_bool(val) {
                    let prev = STAMP_REBOUND.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: stamp_rebound={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid stamp_rebound ignored");
                }
            }
            "stamp_new_tex" => {
                if let Some(next) = parse_bool(val) {
                    let prev = STAMP_NEW_TEX.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: stamp_new_tex={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid stamp_new_tex ignored");
                }
            }
            "watch_fast" => {
                if let Some(next) = parse_bool(val) {
                    let prev = WATCH_FAST.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: watch_fast={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid watch_fast ignored");
                }
            }
            "hot_rest_ms" => {
                if let Some(next) = parse_hot_rest_ms(val) {
                    let prev = HOT_REST_MS.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: hot_rest_ms={next} applied");
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid hot_rest_ms ignored (0..=2000)");
                }
            }
            "copy_diff" => {
                if let Some(next) = parse_bool(val) {
                    let prev = COPY_DIFF.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: copy_diff={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid copy_diff ignored");
                }
            }
            "land_fast" => {
                if let Some(next) = parse_bool(val) {
                    let prev = LAND_FAST.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: land_fast={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid land_fast ignored");
                }
            }
            "late_wait" => {
                if let Some(next) = parse_bool(val) {
                    let prev = LATE_WAIT.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: late_wait={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid late_wait ignored");
                }
            }
            "table_ring" => {
                if let Some(next) = parse_bool(val) {
                    let prev = TABLE_RING.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: table_ring={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid table_ring ignored");
                }
            }
            "late_fast" => {
                if let Some(next) = parse_bool(val) {
                    let prev = LATE_FAST.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: late_fast={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid late_fast ignored");
                }
            }
            "list_views" => {
                if let Some(next) = parse_bool(val) {
                    let prev = LIST_VIEWS.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: list_views={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid list_views ignored");
                }
            }
            "sync_needed" => {
                if let Some(next) = parse_bool(val) {
                    let prev = SYNC_NEEDED.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: sync_needed={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid sync_needed ignored");
                }
            }
            "gpu_root_cbv" => {
                if let Some(next) = parse_bool(val) {
                    let prev = GPU_ROOT_CBV.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: gpu_root_cbv={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid gpu_root_cbv ignored");
                }
            }
            "gpu_buf_copy" => {
                if let Some(next) = parse_bool(val) {
                    let prev = GPU_BUF_COPY.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: gpu_buf_copy={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid gpu_buf_copy ignored");
                }
            }
            "evict_throttle" => {
                if let Some(next) = parse_bool(val) {
                    let prev = EVICT_THROTTLE.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: evict_throttle={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid evict_throttle ignored");
                }
            }
            "sync_pool" => {
                if let Some(next) = parse_bool(val) {
                    let prev = SYNC_POOL.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: sync_pool={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid sync_pool ignored");
                }
            }
            "mesh_batch_cap" => {
                let parsed = match val.trim().to_ascii_lowercase().as_str() {
                    "0" | "off" | "false" | "no" => Some(0),
                    s => s.parse::<u32>().ok().filter(|&n| n <= 512),
                };
                if let Some(next) = parsed {
                    let prev = MESH_BATCH_CAP.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: mesh_batch_cap={next} applied");
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid mesh_batch_cap ignored");
                }
            }
            "prep_cache_keep" => {
                if let Some(next) = parse_bool(val) {
                    let prev = PREP_CACHE_KEEP.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: prep_cache_keep={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid prep_cache_keep ignored");
                }
            }
            "find_fix" => {
                if let Some(next) = parse_bool(val) {
                    let prev = FIND_FIX.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: find_fix={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid find_fix ignored");
                }
            }
            "work_pool" => {
                if let Some(next) = parse_work_pool(val) {
                    let prev = WORK_POOL.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: work_pool={next} applied");
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid work_pool ignored");
                }
            }
            "late_prewarm" => {
                if let Some(next) = parse_bool(val) {
                    let prev = LATE_PREWARM.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: late_prewarm={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid late_prewarm ignored");
                }
            }
            "fast_guards" => {
                if let Some(next) = parse_bool(val) {
                    let prev = FAST_GUARDS.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: fast_guards={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid fast_guards ignored");
                }
            }
            "copy_fast" => {
                if let Some(next) = parse_bool(val) {
                    let prev = COPY_FAST.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: copy_fast={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid copy_fast ignored");
                }
            }
            "copy_sub" => {
                if let Some(next) = parse_bool(val) {
                    let prev = COPY_SUB.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: copy_sub={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid copy_sub ignored");
                }
            }
            "copy_lazy" => {
                if let Some(next) = parse_bool(val) {
                    let prev = COPY_LAZY.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: copy_lazy={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid copy_lazy ignored");
                }
            }
            "copy_budget" => {
                if let Some(next) = parse_bool(val) {
                    let prev = COPY_BUDGET.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: copy_budget={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid copy_budget ignored");
                }
            }
            "tex_cap" => {
                if let Some(next) = parse_tex_cap(val) {
                    let prev = TEX_CAP.swap(next, Relaxed);
                    if prev != next {
                        TEX_CAP_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
                        tracing::info!("live: tex_cap={next} applied");
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid tex_cap ignored (expect 0|256|512|1024 or POT 64..=4096)");
                }
            }
            "tex_cap_aux" => {
                if let Some(next) = parse_tex_cap_aux(val) {
                    let prev = TEX_CAP_AUX.swap(next, Relaxed);
                    if prev != next {
                        TEX_CAP_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
                        tracing::info!("live: tex_cap_aux={next} applied");
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid tex_cap_aux ignored (expect 0/auto or POT 64..=4096)");
                }
            }
            "tex_cap_pressure" => {
                if let Some(next) = parse_bool(val) {
                    let prev = TEX_CAP_PRESSURE.swap(next, Relaxed);
                    if prev != next {
                        TEX_CAP_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
                        tracing::info!("live: tex_cap_pressure={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid tex_cap_pressure ignored");
                }
            }
            "write_watch" => {
                if let Some(next) = parse_bool(val) {
                    let prev = WRITE_WATCH.swap(next, Relaxed);
                    if prev != next {
                        #[cfg(windows)]
                        if prev && !next {
                            crate::watch::demote_all_watched();
                        }
                        tracing::info!("live: write_watch={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid write_watch ignored");
                }
            }
            "guards_shard" => {
                if let Some(next) = parse_bool(val) {
                    let prev = GUARDS_SHARD.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: guards_shard={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid guards_shard ignored");
                }
            }
            "hot_frames" => {
                if let Some(next) = parse_hot_frames(val) {
                    let prev = HOT_FRAMES.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: hot_frames={next} applied");
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid hot_frames ignored");
                }
            }
            "async_mesh" => {
                if let Some(next) = parse_bool(val) {
                    let prev = ASYNC_MESH.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: async_mesh={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid async_mesh ignored");
                }
            }
            "mesh_g1" => {
                if let Some(next) = parse_bool(val) {
                    let prev = MESH_G1.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: mesh_g1={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid mesh_g1 ignored");
                }
            }
            "ms_vs" => {
                if let Some(next) = parse_bool(val) {
                    let prev = MS_VS.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: ms_vs={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid ms_vs ignored");
                }
            }
            "gpu_timing" => {
                if let Some(next) = parse_bool(val) {
                    let prev = GPU_TIMING.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: gpu_timing={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid gpu_timing ignored");
                }
            }
            "query_zero" => {
                if let Some(next) = parse_bool(val) {
                    let prev = QUERY_ZERO.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: query_zero={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid query_zero ignored");
                }
            }
            "prewarm_heaps" => {
                if let Some(next) = parse_bool(val) {
                    let prev = PREWARM_HEAPS.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: prewarm_heaps={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid prewarm_heaps ignored");
                }
            }
            "skip_draw_viewed" => {
                if let Some(next) = parse_bool(val) {
                    let prev = SKIP_DRAW_VIEWED.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: skip_draw_viewed={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid skip_draw_viewed ignored");
                }
            }
            "diag_timers" => {
                if let Some(next) = parse_bool(val) {
                    let prev = DIAG_TIMERS.swap(next, Relaxed);
                    if prev != next {
                        tracing::info!("live: diag_timers={} applied", u8::from(next));
                    }
                } else {
                    tracing::warn!(value = val, "live: invalid diag_timers ignored");
                }
            }
            "shot" => {
                if parse_bool(val) == Some(true) {
                    SHOT_PENDING.store(true, Relaxed);
                    saw_shot = true;
                    tracing::info!("live: shot=1 armed for next present");
                }
            }
            "timeline" => {
                if parse_bool(val) == Some(true) {
                    #[cfg(windows)]
                    crate::host::arm_timeline();
                    saw_shot = true;
                    tracing::info!("live: timeline=1 armed for next full frame");
                }
            }
            _ => {}
        }
    }
    saw_shot
}

fn clear_shot_line(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        let trimmed = line.trim_start();
        let key = trimmed.split_once('=').map(|(k, _)| k.trim());
        let reset_name = if key.is_some_and(|k| k.eq_ignore_ascii_case("shot")) {
            Some("shot")
        } else if key.is_some_and(|k| k.eq_ignore_ascii_case("timeline")) {
            Some("timeline")
        } else {
            None
        };
        if let Some(name) = reset_name {
            if line.ends_with("\r\n") {
                out.push_str(&format!("{name}=0\r\n"));
            } else if line.ends_with('\n') {
                out.push_str(&format!("{name}=0\n"));
            } else {
                out.push_str(&format!("{name}=0"));
            }
        } else {
            out.push_str(line);
        }
    }
    out
}

pub(crate) fn parse_bool(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => None,
    }
}

/// Parses `VICTORY_GI_STANDIN` / `gi_standin`: returns `Some(rgba)` if enabled,
/// `None` if off or invalid.
pub(crate) fn parse_gi_standin(s: &str) -> Option<[f32; 4]> {
    parse_gi_standin_opt(s).flatten()
}

/// Returns `Some(None)` for explicit off, `Some(Some(rgba))` for valid color,
/// `None` for invalid syntax.
fn parse_gi_standin_opt(s: &str) -> Option<Option<[f32; 4]>> {
    let t = s.trim();
    match t.to_ascii_lowercase().as_str() {
        "" | "0" | "off" | "false" => return Some(None),
        "1" | "on" | "true" => return Some(Some(GI_STANDIN_DEFAULT)),
        _ => {}
    }
    let parts: Option<Vec<f32>> = t
        .split(',')
        .map(|p| p.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v >= 0.0))
        .collect();
    let v = parts?;
    let rgba = match v.as_slice() {
        &[x] => [x, x, x, 1.0],
        &[r, g, b] => [r, g, b, 1.0],
        &[r, g, b, a] => [r, g, b, a],
        _ => return None,
    };
    Some(Some(rgba))
}

fn format_gi_standin(v: Option<[f32; 4]>) -> String {
    match v {
        None => "off".into(),
        Some(c) => format!("{:.3},{:.3},{:.3},{:.2}", c[0], c[1], c[2], c[3]),
    }
}

fn parse_mesh_test(s: &str) -> Option<u32> {
    let t = s.trim().to_ascii_lowercase();
    match t.as_str() {
        "" | "0" | "all" | "off" | "none" => Some(0),
        "1" | "skip" => Some(0x1_0000),
        _ => {
            let digits = t.strip_prefix("keep:")?;
            if digits.is_empty() {
                return None;
            }
            let mut mask = 0u32;
            for b in digits.bytes() {
                let n = match b {
                    b'0'..=b'9' => b - b'0',
                    b'a'..=b'f' => 10 + (b - b'a'),
                    _ => return None,
                };
                mask |= 1u32 << n;
            }
            Some(0x2_0000 | mask)
        }
    }
}

fn format_mesh_test(mode: u32) -> String {
    if mode == 0 {
        return "all".into();
    }
    if mode == 0x1_0000 {
        return "skip".into();
    }
    let mask = mode & 0xFFFF;
    let mut s = String::from("keep-");
    for i in 0..16u32 {
        if (mask >> i) & 1 != 0 {
            s.push(char::from_digit(i, 16).unwrap());
        }
    }
    s
}

fn parse_mesh_batch(s: &str) -> Option<u32> {
    let t = s.trim().to_ascii_lowercase();
    match t.as_str() {
        "0" | "off" | "false" | "no" => Some(0),
        "1" | "on" | "true" | "yes" => Some(4),
        _ => t.parse::<u32>().ok().filter(|&n| (2..=32).contains(&n)),
    }
}

fn parse_ei_merge(s: &str) -> Option<u32> {
    match s.trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => Some(0),
        "1" | "on" | "true" | "yes" | "same" => Some(1),
        "2" | "all" | "roots" => Some(2),
        _ => None,
    }
}

fn parse_ei_flat(s: &str) -> Option<u32> {
    match s.trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => Some(0),
        "1" | "on" | "true" | "yes" => Some(1),
        _ => None,
    }
}

fn parse_ei_flat_sort(s: &str) -> Option<u32> {
    match s.trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => Some(0),
        "1" | "on" | "true" | "yes" | "strict" => Some(1),
        "2" | "all" | "le" | "relaxed" => Some(2),
        _ => None,
    }
}

pub(crate) fn parse_mirror_fast(s: &str) -> Option<u32> {
    match s.trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" | "none" => Some(0),
        "1" | "on" | "true" | "heaps" => Some(1),
        "short" => Some(2),
        "all" | "both" | "3" => Some(3),
        _ => None,
    }
}

pub(crate) fn format_mirror_fast(mode: u32) -> &'static str {
    match mode & 3 {
        0 => "off",
        1 => "heaps",
        2 => "short",
        _ => "all",
    }
}

pub(crate) fn parse_mb_switch(s: &str, on_default_mb: u64) -> Option<u64> {
    let t = s.trim().to_ascii_lowercase();
    match t.as_str() {
        "0" | "off" | "false" | "no" => Some(0),
        "1" | "on" | "true" | "yes" => Some(on_default_mb),
        _ => t.parse::<u64>().ok().filter(|&mb| mb <= 65_536),
    }
}

fn parse_guard_rest_us(s: &str) -> Option<u64> {
    let t = s.trim().to_ascii_lowercase();
    match t.as_str() {
        "0" | "off" | "false" | "no" => Some(0),
        "1" | "on" | "true" | "yes" => Some(3000),
        _ => t.parse::<u64>().ok().filter(|&us| us <= 100_000),
    }
}

fn parse_evict_floor(s: &str) -> Option<u64> {
    let t = s.trim().to_ascii_lowercase();
    match t.as_str() {
        "off" | "false" | "no" | "none" => Some(0),
        "on" | "true" | "yes" | "default" => Some(DEFAULT_EVICT_FLOOR),
        _ => t.parse::<u64>().ok().filter(|&n| n <= 10_000),
    }
}

fn parse_hot_rest_ms(s: &str) -> Option<u64> {
    let t = s.trim().to_ascii_lowercase();
    match t.as_str() {
        "0" | "off" | "false" | "no" | "none" => Some(0),
        "1" | "on" | "true" | "yes" => Some(50),
        _ => t.parse::<u64>().ok().filter(|&ms| ms <= 2_000),
    }
}

fn parse_skip_shaders(s: &str) -> Option<Vec<String>> {
    let t = s.trim();
    if t.is_empty()
        || t.eq_ignore_ascii_case("off")
        || t.eq_ignore_ascii_case("none")
        || t == "0"
    {
        return Some(Vec::new());
    }
    let mut out = Vec::new();
    for part in t.split(|c: char| c == ',' || c.is_ascii_whitespace()) {
        let tok = part.trim();
        if tok.is_empty() {
            continue;
        }
        if !(8..=16).contains(&tok.len()) || !tok.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        out.push(tok.to_ascii_lowercase());
    }
    out.sort();
    out.dedup();
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_live_values_and_resets_shot() {
        assert_eq!(parse_gi_standin_opt("off"), Some(None));
        assert_eq!(parse_gi_standin_opt("0"), Some(None));
        assert_eq!(parse_gi_standin_opt("1"), Some(Some(GI_STANDIN_DEFAULT)));
        assert_eq!(parse_gi_standin_opt("0.25"), Some(Some([0.25, 0.25, 0.25, 1.0])));
        assert_eq!(
            parse_gi_standin_opt("0.04, 0.05, 0.07"),
            Some(Some([0.04, 0.05, 0.07, 1.0]))
        );
        assert_eq!(parse_gi_standin_opt("-0.1"), None);
        assert_eq!(parse_gi_standin_opt("bad"), None);

        assert_eq!(parse_mesh_test("all"), Some(0));
        assert_eq!(parse_mesh_test("skip"), Some(0x1_0000));
        assert_eq!(parse_mesh_test("keep:0123"), Some(0x2_000F));
        assert_eq!(format_mesh_test(0x2_000F), "keep-0123");
        assert_eq!(parse_mesh_test("keep:xyz"), None);

        assert_eq!(parse_skip_shaders(""), Some(vec![]));
        assert_eq!(parse_skip_shaders("off"), Some(vec![]));
        assert_eq!(
            parse_skip_shaders("CAA78B8C, 28918b7150a7aad5, caa78b8c"),
            Some(vec!["28918b7150a7aad5".to_string(), "caa78b8c".to_string()])
        );
        assert_eq!(parse_skip_shaders("1234"), None);
        assert_eq!(parse_skip_shaders("zzzzzzzz"), None);

        assert_eq!(parse_guard_rest_us("0"), Some(0));
        assert_eq!(parse_guard_rest_us("off"), Some(0));
        assert_eq!(parse_guard_rest_us("1"), Some(3000));
        assert_eq!(parse_guard_rest_us("5000"), Some(5000));
        assert_eq!(parse_guard_rest_us("bad"), None);

        assert_eq!(parse_mesh_batch("0"), Some(0));
        assert_eq!(parse_mesh_batch("off"), Some(0));
        assert_eq!(parse_mesh_batch("1"), Some(4));
        assert_eq!(parse_mesh_batch("16"), Some(16));
        assert_eq!(parse_mesh_batch("99"), None);

        assert_eq!(ei_flat(), 0);
        apply_text("ei_flat=1\nei_flat_sort=1\n");
        assert_eq!(ei_flat(), 1);
        assert_eq!(ei_flat_sort(), 1);
        apply_text("ei_flat_sort=2\n");
        assert_eq!(ei_flat_sort(), 2);
        apply_text("ei_flat=0\nei_flat_sort=0\n");
        assert_eq!(ei_flat(), 0);
        assert_eq!(ei_flat_sort(), 0);

        apply_text(
            "safe_copy=1\nsync_in_place=1\njoin_barriers=1\nasync_submit=1\nskip_draw_tables=1\none_flight=1\npresent_queue=1\nindirect_clamp=0\nindirect_window=1\nthin=1\n",
        );
        assert!(
            safe_copy()
                && sync_in_place()
                && join_barriers()
                && async_submit()
                && skip_draw_tables()
                && one_flight()
                && present_queue()
                && !indirect_clamp()
                && indirect_window()
                && !thin()
        );
        apply_text(
            "safe_copy=0\nsync_in_place=0\njoin_barriers=0\nasync_submit=0\nskip_draw_tables=0\none_flight=0\npresent_queue=0\nindirect_clamp=1\nindirect_window=0\n",
        );
        assert!(
            !safe_copy()
                && !sync_in_place()
                && !join_barriers()
                && !async_submit()
                && !skip_draw_tables()
                && !one_flight()
                && !present_queue()
                && indirect_clamp()
                && !indirect_window()
        );

        let src = "# comment\ngi_standin=0.25\nshot=1\nindirect_rest=0\n";
        assert_eq!(
            clear_shot_line(src),
            "# comment\ngi_standin=0.25\nshot=0\nindirect_rest=0\n"
        );
    }

    #[test]
    fn skip_shaders_live_matches_prefix_and_full() {
        apply_text("skip_shaders=28918b71,caa78b8ca62bc3d6\n");
        assert!(skip_shaders_active());
        assert_eq!(
            skip_shader_hit(["28918b7150a7aad5"]),
            Some("28918b7150a7aad5")
        );
        assert_eq!(
            skip_shader_hit(["caa78b8ca62bc3d6"]),
            Some("caa78b8ca62bc3d6")
        );
        assert_eq!(skip_shader_hit(["ffd93c8a029ff016"]), None);
        apply_text("skip_shaders=\n");
        assert!(!skip_shaders_active());
        assert_eq!(skip_shader_hit(["28918b7150a7aad5"]), None);
    }

    #[test]
    fn mesh_hash_filter_matches_last_nibble() {
        MESH_TEST.store(parse_mesh_test("keep:0123").unwrap(), Relaxed);
        assert!(mesh_hash_allowed("a4fcba2259cdaae0"));
        assert!(mesh_hash_allowed("33298f350b293523"));
        assert!(!mesh_hash_allowed("33298f350b29352f"));
        MESH_TEST.store(0, Relaxed);
        assert!(mesh_hash_allowed("33298f350b29352f"));
    }

    #[test]
    fn main33_switches_default_off_and_toggle_live() {
        assert!(!port_guard() && !watch_intervals() && !parallel_flush() && !port_journal());
        assert_eq!(mirror_fast(), 0);
        assert!(!indirect_keep_readable() && vram_shadow_mb() == 0 && !pool_reclaim() && vram_gate_mb() == 0);
        apply_text(
            "port_guard=1\nwatch_intervals=1\nparallel_flush=1\nport_journal=1\nmirror_fast=all\nindirect_keep_readable=1\nvram_shadow_mb=512\npool_reclaim=1\nvram_gate=1\n",
        );
        assert!(port_guard() && watch_intervals() && parallel_flush() && port_journal());
        assert_eq!(mirror_fast(), 3);
        assert!(indirect_keep_readable() && vram_shadow_mb() == 0 && pool_reclaim() && vram_gate_mb() == 1024);
        apply_text(
            "port_guard=0\nwatch_intervals=0\nparallel_flush=0\nport_journal=0\nmirror_fast=0\nindirect_keep_readable=0\npool_reclaim=0\nvram_gate=0\n",
        );
        assert!(!port_guard() && !watch_intervals() && !parallel_flush() && !port_journal());
        assert_eq!(mirror_fast(), 0);
        assert!(!indirect_keep_readable() && !pool_reclaim() && vram_gate_mb() == 0);
    }

    #[test]
    fn evict_floor_defaults_to_8_and_toggles_live() {
        assert_eq!(evict_floor(), DEFAULT_EVICT_FLOOR);
        apply_text("evict_floor=0\n");
        assert_eq!(evict_floor(), 0);
        apply_text("evict_floor=16\n");
        assert_eq!(evict_floor(), 16);
        apply_text("evict_floor=off\n");
        assert_eq!(evict_floor(), 0);
        apply_text("evict_floor=8\n");
        assert_eq!(evict_floor(), 8);
        assert!(!stamp_rebound() && !stamp_new_tex());
        apply_text("stamp_rebound=1\nstamp_new_tex=1\n");
        assert!(stamp_rebound() && stamp_new_tex());
        apply_text("stamp_rebound=0\nstamp_new_tex=0\n");
        assert!(!stamp_rebound() && !stamp_new_tex());
    }

    #[test]
    fn taskf_switches_default_off_and_toggle_live() {
        assert!(!watch_fast() && hot_rest_ms() == 0 && !copy_diff() && !land_fast() && !late_wait());
        apply_text("watch_fast=1\nhot_rest_ms=100\ncopy_diff=1\nland_fast=1\nlate_wait=1\n");
        assert!(watch_fast() && hot_rest_ms() == 100 && copy_diff() && land_fast() && late_wait());
        apply_text("hot_rest_ms=on\n");
        assert_eq!(hot_rest_ms(), 50);
        apply_text("watch_fast=0\nhot_rest_ms=0\ncopy_diff=0\nland_fast=0\nlate_wait=0\n");
        assert!(!watch_fast() && hot_rest_ms() == 0 && !copy_diff() && !land_fast() && !late_wait());
    }

    #[test]
    fn taskg_switches_default_off_and_toggle_live() {
        assert!(!table_ring() && !late_fast() && !list_views());
        apply_text("table_ring=1\nlate_fast=1\nlist_views=1\n");
        assert!(table_ring() && late_fast() && list_views());
        apply_text("table_ring=0\nlate_fast=0\nlist_views=0\n");
        assert!(!table_ring() && !late_fast() && !list_views());
    }

    #[test]
    fn taskh_switches_default_off_and_toggle_live() {
        assert!(!sync_needed() && !gpu_root_cbv() && !gpu_buf_copy() && !evict_throttle());
        apply_text("sync_needed=1\ngpu_root_cbv=1\ngpu_buf_copy=1\nevict_throttle=1\n");
        assert!(sync_needed() && gpu_root_cbv() && gpu_buf_copy() && evict_throttle());
        apply_text("sync_needed=0\ngpu_root_cbv=0\ngpu_buf_copy=0\nevict_throttle=0\n");
        assert!(!sync_needed() && !gpu_root_cbv() && !gpu_buf_copy() && !evict_throttle());
    }

    #[test]
    fn taski_switches_default_off_and_toggle_live() {
        assert!(!sync_pool() && mesh_batch_cap() == 0 && !prep_cache_keep() && !find_fix());
        apply_text("sync_pool=1\nmesh_batch_cap=32\nprep_cache_keep=1\nfind_fix=1\n");
        assert!(sync_pool() && mesh_batch_cap() == 32 && prep_cache_keep() && find_fix());
        apply_text("sync_pool=0\nmesh_batch_cap=0\nprep_cache_keep=0\nfind_fix=0\n");
        assert!(!sync_pool() && mesh_batch_cap() == 0 && !prep_cache_keep() && !find_fix());
        assert_eq!(clear_shot_line("timeline=1\nshot=1\n"), "timeline=0\nshot=0\n");
    }

    #[test]
    fn taskj_switches_default_off_and_toggle_live() {
        assert!(work_pool() == 0 && !late_prewarm());
        apply_text("work_pool=1\nlate_prewarm=1\n");
        assert!(work_pool() == 1 && late_prewarm());
        apply_text("work_pool=4\n");
        assert_eq!(work_pool(), 4);
        apply_text("work_pool=0\nlate_prewarm=0\n");
        assert!(work_pool() == 0 && !late_prewarm());
    }

    #[test]
    fn taskk_switches_default_off_and_toggle_live() {
        assert!(!fast_guards() && !guards_shard() && hot_frames() == 0);
        apply_text("fast_guards=1\nguards_shard=1\nhot_frames=8\n");
        assert!(fast_guards() && guards_shard() && hot_frames() == 8);
        apply_text("hot_frames=on\n");
        assert_eq!(hot_frames(), 4);
        apply_text("fast_guards=0\nguards_shard=0\nhot_frames=0\n");
        assert!(!fast_guards() && !guards_shard() && hot_frames() == 0);
    }

    #[test]
    fn taskl_copy_fast_defaults_off_and_toggles_live() {
        assert!(!copy_fast() && !copy_sub() && !copy_lazy() && !copy_budget());
        apply_text("copy_sub=1\n");
        assert!(copy_sub() && !copy_lazy() && !copy_budget());
        apply_text("copy_sub=0\ncopy_lazy=1\n");
        assert!(!copy_sub() && copy_lazy() && !copy_budget());
        apply_text("copy_lazy=0\ncopy_budget=1\n");
        assert!(!copy_sub() && !copy_lazy() && copy_budget());
        apply_text("copy_budget=0\ncopy_fast=1\n");
        assert!(copy_fast() && copy_sub() && copy_lazy() && copy_budget());
        apply_text("copy_fast=0\n");
        assert!(!copy_fast() && !copy_sub() && !copy_lazy() && !copy_budget());
    }

    #[test]
    fn taskm_tex_cap_switches_default_off_and_toggle_live() {
        assert_eq!(tex_cap(), 0);
        assert_eq!(tex_cap_aux(), 0);
        assert_eq!(effective_tex_cap_aux(), 0);
        assert!(!tex_cap_pressure());
        let g0 = tex_cap_gen();
        apply_text("tex_cap=512\n");
        assert_eq!(tex_cap(), 512);
        assert_eq!(tex_cap_aux(), 0);
        assert_eq!(effective_tex_cap_aux(), 256);
        let g1 = tex_cap_gen();
        assert!(g1 > g0);
        apply_text("tex_cap_aux=128\ntex_cap_pressure=1\n");
        assert_eq!(tex_cap_aux(), 128);
        assert_eq!(effective_tex_cap_aux(), 128);
        assert!(tex_cap_pressure());
        assert!(tex_cap_gen() > g1);
        apply_text("tex_cap=1024\ntex_cap_aux=auto\n");
        assert_eq!(tex_cap(), 1024);
        assert_eq!(tex_cap_aux(), 0);
        assert_eq!(effective_tex_cap_aux(), 512);
        // Invalid non-POT values are ignored without changing state.
        apply_text("tex_cap=300\ntex_cap_aux=99\n");
        assert_eq!(tex_cap(), 1024);
        assert_eq!(tex_cap_aux(), 0);
        apply_text("tex_cap=0\ntex_cap_aux=0\ntex_cap_pressure=0\n");
        assert_eq!(tex_cap(), 0);
        assert_eq!(effective_tex_cap_aux(), 0);
        assert!(!tex_cap_pressure());
    }

    #[test]
    fn taskn_write_watch_defaults_off_and_toggles_live() {
        assert!(!write_watch());
        apply_text("write_watch=1\n");
        assert!(write_watch());
        apply_text("write_watch=0\n");
        assert!(!write_watch());
    }
}
