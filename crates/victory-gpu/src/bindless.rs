//! Views shaders reach through the resource heap itself (decision 0007,
//! "Heap-indexed views"). Grand Theft Auto VI is largely bindless: its
//! shaders load descriptors at indices they take from root constants or
//! memory (`HostShader::heap`), so no draw names the views it reads. Every
//! view the title writes into a shader-visible heap gets its host view when
//! it is written (`descriptor::host`), and each heap keeps here what its
//! slots view that title memory feeds: ranges of host buffer copies, and
//! textures whose contents the title writes. A submission whose lists run
//! such shaders first brings all of them up to date (what changed since,
//! `crate::watch`).

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use crate::descriptor::View;
use crate::host::HostList;
use crate::object::This;
use crate::shadow::Shadow;

/// What a title heap slot views that title memory feeds.
#[derive(Clone)]
pub(crate) enum Seen {
    /// `len` bytes at `address` of a buffer's host copy; unordered access.
    Buffer(Arc<Shadow>, u64, u64, bool),
    /// A title texture (resource object) whose contents the title writes, with
    /// a weak reference to its host copy for lock-free clean-bit checks in
    /// [`uploads`].
    Texture(usize, std::sync::Weak<crate::resource::HostTexture>),
    /// A view left without a host view (textures the title placed itself),
    /// by kind (diagnostics: `KINDS`), with a placed texture's address and
    /// console bytes.
    Left(#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))] (usize, u64, u64)),
}

fn same_seen(a: &Seen, b: &Seen) -> bool {
    match (a, b) {
        (Seen::Buffer(sa, aa, la, ua), Seen::Buffer(sb, ab, lb, ub)) => {
            Arc::ptr_eq(sa, sb) && aa == ab && la == lb && ua == ub
        }
        (Seen::Texture(ra, wa), Seen::Texture(rb, wb)) => ra == rb && wa.ptr_eq(wb),
        (Seen::Left(la), Seen::Left(lb)) => la == lb,
        _ => false,
    }
}

/// Kinds of views left without a host view, for the census.
#[cfg(feature = "diagnostics")]
const KINDS: [&str; 4] = ["buffer", "unordered buffer", "placed texture", "other"];

/// Number of independent shards in [`Viewed`] so recording threads mirroring
/// view-heap slots in parallel do not serialize on one heap-wide mutex.
const SHARDS: usize = 64;

#[inline]
fn shard_of(index: u32) -> usize {
    (index as usize) & (SHARDS - 1)
}

/// A heap's slots that view title memory, and the distinct buffer ranges
/// and textures among them (with how many slots view each).
pub(crate) struct Viewed {
    shards: [Mutex<Inner>; SHARDS],
}

impl Default for Viewed {
    fn default() -> Self {
        Self {
            shards: std::array::from_fn(|_| Mutex::new(Inner::default())),
        }
    }
}

type Range = (usize, u64, u64, bool);

/// A merged range: copy, start, bytes, unordered access, the copy's bit in
/// the change tracker (`crate::watch::clean_bit`).
type Hull = (Arc<Shadow>, u64, u64, bool, Option<u32>);

#[derive(Default)]
struct Inner {
    slots: HashMap<u32, Seen>,
    ranges: HashMap<Range, (u32, Arc<Shadow>)>,
    textures: HashMap<usize, (u32, std::sync::Weak<crate::resource::HostTexture>)>,
    /// `ranges` merged per copy and kind ([`Viewed::ranges`]), kept current
    /// as ranges come and go (each list running heap shaders asks for all
    /// of them; rebuilt whole after every change, they cost 13-27 ms a frame,
    /// run perf4).
    hulls: HashMap<(usize, bool), Hull>,
    /// Per copy and kind (unordered access): the copy, and how many ranges
    /// start and end at each offset, so that the hulls are made from the
    /// copies, not from every range (the title rewrites slots between most
    /// lists, and remerging the world's 130,000 ranges each time cost 0.15
    /// s per frame).
    ends: HashMap<(usize, bool), Ends>,
}

/// A copy, and the counts of its ranges' starts and ends.
type Ends = (Arc<Shadow>, BTreeMap<u64, u32>, BTreeMap<u64, u32>);

/// One more (`add`) or one fewer of `at` in `counts`.
fn tally(counts: &mut BTreeMap<u64, u32>, at: u64, add: bool) {
    let n = counts.entry(at).or_insert(0);
    *n = if add { *n + 1 } else { n.saturating_sub(1) };
    if *n == 0 {
        counts.remove(&at);
    }
}

impl Inner {
    fn count(&mut self, seen: &Seen, add: bool) {
        let step = |n: &mut u32| if add { *n += 1 } else { *n = n.saturating_sub(1) };
        match seen {
            Seen::Buffer(shadow, address, len, uav) => {
                let key = (Arc::as_ptr(shadow) as usize, *address, address + len, *uav);
                let e = self.ranges.entry(key).or_insert_with(|| (0, shadow.clone()));
                let was = e.0;
                step(&mut e.0);
                let now = e.0;
                if now == 0 {
                    self.ranges.remove(&key);
                }
                // A range came or went: its copy's hull may change.
                if (was == 0) != (now == 0) {
                    let ends = self
                        .ends
                        .entry((key.0, key.3))
                        .or_insert_with(|| (shadow.clone(), BTreeMap::new(), BTreeMap::new()));
                    tally(&mut ends.1, key.1, now > 0);
                    tally(&mut ends.2, key.2, now > 0);
                    let hull = match (ends.1.keys().next(), ends.2.keys().next_back()) {
                        (Some(&from), Some(&to)) => Some((shadow.clone(), from, to - from, key.3, shadow.dirty_bit())),
                        _ => None,
                    };
                    match hull {
                        Some(hull) => {
                            self.hulls.insert((key.0, key.3), hull);
                        }
                        None => {
                            self.ends.remove(&(key.0, key.3));
                            self.hulls.remove(&(key.0, key.3));
                        }
                    }
                }
            }
            Seen::Texture(r, weak) => {
                let entry = self
                    .textures
                    .entry(*r)
                    .or_insert_with(|| (0, weak.clone()));
                if add {
                    entry.1 = weak.clone();
                }
                step(&mut entry.0);
                if entry.0 == 0 {
                    self.textures.remove(r);
                }
            }
            Seen::Left(_) => {}
        }
    }
}

impl Viewed {
    /// Title slot `index` now holds `view` (none: no view), made on the
    /// host (`made`) or left without a host view.
    pub(crate) fn set(&self, index: u32, view: Option<&View>, made: bool) {
        let seen = view.and_then(|v| if made { seen(v) } else { Some(Seen::Left(left_kind(v))) });
        self.set_seen(index, seen);
    }

    /// Title slot `index` now holds pre-resolved `seen` (avoids redundant
    /// `view_copy` / `placed_texture` / `GetDesc` lookups when the caller
    /// already resolved the view).
    pub(crate) fn set_seen(&self, index: u32, seen: Option<Seen>) {
        let mut inner = self.shards[shard_of(index)]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        match (inner.slots.get(&index), seen.as_ref()) {
            (Some(old), Some(new)) if same_seen(old, new) => return,
            (None, None) => return,
            _ => {}
        }
        if let Some(old) = inner.slots.remove(&index) {
            inner.count(&old, false);
        }
        if let Some(seen) = seen {
            inner.count(&seen, true);
            inner.slots.insert(index, seen);
        }
    }

    /// The buffer ranges views reach, merged per host copy and kind
    /// (shader resource, unordered access): copy, start, bytes.
    #[cfg(any(test, feature = "diagnostics"))]
    fn ranges(&self) -> Vec<Hull> {
        let mut merged: HashMap<(usize, bool), (Arc<Shadow>, u64, u64, bool, Option<u32>)> =
            HashMap::new();
        for shard in &self.shards {
            let inner = shard.lock().unwrap_or_else(|e| e.into_inner());
            for (&k, (shadow, from, len, uav, bit)) in &inner.hulls {
                let to = from + len;
                merged
                    .entry(k)
                    .and_modify(|e| {
                        let cur_to = e.1 + e.2;
                        let lo = e.1.min(*from);
                        let hi = cur_to.max(to);
                        e.1 = lo;
                        e.2 = hi - lo;
                    })
                    .or_insert_with(|| (shadow.clone(), *from, *len, *uav, *bit));
            }
        }
        merged.into_values().collect()
    }
}

/// What a made view reads that title memory feeds.
fn seen(view: &View) -> Option<Seen> {
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    if let View::Shader(resource, _) = view
        && let Some(texture) = crate::resource::made_copy(*resource as This)
    {
        return texture
            .title_written()
            .then(|| Seen::Texture(*resource, Arc::downgrade(&texture)));
    }
    // The copy the host view reads.
    let (shadow, address, len) = match *view {
        View::Constant(address, size) => {
            let len = u64::from(size);
            ((len > 0).then(|| crate::shadow::find(address, len)).flatten()?, address, len)
        }
        _ => crate::descriptor::host::view_copy(view)?,
    };
    let uav = matches!(view, View::Unordered(..) | View::Placed(true, ..));
    if len == 0 {
        return None;
    }
    let len = len.min(shadow.left(address));
    Some(Seen::Buffer(shadow, address, len, uav))
}

pub(crate) fn left_kind(view: &View) -> (usize, u64, u64) {
    match view {
        View::Placed(_, resource, desc) if resource[0] != 1 => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            (2, address, crate::resource::placed_size(resource).unwrap_or(0))
        }
        View::Unordered(..) | View::Placed(true, ..) => (1, 0, 0),
        View::Shader(..) | View::Placed(false, ..) | View::Constant(..) => (0, 0, 0),
        _ => (3, 0, 0),
    }
}

/// At submission, before anything else of it: the textures the heaps of its
/// heap-indexing lists view, and `textures` (staging and host texture of
/// those its lists read through tables, `crate::texture::upload`), are
/// brought up to date, those whose title memory changed copied into their
/// host textures by a list of ours, which the submission runs first (and
/// leaves them readable by shaders): each at most once.
///
/// shortcut: a title copy into texture memory recorded in the same
/// submission shows from the next one on.
/// Task L (`copy_fast=1`): per-frame byte budget for bindless heap-only texture
/// uploads so entering a new area spreads hundreds of newly-used textures across
/// several frames. Direct table-bound textures are never throttled.
const HEAP_TEX_FRAME_BUDGET: u64 = 24 << 20;
static HEAP_TEX_FRAME_BYTES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn reset_frame_budget() {
    HEAP_TEX_FRAME_BYTES.store(0, Relaxed);
}

pub(crate) fn uploads(
    heaps: &[Arc<Viewed>],
    textures: &[(Arc<crate::texture::Staging>, Arc<crate::resource::HostTexture>)],
) -> Option<Uploads> {
    if !crate::host::late_flying() {
        crate::texture::recycle();
    }
    let list = match UPLOAD_LIST.lock().unwrap_or_else(|e| e.into_inner()).0.take() {
        // Closed by the last submission, which has run.
        Some(list) => {
            list.reset();
            list
        }
        // Made open (first use, or previous upload list is still in flight).
        None => {
            let list = crate::host::host()?.new_list().ok()?;
            list.set_ours();
            list
        }
    };
    let uploads = Uploads(Some(list));
    let list = uploads.list();
    // What to bring up: the textures lists read through tables, and those
    // the heaps view that shaders read lately. Collected under the heaps'
    // locks and brought up without them, several at a time: reading title
    // memory, detiling and making staging buffers took half the submitting
    // thread in a new shot, and title threads setting views waited on the
    // lock meanwhile (run evict5).
    let mut work: Vec<(Arc<crate::texture::Staging>, Arc<crate::resource::HostTexture>)> = Vec::new();
    let mut staged = std::collections::HashSet::new();
    for (staging, copy) in textures {
        // A host copy wrote it in a submission made before this one (it
        // was not when the list was recorded).
        if copy.host_written.load(Relaxed) || !staging.maybe_changed() {
            continue;
        }
        if staged.insert(Arc::as_ptr(staging)) {
            work.push((staging.clone(), copy.clone()));
        }
    }
    let budget_on = crate::watch::copy_budget();
    let mut heap_work: Vec<(Arc<crate::texture::Staging>, Arc<crate::resource::HostTexture>, u64)> =
        Vec::new();
    let mut done = std::collections::HashSet::new();
    for viewed in heaps {
        for shard in &viewed.shards {
            let inner = shard.lock().unwrap_or_else(|e| e.into_inner());
            for (&r, (_, weak)) in &inner.textures {
                if !done.insert(r) {
                    continue;
                }
                // Not made (given up, or never read): nothing to bring up.
                let Some(texture) = weak.upgrade() else {
                    continue;
                };
                if !texture.used_recently() {
                    continue;
                }
                // Its contents are the host's since a host copy wrote it.
                if texture.host_written.load(Relaxed) {
                    continue;
                }
                // Lock-free fast skip: already staged and clean since last upload.
                if texture.staging_clean() {
                    continue;
                }
                if let Some(staging) = crate::texture::staging_for_copy(r as This, &texture)
                    && staging.maybe_changed()
                    && staged.insert(Arc::as_ptr(&staging))
                {
                    // Pace only cold first-time uploads (new-area bursts); already-live
                    // dynamic textures (UI/Bink/updates) always upload immediately.
                    if budget_on && staging.is_first_upload() {
                        let bytes = staging.memory_range().1 as u64;
                        heap_work.push((staging, texture, bytes));
                    } else {
                        work.push((staging, texture));
                    }
                }
            }
        }
    }
    if budget_on && !heap_work.is_empty() {
        // Upload smaller UI/material/LUT textures first; spread large new-area
        // environment textures across frames within `HEAP_TEX_FRAME_BUDGET`.
        heap_work.sort_unstable_by_key(|&(_, _, bytes)| bytes);
        for (staging, texture, bytes) in heap_work {
            let used = HEAP_TEX_FRAME_BYTES.load(Relaxed);
            if used > 0 && used.saturating_add(bytes) > HEAP_TEX_FRAME_BUDGET {
                continue;
            }
            HEAP_TEX_FRAME_BYTES.fetch_add(bytes.max(1), Relaxed);
            work.push((staging, texture));
        }
    }
    let mut recorded = false;
    // The textures copied into stay alive in `work` until recorded.
    let mut readable = Vec::new();
    for ((staging, copy), upload) in work.iter().zip(crate::texture::refresh_all(&work)) {
        if let Some(upload) = upload {
            readable.extend(crate::texture::record_upload(list, copy, staging, &upload));
            recorded = true;
            #[cfg(feature = "diagnostics")]
            UPLOADED.fetch_add(1, Relaxed);
        }
    }
    if !readable.is_empty() {
        // SAFETY: an open list; the barriers name live textures.
        unsafe { list.list.barriers(&readable) };
    }
    list.close();
    // A list recording nothing is not run (its reset next time is fine).
    recorded.then_some(uploads)
}

/// Reusable closed upload list between submissions.
struct Holder(Option<HostList>);
// SAFETY: D3D12 objects are free-threaded; the list is taken out for one
// submission and returned on Drop after that submission finishes on the GPU.
unsafe impl Send for Holder {}

static UPLOAD_LIST: Mutex<Holder> = Mutex::new(Holder(None));

/// The upload list of a submission, ours until it has run on the GPU (`Send` so
/// `one_flight` can hand it to the landing thread).
pub(crate) struct Uploads(Option<HostList>);

impl Uploads {
    pub(crate) fn list(&self) -> &HostList {
        self.0.as_ref().expect("held until dropped")
    }
}

impl Drop for Uploads {
    fn drop(&mut self) {
        if let Some(list) = self.0.take() {
            let mut slot = UPLOAD_LIST.lock().unwrap_or_else(|e| e.into_inner());
            if slot.0.is_none() {
                slot.0 = Some(list);
            }
        }
    }
}

/// Per submission: brings the buffer ranges a heap's views reach up to date
/// (in the submission's batch of refreshes): the pages the title changed
/// since their copies took them.
///
/// shortcut: what shaders write through the heap's unordered access views
/// stays in the host copies (later draws read it there) and does not go
/// back to title memory, so the CPU does not see it, and a page the title
/// also writes is copied over from title memory, losing the GPU's bytes
/// there. Copying back the whole unordered ranges after every submission
/// (about 1 GB of them in the world) cost seconds per frame; the upgrade
/// is shaders marking the pages they write (as `crate::memory` does).
///
/// Copies the title has not written since they took it are passed by: a
/// world submission's heaps reach ~9,000 copies, a few of them written.
pub(crate) fn refresh(viewed: &Viewed, mut add: impl FnMut(&Arc<Shadow>, usize, usize)) {
    for shard in &viewed.shards {
        let inner = shard.lock().unwrap_or_else(|e| e.into_inner());
        for (shadow, address, len, _, bit) in inner.hulls.values() {
            if !crate::watch::clean_bit(*bit) {
                add(shadow, *address as usize, *len as usize);
            }
        }
    }
}

/// Whether any dirty heap-viewed texture whose staging would be uploaded reads
/// title memory overlapping `ranges` (sorted disjoint `[from, to)`). Used by
/// `late_wait` to settle before uploading a texture a flight's shaders write.
pub(crate) fn any_dirty_texture_in(heaps: &[Arc<Viewed>], ranges: &[(usize, usize)]) -> bool {
    if ranges.is_empty() || heaps.is_empty() {
        return false;
    }
    let touches = |from: usize, to: usize| {
        if from >= to {
            return false;
        }
        let at = ranges.partition_point(|r| r.1 <= from);
        ranges.get(at).is_some_and(|r| r.0 < to)
    };
    let mut seen = std::collections::HashSet::new();
    for viewed in heaps {
        for shard in &viewed.shards {
            let inner = shard.lock().unwrap_or_else(|e| e.into_inner());
            for (&r, (_, weak)) in &inner.textures {
                if !seen.insert(r) {
                    continue;
                }
                let Some(texture) = weak.upgrade() else {
                    continue;
                };
                if !texture.used_recently()
                    || texture.host_written.load(Relaxed)
                    || texture.staging_clean()
                {
                    continue;
                }
                if let Some(staging) = crate::texture::staging_for_copy(r as This, &texture)
                    && staging.maybe_changed()
                {
                    let (addr, len) = staging.memory_range();
                    if touches(addr, addr.saturating_add(len)) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Draws and dispatches run with heap-indexing shaders, those of them
/// writing through the heap, textures uploaded for heaps (diagnostics).
static HEAP_DRAWS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
#[cfg(feature = "diagnostics")]
static UPLOADED: AtomicU64 = AtomicU64::new(0);

/// A draw or dispatch runs a shader that indexes the heap (and writes
/// through it).
pub(crate) fn note_draw(writes: bool) {
    HEAP_DRAWS[0].fetch_add(1, Relaxed);
    if writes {
        HEAP_DRAWS[1].fetch_add(1, Relaxed);
    }
}

/// Every view heap's registry.
static HEAPS: Mutex<Vec<std::sync::Weak<Viewed>>> = Mutex::new(Vec::new());

pub(crate) fn register(viewed: &Arc<Viewed>) {
    let mut heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    heaps.retain(|h| h.strong_count() > 0);
    heaps.push(Arc::downgrade(viewed));
}

/// The title released `resource`: slots viewing it as a texture view
/// nothing to upload any more (its memory may be gone).
pub(crate) fn forget(resource: usize) {
    let heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for viewed in heaps.iter().filter_map(std::sync::Weak::upgrade) {
        for shard in &viewed.shards {
            let mut inner = shard.lock().unwrap_or_else(|e| e.into_inner());
            if inner.textures.remove(&resource).is_some() {
                inner.slots.retain(|_, seen| !matches!(seen, Seen::Texture(r, _) if *r == resource));
            }
        }
    }
}

/// Logs, per frame over `frames`, the heap-indexed draws, and what the
/// view heaps' slots view (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn log(frames: f64) {
    let [draws, writes] = [0, 1].map(|i| HEAP_DRAWS[i].swap(0, Relaxed) as f64 / frames);
    let uploaded = UPLOADED.swap(0, Relaxed) as f64 / frames;
    let heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for viewed in heaps.iter().filter_map(std::sync::Weak::upgrade) {
        let mut left = [0u32; KINDS.len()];
        let (mut buffers, mut textures) = (0u32, 0u32);
        // Placed textures left null: the largest at each address.
        let mut placed = HashMap::new();
        let mut distinct_ranges: std::collections::HashSet<Range> = std::collections::HashSet::new();
        let mut distinct_textures: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut distinct_copies: std::collections::HashSet<usize> = std::collections::HashSet::new();
        for shard in &viewed.shards {
            let inner = shard.lock().unwrap_or_else(|e| e.into_inner());
            for seen in inner.slots.values() {
                match seen {
                    Seen::Buffer(..) => buffers += 1,
                    Seen::Texture(..) => textures += 1,
                    Seen::Left((k, address, bytes)) => {
                        left[*k] += 1;
                        if *k == 2 {
                            let b = placed.entry(*address).or_insert(0u64);
                            *b = (*b).max(*bytes);
                        }
                    }
                }
            }
            for &k in inner.ranges.keys() {
                distinct_ranges.insert(k);
                distinct_copies.insert(k.0);
            }
            for &t in inner.textures.keys() {
                distinct_textures.insert(t);
            }
        }
        let placed_mb = placed.values().sum::<u64>() as f64 / 1e6;
        let bytes: u64 = distinct_ranges.iter().map(|&(_, a, b, _)| b - a).sum();
        let hulls = viewed.ranges();
        let uav_hulls: u64 = hulls.iter().filter(|r| r.3).map(|r| r.2).sum();
        let all_hulls: u64 = hulls.iter().map(|r| r.2).sum();
        let copies = distinct_copies.len();
        let left: Vec<String> = KINDS.iter().zip(left).map(|(k, n)| format!("{k} {n}")).collect();
        let all = crate::shadow::all();
        let all_bytes: u64 = all.iter().map(|s| s.range().1).sum();
        tracing::info!(
            "heap views: {draws:.0} draws/frame index the heap ({writes:.0} writing through it), \
             {uploaded:.0} textures uploaded/frame; slots: {buffers} buffer views ({} ranges, \
             {:.1} MB, {copies} copies), {textures} title-written textures ({} distinct); \
             left null: {} (placed textures at {} addresses, {placed_mb:.0} MB); \
             host copies of title memory: {} ({:.1} MB); hulls {:.1} MB, unordered {:.1} MB",
            distinct_ranges.len(),
            bytes as f64 / 1e6,
            distinct_textures.len(),
            left.join(", "),
            placed.len(),
            all.len(),
            all_bytes as f64 / 1e6,
            all_hulls as f64 / 1e6,
            uav_hulls as f64 / 1e6
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{HRESULT, S_OK};
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::s;

    /// Reads slots 0 (raw buffer) and 2 (texture) of the heap and writes
    /// slot 1 (raw unordered buffer): through a table over the heap's
    /// start, the same slots a shader indexing the heap reads.
    const SOURCE: &str = r#"
#define RS "DescriptorTable(SRV(t0), UAV(u0), SRV(t1))"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
Texture2D<float4> tex : register(t1);
[RootSignature(RS)]
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint texel = (uint)round(tex.Load(int3(id.x % 4, 0, 0)).x * 255.0);
    dst.Store(id.x * 4, src.Load(id.x * 4) + texel);
}
"#;

    fn compile() -> (ID3D12RootSignature, ID3D12PipelineState) {
        let host = crate::host::host().unwrap();
        let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
        // SAFETY: the source and names outlive the call.
        unsafe {
            D3DCompile(
                SOURCE.as_ptr().cast(),
                SOURCE.len(),
                s!("heap"),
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

    /// A title resource from a description in the console's layout (56
    /// bytes: dimension, alignment, width, height, depth and mips, format,
    /// samples, layout, flags).
    fn resource(dimension: u32, width: u64, height: u32, format: u32, layout: u32) -> This {
        let desc: [u32; 14] = [
            dimension, 0, 0, 0, width as u32, (width >> 32) as u32, height, 1 | 1 << 16, format, 1, 0,
            layout, 0, 0,
        ];
        let properties = [1u32, 0, 0, 0, 0];
        let mut out = std::ptr::null();
        let iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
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

    /// A title resource at `address` (title memory of its own), as the
    /// title places buffers and textures in its heaps.
    fn resource_at(address: usize, dimension: u32, width: u64, height: u32, format: u32, layout: u32) -> This {
        let desc: [u32; 14] = [
            dimension, 0, 0, 0, width as u32, (width >> 32) as u32, height, 1 | 1 << 16, format, 1, 0,
            layout, 0, 0,
        ];
        let mut out = std::ptr::null();
        let iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let made = crate::resource::create_at_address(
            std::ptr::null(),
            address as u64,
            desc.as_ptr().cast(),
            0,
            std::ptr::null(),
            &iid,
            &mut out,
        );
        assert_eq!(made, S_OK);
        out
    }

    const LINEAR: u32 = 0x100;

    /// A copy's hull is its live ranges' first start to last end, kept as
    /// slots come and go; a copy no slot views any more has none.
    #[test]
    fn hulls_follow_the_ranges() {
        let memory = vec![0u8; 0x1000];
        let at = memory.as_ptr() as u64;
        crate::shadow::register(at as usize, at, 0x1000);
        let Some(copy) = crate::shadow::find(at, 0x1000) else {
            crate::shadow::unregister(at as usize, at);
            return; // no host GPU here
        };
        let viewed = Viewed::default();
        let set = |slot: u32, range: Option<(u64, u64)>| {
            let seen = range.map(|(from, len)| Seen::Buffer(copy.clone(), at + from, len, false));
            viewed.set_seen(slot, seen);
        };
        let hull = || viewed.ranges().iter().map(|h| (h.1 - at, h.2)).collect::<Vec<_>>();
        set(0, Some((0x100, 0x100)));
        set(1, Some((0x800, 0x200)));
        set(2, Some((0x100, 0x100)));
        assert_eq!(hull(), [(0x100, 0x900)]);
        set(1, None);
        assert_eq!(hull(), [(0x100, 0x100)], "the far range gone");
        set(0, None);
        assert_eq!(hull(), [(0x100, 0x100)], "one slot still views it");
        set(2, None);
        assert!(hull().is_empty());
        crate::shadow::unregister(at as usize, at);
    }

    /// The title writes a buffer and a texture, and views of them and of an
    /// output buffer into its heap; a shader reaching them only through the
    /// heap (no table entry names them) reads what the title wrote at
    /// submission, every round (the title rewrites both each time, as Bink
    /// rewrites its planes every frame). The output buffer is not read back
    /// into title memory (`refresh`'s shortcut): it is read from its host
    /// copy.
    #[test]
    fn heap_views_are_current() {
        let (src, dst) = (resource(1, 256, 1, 0, 1), resource(1, 256, 1, 0, 1));
        let tex = resource(3, 4, 1, 28, LINEAR);
        let write = |base: u32, texel: u8| {
            let (src_bytes, _) = crate::resource::buffer_bytes(src).unwrap();
            let (tex_bytes, tex_desc) = crate::resource::texture_memory(tex).unwrap();
            let size = crate::resource::texture_layout(&tex_desc).unwrap().planes[0].layout.size as usize;
            // SAFETY: the resources' own memory, 256 bytes and the texture's.
            unsafe {
                let words = std::slice::from_raw_parts_mut(src_bytes.cast::<u32>(), 64);
                for (i, w) in words.iter_mut().enumerate() {
                    *w = base + i as u32;
                }
                std::ptr::write_bytes(tex_bytes.cast_mut(), texel, size);
            }
        };
        rounds(src, dst, tex, write);
    }

    /// The same with the buffer and the texture in one view of physical
    /// pages and the title writing them through another (the title fills its
    /// heaps through a pool view): every round must reach the shader.
    #[test]
    fn heap_views_follow_writes_through_another_mapping() {
        let (a, b) = crate::watch::tests::twin_views(2);
        let src = resource_at(a, 1, 256, 1, 0, 1);
        let tex = resource_at(a + PAGE_BYTES, 3, 4, 1, 28, LINEAR);
        let dst = resource(1, 256, 1, 0, 1);
        let (_, tex_desc) = crate::resource::texture_memory(tex).unwrap();
        let size = crate::resource::texture_layout(&tex_desc).unwrap().planes[0].layout.size as usize;
        let write = |base: u32, texel: u8| {
            // SAFETY: the second view of the buffer's and the texture's pages.
            unsafe {
                let words = std::slice::from_raw_parts_mut(b as *mut u32, 64);
                for (i, w) in words.iter_mut().enumerate() {
                    *w = base + i as u32;
                }
                std::ptr::write_bytes((b + PAGE_BYTES) as *mut u8, texel, size);
            }
        };
        rounds(src, dst, tex, write);
    }

    const PAGE_BYTES: usize = crate::watch::PAGE;

    /// Three rounds of: record a dispatch reading slots 0 and 2 and writing
    /// slot 1, let the title `write` (after recording, before submitting),
    /// submit, check the output's host copy.
    fn rounds(src: This, dst: This, tex: This, write: impl Fn(u32, u8)) {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        // A shader-visible view heap of 8 slots, in memory of its own.
        let heap_desc: [u32; 8] = [0, 8, 1, 0, 0, 0, 0, 0];
        let mut heap = null;
        let iid = crate::object::guid(
            0x8efb471d,
            0x616c,
            0x4f49,
            [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
        );
        assert_eq!(crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut heap), S_OK);
        let title_heap = crate::descriptor::heap(heap);
        let slot = |i: u64| title_heap.start + 32 * i;
        // Raw views of 64 dwords: format R32_TYPELESS, buffer dimension,
        // the default mapping, then first element, count, stride, flags.
        let srv: [u32; 10] = [39, 1, 0x1688, 0, 0, 0, 64, 0, 1, 0];
        let uav: [u32; 10] = [39, 1, 0, 0, 64, 0, 0, 0, 1, 0];
        crate::descriptor::create_srv(null, src, &srv, slot(0));
        crate::descriptor::create_uav(null, dst, null, &uav, slot(1));
        crate::descriptor::create_srv(null, tex, std::ptr::null(), slot(2));
        let heap_host = title_heap.host().expect("a host view heap");
        let (root, pso) = compile();
        let list = host.new_list().unwrap();
        let (dst_bytes, _) = crate::resource::buffer_bytes(dst).unwrap();
        let out = crate::shadow::find(dst_bytes as u64, 256).expect("the output's host copy");
        for (round, (base, texel)) in [(1000u32, 0x40u8), (5000, 0x10), (9000, 0x22)].into_iter().enumerate() {
            if round > 0 {
                list.reset();
            }
            // SAFETY: an open list, live objects of ours.
            unsafe {
                list.list.SetDescriptorHeaps(&[Some(heap_host.heap.clone())]);
                list.list.SetComputeRootSignature(&root);
                list.list.SetComputeRootDescriptorTable(0, heap_host.gpu(0));
                list.list.SetPipelineState(&pso);
                list.list.Dispatch(4, 1, 1);
            }
            list.defer_heap(&heap_host.viewed);
            list.close();
            // The title writes after recording, before submitting.
            write(base, texel);
            host.execute(&[&list]);
            let words = out.read_host(dst_bytes as u64, 64);
            for (i, &v) in words.iter().enumerate() {
                assert_eq!(v, base + i as u32 + u32::from(texel), "round {round}, dword {i}");
            }
        }
    }
}
