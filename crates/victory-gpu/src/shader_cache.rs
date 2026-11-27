//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content and by what the
//! translation depends on ([`build`]), so a changed translator never serves
//! an old translation, while rebuilding the rest of VIctory keeps them.
//! Each translator's entries are in a folder of their own, named by the
//! start of that key: older translators' folders can be deleted whole.
//! Entries go through `victory-pipeline`'s content-addressed cache, which
//! writes them atomically; an entry that does not read back is translated
//! again. A container that does not translate is kept too, with the reason,
//! so it is not tried again on every run.
//!
//! `victory translate --cache` fills the same cache ahead of a run, through
//! [`host_shader`].
//!
//! The entry is our own encoding of [`HostShader`]; this file's text is part
//! of the key, so changing the encoding invalidates every entry.

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use victory_pipeline::{Cache, Converter};
use victory_shader::emit::{HostShader, MeshFallback, MeshLayout, StaticSampler, UserData};
use victory_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in a folder of `dir` from now on: the folder
/// of this translator, `None` if it cannot be opened.
pub fn use_shader_cache(dir: PathBuf) -> Option<PathBuf> {
    let dir = dir.join(&blake3::Hash::from(*build()).to_hex()[..16]);
    match Cache::open(&dir) {
        Ok(cache) => {
            tracing::info!(dir = %dir.display(), "shader cache");
            let _ = CACHE.set(cache);
            Some(dir)
        }
        Err(e) => {
            tracing::warn!(error = %e, "no shader cache");
            None
        }
    }
}

/// Shaders found in the cache and translated since the start.
pub fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// What a translation depends on besides its container: the translator
/// (`victory_shader::SOURCE_HASH`: its sources, manifest, the lock file and
/// the compiler), the entry's encoding (this file's text) and the
/// translation settings (the loop limit, which a diagnostics build can
/// change at run time).
fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        let limit = victory_shader::emit::loop_limit();
        if limit != victory_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::warn!(
                limit,
                "VICTORY_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        // (rx580) wave32 programs run in halves of 64-lane waves on hosts
        // without 32-lane waves: such translations are another build's.
        let halves = victory_shader::emit::wave32_halves_now();
        if halves {
            tracing::info!("shader cache: wave32 programs in halves of 64-lane waves");
        }
        key(victory_shader::SOURCE_HASH, ENCODING, limit ^ u32::from(halves) << 31)
    })
}

/// This file, whose `encode` and `decode` define the entries.
const ENCODING: &[u8] = include_bytes!("shader_cache.rs");

fn key(translator: &str, encoding: &[u8], limit: u32) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(translator.as_bytes());
    h.update(blake3::hash(encoding).as_bytes());
    h.update(&limit.to_le_bytes());
    *h.finalize().as_bytes()
}

/// The translation of a console shader container, from the cache when
/// there is one, and whether it came from there.
pub fn host_shader(container: &[u8]) -> (Result<HostShader, String>, bool) {
    // Writes through views mark their pages: copy-backs compare only those
    // (`crate::shadow::copy_back_marks`).
    let options = victory_shader::emit::Options {
        view_marks: true,
        ..Default::default()
    };
    let translate = |c: &[u8]| victory_shader::emit::translate_with(c, options).map_err(|e| e.to_string());
    match CACHE.get() {
        Some(cache) => cached(cache, build(), container, translate),
        None => (translate(container), false),
    }
}

/// A container's mesh program run as compute, with the vertex shader that
/// draws what it wrote (hosts without mesh shaders, issue #3), from the
/// cache when there is one; entries of their own, apart from
/// [`host_shader`]'s.
pub fn mesh_fallback(container: &[u8]) -> Result<MeshFallback, String> {
    // As `host_shader`: writes through views mark their pages.
    let options = victory_shader::emit::Options {
        view_marks: true,
        ..Default::default()
    };
    let translate = |c: &[u8]| {
        victory_shader::emit::translate_mesh_as_compute_with(c, options).map_err(|e| e.to_string())
    };
    match CACHE.get() {
        Some(cache) => cached_as(cache, build(), container, &MESH_FALLBACK, translate).0,
        None => translate(container),
    }
}

/// A pixel shader translated for `ei_flat=1` (`user_data` read from `t3` via
/// `VICTORY_REC` with `NonUniformResourceIndex`), cached in its own kind.
pub fn flat_pixel(container: &[u8]) -> Result<HostShader, String> {
    let options = victory_shader::emit::Options {
        view_marks: true,
        ..Default::default()
    };
    let translate = |c: &[u8]| {
        victory_shader::emit::translate_flat_pixel_with(c, options).map_err(|e| e.to_string())
    };
    match CACHE.get() {
        Some(cache) => cached_as(cache, build(), container, &FLAT_PIXEL, translate).0,
        None => translate(container),
    }
}

/// How one kind of entry is named and written (a refusal included).
struct Kind<T> {
    id: &'static str,
    encode: fn(&Result<T, String>) -> Vec<u8>,
    decode: fn(&[u8]) -> Option<Result<T, String>>,
}

const SHADER: Kind<HostShader> = Kind {
    id: "shader.dxil",
    encode,
    decode,
};

const MESH_FALLBACK: Kind<MeshFallback> = Kind {
    id: "shader.mesh-fallback",
    encode: encode_fallback,
    decode: decode_fallback,
};

const FLAT_PIXEL: Kind<HostShader> = Kind {
    id: "shader.flat-ps",
    encode,
    decode,
};

/// The cache entry's converter: the build and the container in, the
/// encoded translation (or refusal) out. `ran` tells a miss from a hit.
struct Translate<'k, F, T> {
    translate: F,
    kind: &'k Kind<T>,
    ran: AtomicBool,
}

impl<F: Fn(&[u8]) -> Result<T, String> + Send + Sync, T> Converter for Translate<'_, F, T> {
    fn id(&self) -> &'static str {
        self.kind.id
    }
    fn version(&self) -> u32 {
        // The build fingerprint in the input does the versioning.
        1
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        Ok((self.kind.encode)(&(self.translate)(&input[32..])))
    }
}

fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> (Result<HostShader, String>, bool) {
    cached_as(cache, build, container, &SHADER, translate)
}

fn cached_as<T>(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    kind: &Kind<T>,
    translate: impl Fn(&[u8]) -> Result<T, String> + Send + Sync,
) -> (Result<T, String>, bool) {
    let input = [&build[..], container].concat();
    let converter = Translate {
        translate,
        kind,
        ran: AtomicBool::new(false),
    };
    for _ in 0..2 {
        let path = match cache.get_or_convert(&converter, &input) {
            Ok(path) => path,
            Err(e) => {
                tracing::warn!(error = format!("{e:#}"), "shader cache entry not written");
                break;
            }
        };
        if let Some(shader) = std::fs::read(&path).ok().and_then(|b| (kind.decode)(&b)) {
            let hit = !converter.ran.load(Ordering::Relaxed);
            let (counter, what) = if hit {
                (&HITS, "from the cache")
            } else {
                (&MISSES, "translated and cached")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader {what}");
            return (shader, hit);
        }
        tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    ((converter.translate)(container), false)
}

const MAGIC: &[u8; 4] = b"VSH1";
/// A container that does not translate: the reason follows.
const REFUSED: &[u8; 4] = b"VSHE";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists; a refusal is its
/// reason's text.
fn encode(translation: &Result<HostShader, String>) -> Vec<u8> {
    let s = match translation {
        Ok(s) => s,
        Err(reason) => return [REFUSED.as_slice(), reason.as_bytes()].concat(),
    };
    // Every field by name: a field added to `HostShader` must be added here
    // (and to `decode`).
    let HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        memory,
        memory_writes,
        view_addresses,
        heap,
        heap_writes,
        view_marks,
    } = s;
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|x| x == stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, dxil.len() as u32);
    out.extend(dxil);
    word(&mut out, user_data.len() as u32);
    for u in user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, samplers.len() as u32);
    for sampler in samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, static_samplers.len() as u32);
    for t in static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [root_cbvs, root_srvs, root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(
        &mut out,
        u32::from(*memory)
            | u32::from(*memory_writes) << 1
            | u32::from(*view_addresses) << 2
            | u32::from(*heap) << 3
            | u32::from(*heap_writes) << 4
            | u32::from(*view_marks) << 5,
    );
    out
}

fn decode(bytes: &[u8]) -> Option<Result<HostShader, String>> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    if let Some(reason) = bytes.strip_prefix(REFUSED) {
        return Some(Err(String::from_utf8(reason.to_vec()).ok()?));
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let memory = r.word()?;
    r.0.is_empty().then_some(Ok(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        memory: memory & 1 != 0,
        memory_writes: memory & 2 != 0,
        view_addresses: memory & 4 != 0,
        heap: memory & 8 != 0,
        heap_writes: memory & 16 != 0,
        view_marks: memory & 32 != 0,
    }))
}

const FALLBACK_MAGIC: &[u8; 4] = b"VMF3";
/// A mesh program that does not run as compute: the reason follows.
const FALLBACK_REFUSED: &[u8; 4] = b"VMFE";

/// The compute, fallback vertex, optional direct vertex, optional index
/// compute, optional flat compute, and optional flat vertex shaders as
/// [`encode`]s, length-prefixed (`0` when `None`), then `expanded` and the
/// layout's words; a refusal is its reason's text.
fn encode_fallback(fallback: &Result<MeshFallback, String>) -> Vec<u8> {
    let f = match fallback {
        Ok(f) => f,
        Err(reason) => return [FALLBACK_REFUSED.as_slice(), reason.as_bytes()].concat(),
    };
    let mut out = FALLBACK_MAGIC.to_vec();
    for s in [&f.compute, &f.vertex] {
        let bytes = encode(&Ok(s.clone()));
        out.extend((bytes.len() as u32).to_le_bytes());
        out.extend(bytes);
    }
    for opt in [&f.direct_vs, &f.index_compute, &f.flat_compute, &f.flat_vertex] {
        match opt {
            Some(s) => {
                let bytes = encode(&Ok(s.clone()));
                out.extend((bytes.len() as u32).to_le_bytes());
                out.extend(bytes);
            }
            None => out.extend(0u32.to_le_bytes()),
        }
    }
    let l = &f.layout;
    for v in [
        u32::from(f.expanded),
        l.threads,
        l.max_vertices,
        l.max_primitives,
        l.vertex_dwords,
        l.primitive_dwords,
    ] {
        out.extend(v.to_le_bytes());
    }
    out
}

fn decode_fallback(bytes: &[u8]) -> Option<Result<MeshFallback, String>> {
    if let Some(reason) = bytes.strip_prefix(FALLBACK_REFUSED) {
        return Some(Err(String::from_utf8(reason.to_vec()).ok()?));
    }
    let mut rest = bytes.strip_prefix(FALLBACK_MAGIC)?;
    let mut take = |n: usize| -> Option<&[u8]> {
        let (head, tail) = rest.split_at_checked(n)?;
        rest = tail;
        Some(head)
    };
    let word = |b: &[u8]| -> Option<u32> { Some(u32::from_le_bytes(b.try_into().ok()?)) };
    let n = word(take(4)?)? as usize;
    let compute = decode(take(n)?)?.ok()?;
    let n = word(take(4)?)? as usize;
    let vertex = decode(take(n)?)?.ok()?;
    let n = word(take(4)?)? as usize;
    let direct_vs = if n == 0 {
        None
    } else {
        Some(decode(take(n)?)?.ok()?)
    };
    let n = word(take(4)?)? as usize;
    let index_compute = if n == 0 {
        None
    } else {
        Some(decode(take(n)?)?.ok()?)
    };
    let n = word(take(4)?)? as usize;
    let flat_compute = if n == 0 {
        None
    } else {
        Some(decode(take(n)?)?.ok()?)
    };
    let n = word(take(4)?)? as usize;
    let flat_vertex = if n == 0 {
        None
    } else {
        Some(decode(take(n)?)?.ok()?)
    };
    let mut words = [0u32; 6];
    for w in &mut words {
        *w = word(take(4)?)?;
    }
    let [
        expanded,
        threads,
        max_vertices,
        max_primitives,
        vertex_dwords,
        primitive_dwords,
    ] = words;
    (rest.is_empty() && expanded <= 1).then_some(Ok(MeshFallback {
        compute,
        vertex,
        direct_vs,
        index_compute,
        flat_compute,
        flat_vertex,
        expanded: expanded == 1,
        layout: MeshLayout {
            threads,
            max_vertices,
            max_primitives,
            vertex_dwords,
            primitive_dwords,
        },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![4],
            memory: true,
            memory_writes: true,
            view_addresses: true,
            heap: true,
            heap_writes: true,
            view_marks: true,
        }
    }

    #[test]
    fn mesh_fallback_entries_round_trip_apart_from_translations() {
        let f = MeshFallback {
            compute: HostShader {
                stage: HwStage::Ms,
                ..shader()
            },
            vertex: HostShader {
                stage: HwStage::Vs,
                ..shader()
            },
            direct_vs: Some(HostShader {
                stage: HwStage::Vs,
                ..shader()
            }),
            index_compute: Some(HostShader {
                stage: HwStage::Ms,
                ..shader()
            }),
            flat_compute: Some(HostShader {
                stage: HwStage::Ms,
                ..shader()
            }),
            flat_vertex: Some(HostShader {
                stage: HwStage::Vs,
                ..shader()
            }),
            expanded: true,
            layout: MeshLayout {
                threads: 128,
                max_vertices: 64,
                max_primitives: 126,
                vertex_dwords: 12,
                primitive_dwords: 4,
            },
        };
        let bytes = encode_fallback(&Ok(f.clone()));
        assert_eq!(decode_fallback(&bytes), Some(Ok(f.clone())));
        let f_none = MeshFallback {
            direct_vs: None,
            index_compute: None,
            flat_compute: None,
            flat_vertex: None,
            ..f.clone()
        };
        let bytes_none = encode_fallback(&Ok(f_none.clone()));
        assert_eq!(decode_fallback(&bytes_none), Some(Ok(f_none)));
        assert_eq!(decode_fallback(&bytes[..bytes.len() - 1]), None);
        let refused = encode_fallback(&Err("no".into()));
        assert_eq!(decode_fallback(&refused), Some(Err("no".into())));
        // Neither kind reads the other's entries.
        assert_eq!(decode(&bytes), None);
        assert_eq!(decode_fallback(&encode(&Ok(shader()))), None);
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(shader()), false)
        );
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(shader()), true)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(
            cached(&cache, &[8; 32], container, translate).0,
            Ok(shader())
        );
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH1 broken").unwrap();
        }
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(shader()), false)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(shader()), true)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Refusals are stored with their reason, and not tried again.
        let fails = AtomicU64::new(0);
        let fail = |_: &[u8]| {
            fails.fetch_add(1, Ordering::Relaxed);
            Err::<HostShader, _>("unsupported".to_owned())
        };
        let refused = (Err("unsupported".to_owned()), false);
        assert_eq!(cached(&cache, &build, b"other", fail), refused);
        assert_eq!(cached(&cache, &build, b"other", fail), (refused.0, true));
        assert_eq!(fails.load(Ordering::Relaxed), 1);
    }

    /// The key's parts: a change to any of them (the translator's sources,
    /// this file's encoding, the loop limit) makes another key, so no entry
    /// written before it is read.
    #[test]
    fn the_key_covers_translator_encoding_and_settings() {
        let k = key("0123456789abcdef", b"encoding", 1 << 20);
        assert_eq!(k, key("0123456789abcdef", b"encoding", 1 << 20));
        assert_ne!(k, key("0123456789abcdee", b"encoding", 1 << 20));
        assert_ne!(k, key("0123456789abcdef", b"encoding.", 1 << 20));
        assert_ne!(k, key("0123456789abcdef", b"encoding", 1 << 19));
        assert_eq!(
            *build(),
            key(
                victory_shader::SOURCE_HASH,
                ENCODING,
                victory_shader::emit::loop_limit()
            )
        );
        // The encoding part is this file as built.
        assert!(
            std::str::from_utf8(ENCODING)
                .unwrap()
                .contains("fn encode(translation: &Result<HostShader, String>)")
        );
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&Ok(shader()));
        assert_eq!(decode(&bytes), Some(Ok(shader())));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);
        let refusal = Err("GFX10 code at 0x10: x is not supported".to_owned());
        assert_eq!(decode(&encode(&refusal)), Some(refusal));
        assert_eq!(decode(&[b"VSHE".as_slice(), &[0xff]].concat()), None);
    }
}
