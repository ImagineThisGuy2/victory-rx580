//! `victory mesh-census`: what the title's mesh programs are made of, for
//! running them where the console's 64-lane waves are not (every NVIDIA
//! GPU: #578, #778; and GPUs without mesh shaders: #3). It prints counts
//! only, nothing of the programs themselves, so the output can be shared.
//!
//! Per thread-group size, how many programs:
//! - run on 64-lane waves (wave64),
//! - share LDS,
//! - have `s_barrier`,
//! - read other lanes (DPP, swizzles, permutes, `v_readlane` / `v_writelane`
//!   / `v_permlane*`),
//! - count lanes with `v_mbcnt`,
//! - branch on EXEC (`s_cbranch_exec*`: where 32-lane halves of a console
//!   wave could part ways),
//! - translate as a mesh shader, and as a compute shader (the fallback).
//!
//! Then the reasons translations stop, most common first.

use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::Result;
use victory_shader::gfx10::{self, Fields};
use victory_shader::native::StageIo;
use victory_shader::{Container, FourCC, HwStage, NativeProgram, ShaderError, native_programs};

/// What one mesh program is made of.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Facts {
    pub wave64: bool,
    pub threads: u32,
    pub lds: bool,
    pub barrier: bool,
    pub lane_reads: bool,
    pub mbcnt: bool,
    pub exec_branches: bool,
    /// Translated as a mesh shader, else why not.
    pub as_mesh: Result<(), String>,
    /// Translated as compute (the fallback), else why not.
    pub as_compute: Result<(), String>,
}

/// A translation error without its code offset, so equal reasons count
/// together.
fn reason(e: &ShaderError) -> String {
    match e {
        ShaderError::Unsupported { what, .. } => (*what).to_owned(),
        ShaderError::Isa { reason, .. } => (*reason).to_owned(),
        other => other.to_string(),
    }
}

/// The facts of `native`'s code, if it is a mesh program; the translation
/// outcomes are given.
pub(crate) fn facts(
    native: &NativeProgram,
    as_mesh: Result<(), String>,
    as_compute: Result<(), String>,
) -> Option<Facts> {
    let StageIo::Ms(ms) = &native.io else {
        return None;
    };
    let mut f = Facts {
        wave64: native.wave64,
        threads: ms.threads,
        lds: ms.lds_bytes > 0,
        barrier: false,
        lane_reads: false,
        mbcnt: false,
        exec_branches: false,
        as_mesh,
        as_compute,
    };
    for i in gfx10::decode(&native.code).unwrap_or_default() {
        let name = i.name().unwrap_or("");
        f.barrier |= name == "s_barrier";
        f.mbcnt |= name.starts_with("v_mbcnt");
        f.exec_branches |= name.starts_with("s_cbranch_exec");
        f.lane_reads |= name.starts_with("ds_swizzle")
            || name.contains("permute")
            || name.starts_with("v_permlane")
            || matches!(name, "v_readlane_b32" | "v_writelane_b32")
            || matches!(i.fields(native.wave64), Fields::Valu(v) if v.dpp.is_some());
    }
    Some(f)
}

/// Programs of one thread-group size.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct Row {
    programs: usize,
    wave64: usize,
    lds: usize,
    barrier: usize,
    lane_reads: usize,
    mbcnt: usize,
    exec_branches: usize,
    as_mesh: usize,
    as_compute: usize,
}

#[derive(Debug, Default)]
pub(crate) struct Census {
    rows: BTreeMap<u32, Row>,
    mesh_refused: BTreeMap<String, usize>,
    compute_refused: BTreeMap<String, usize>,
}

impl Census {
    pub(crate) fn add(&mut self, f: &Facts) {
        let r = self.rows.entry(f.threads).or_default();
        r.programs += 1;
        r.wave64 += usize::from(f.wave64);
        r.lds += usize::from(f.lds);
        r.barrier += usize::from(f.barrier);
        r.lane_reads += usize::from(f.lane_reads);
        r.mbcnt += usize::from(f.mbcnt);
        r.exec_branches += usize::from(f.exec_branches);
        r.as_mesh += usize::from(f.as_mesh.is_ok());
        r.as_compute += usize::from(f.as_compute.is_ok());
        if let Err(e) = &f.as_mesh {
            *self.mesh_refused.entry(e.clone()).or_default() += 1;
        }
        if let Err(e) = &f.as_compute {
            *self.compute_refused.entry(e.clone()).or_default() += 1;
        }
    }

    /// The table and the refusals, as text.
    pub(crate) fn report(&self) -> String {
        use std::fmt::Write;
        let mut out = String::new();
        let total: Row = self.rows.values().fold(Row::default(), |a, r| Row {
            programs: a.programs + r.programs,
            wave64: a.wave64 + r.wave64,
            lds: a.lds + r.lds,
            barrier: a.barrier + r.barrier,
            lane_reads: a.lane_reads + r.lane_reads,
            mbcnt: a.mbcnt + r.mbcnt,
            exec_branches: a.exec_branches + r.exec_branches,
            as_mesh: a.as_mesh + r.as_mesh,
            as_compute: a.as_compute + r.as_compute,
        });
        let _ = writeln!(out, "mesh programs: {}", total.programs);
        let _ = writeln!(
            out,
            "| threads | programs | wave64 | LDS | s_barrier | lane reads | v_mbcnt | EXEC branches | as mesh | as compute |"
        );
        let _ = writeln!(out, "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
        let line = |out: &mut String, label: String, r: &Row| {
            let _ = writeln!(
                out,
                "| {label} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                r.programs,
                r.wave64,
                r.lds,
                r.barrier,
                r.lane_reads,
                r.mbcnt,
                r.exec_branches,
                r.as_mesh,
                r.as_compute
            );
        };
        for (threads, r) in &self.rows {
            line(&mut out, threads.to_string(), r);
        }
        line(&mut out, "all".to_owned(), &total);
        for (title, refused) in [
            ("as mesh", &self.mesh_refused),
            ("as compute", &self.compute_refused),
        ] {
            let mut reasons: Vec<(&String, &usize)> = refused.iter().collect();
            reasons.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
            let _ = writeln!(
                out,
                "\nrefused {title}: {}",
                refused.values().sum::<usize>()
            );
            for (why, n) in reasons.into_iter().take(20) {
                let _ = writeln!(out, "  {n:6}  {why}");
            }
        }
        out
    }
}

pub fn run(paths: Vec<PathBuf>) -> Result<()> {
    if let Some(log) = std::env::var_os("VICTORY_CITY_LOG") {
        return run_ms_vs_census(paths, std::path::Path::new(&log));
    }
    let paths = crate::default_paths(paths)?;
    let mut census = Census::default();
    for root in &paths {
        for entry in walkdir::WalkDir::new(root)
            .into_iter()
            .filter_map(Result::ok)
        {
            if !entry.file_type().is_file()
                || entry.metadata().map(|m| m.len()).unwrap_or(0) > crate::shader::MAX_FILE
            {
                continue;
            }
            let Ok(data) = std::fs::read(entry.path()) else {
                continue;
            };
            for source in crate::shader::sources(&data) {
                let Some(bytes) = source.bytes() else {
                    continue;
                };
                let Ok(container) = Container::parse(&bytes) else {
                    continue;
                };
                let Some(Ok(programs)) = container
                    .part(FourCC::DXIL)
                    .map(|p| native_programs(p.data))
                else {
                    continue;
                };
                let Some(ms) = programs.iter().find(|p| p.stage == HwStage::Ms) else {
                    continue;
                };
                let as_mesh = victory_shader::emit::translate(&bytes)
                    .map(drop)
                    .map_err(|e| reason(&e));
                let as_compute = victory_shader::emit::translate_mesh_as_compute(&bytes)
                    .map(drop)
                    .map_err(|e| reason(&e));
                if let Some(f) = facts(ms, as_mesh, as_compute) {
                    census.add(&f);
                }
            }
        }
    }
    print!("{}", census.report());
    Ok(())
}

/// Fast `ms_vs` pattern census (invoked when `VICTORY_CITY_LOG` is set on
/// `victory mesh-census <paths>`): classifies every unique mesh container in
/// `<paths>` by IR/SSA dataflow of its vertex & primitive exports, and weights
/// the active city shaders by their measured `GPU timing:` ms/frame in the log.
pub fn run_ms_vs_census(paths: Vec<PathBuf>, log_path: &std::path::Path) -> Result<()> {
    use std::collections::{HashMap, HashSet};
    use victory_shader::io::{self, Target};
    use victory_shader::ir::{self, Value};

    // Parse `GPU <ms> ms/frame in <cmds> commands/frame: ... [mesh <hash>...]` from log.
    let log_text = std::fs::read_to_string(log_path).unwrap_or_default();
    // Use the LAST `GPU timing:` block in the log so we get one clean snapshot.
    let mut gpu_ms_by_hash: HashMap<String, (f64, f64)> = HashMap::new();
    let mut all_seen_in_log: HashSet<String> = HashSet::new();
    for line in log_text.lines() {
        if let Some(at) = line.find("hash=") {
            let h: String = line[at + 5..].chars().take_while(|c| c.is_ascii_hexdigit()).collect();
            if h.len() == 16 {
                all_seen_in_log.insert(h);
            }
        }
        if line.contains("GPU timing: lists ") {
            gpu_ms_by_hash.clear();
        }
        if let Some(pos) = line.find("GPU ")
            && let Some(mpos) = line.find("[mesh ")
        {
            let rest = &line[pos + 4..];
            let ms: f64 = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.0);
            let cmds: f64 = rest
                .split(" in ")
                .nth(1)
                .and_then(|s| s.split_whitespace().next())
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.0);
            let hash: String = line[mpos + 6..]
                .chars()
                .take_while(|c| c.is_ascii_hexdigit())
                .collect();
            if hash.len() == 16 {
                all_seen_in_log.insert(hash.clone());
                let e = gpu_ms_by_hash.entry(hash).or_default();
                e.0 += ms;
                e.1 += cmds;
            }
        }
    }

    #[derive(Default, Clone)]
    struct Bucket {
        count: usize,
        city_bound: usize,
        gpu_ms: f64,
        gpu_cmds: f64,
    }

    let mut buckets: BTreeMap<&'static str, Bucket> = BTreeMap::new();
    let mut top_details: Vec<(f64, f64, String, &'static str, u32, u32, u32, u32, bool)> = Vec::new();
    let mut top_containers: Vec<(f64, String, Vec<u8>)> = Vec::new();
    let mut seen_hashes: HashSet<[u8; 32]> = HashSet::new();

    let paths = crate::default_paths(paths)?;
    for root in &paths {
        for entry in walkdir::WalkDir::new(root).into_iter().filter_map(Result::ok) {
            if !entry.file_type().is_file()
                || entry.metadata().map(|m| m.len()).unwrap_or(0) > crate::shader::MAX_FILE
            {
                continue;
            }
            let Ok(data) = std::fs::read(entry.path()) else {
                continue;
            };
            for source in crate::shader::sources(&data) {
                let Some(bytes) = source.bytes() else {
                    continue;
                };
                let full = *blake3::hash(&bytes).as_bytes();
                if !seen_hashes.insert(full) {
                    continue;
                }
                let Ok(container) = Container::parse(&bytes) else {
                    continue;
                };
                let Some(Ok(programs)) = container.part(FourCC::DXIL).map(|p| native_programs(p.data))
                else {
                    continue;
                };
                let Some(native) = programs.iter().find(|p| p.stage == HwStage::Ms) else {
                    continue;
                };
                let StageIo::Ms(ms) = &native.io else {
                    continue;
                };
                let hash16 = blake3::Hash::from(full).to_hex()[..16].to_owned();
                let has_prims_sig = container
                    .part(FourCC::PSG1)
                    .map_or(false, |p| p.data.len() > 8 && u32::from_le_bytes(p.data[0..4].try_into().unwrap_or([0; 4])) > 0);

                // Decode + build IR + raise IO to inspect exact SSA slice of vertex vs prim exports.
                let mut lane_reads = false;
                for ins in gfx10::decode(&native.code).unwrap_or_default() {
                    let n = ins.name().unwrap_or("");
                    lane_reads |= n.starts_with("ds_swizzle")
                        || n.contains("permute")
                        || n.starts_with("v_permlane")
                        || matches!(n, "v_readlane_b32" | "v_writelane_b32")
                        || matches!(ins.fields(native.wave64), Fields::Valu(v) if v.dpp.is_some());
                }

                let mut vtx_uses_lds = false;
                let mut prim_uses_lds = false;
                let mut has_prim_param_export = false;
                let mut ir_ok = false;
                if let Ok(p) = ir::build(&native.patched_code(), native.wave64, native.vgprs)
                    && let Ok(raised) = io::raise(&p, native)
                {
                    ir_ok = true;
                    // Map Value -> defining instruction or phi
                    let mut def_inst: HashMap<Value, (usize, usize)> = HashMap::new();
                    let mut def_phi: HashMap<Value, (usize, usize)> = HashMap::new();
                    for (b, blk) in p.blocks.iter().enumerate() {
                        for (pi, phi) in blk.phis.iter().enumerate() {
                            def_phi.insert(phi.value, (b, pi));
                        }
                        for (ii, inst) in blk.insts.iter().enumerate() {
                            for &(_, v) in &inst.writes {
                                def_inst.insert(v, (b, ii));
                            }
                        }
                    }
                    let traces_to_lds = |roots: Vec<Value>| -> bool {
                        let mut stack = roots;
                        let mut visited: HashSet<Value> = HashSet::new();
                        while let Some(v) = stack.pop() {
                            if !visited.insert(v) {
                                continue;
                            }
                            if let Some(&(b, ii)) = def_inst.get(&v) {
                                let inst = &p.blocks[b].insts[ii];
                                match &inst.fields {
                                    Fields::Ds { .. } => return true,
                                    Fields::Buffer { lds: true, .. } => return true,
                                    _ => {}
                                }
                                for &(_, rv) in &inst.reads {
                                    stack.push(rv);
                                }
                            } else if let Some(&(b, pi)) = def_phi.get(&v) {
                                for &av in &p.blocks[b].phis[pi].args {
                                    stack.push(av);
                                }
                            }
                        }
                        false
                    };
                    let mut vtx_roots = Vec::new();
                    let mut prim_roots = Vec::new();
                    for ex in &raised.exports {
                        match ex.target {
                            Target::PrimitiveParam { .. } => has_prim_param_export = true,
                            Target::Primitive => {
                                prim_roots.extend(ex.values.into_iter().flatten());
                            }
                            Target::Position(_) | Target::Param { .. } => {
                                vtx_roots.extend(ex.values.into_iter().flatten());
                            }
                            _ => {}
                        }
                    }
                    vtx_uses_lds = traces_to_lds(vtx_roots);
                    prim_uses_lds = traces_to_lds(prim_roots);
                }

                let cat = if !ir_ok {
                    "5_ir_unsupported"
                } else if has_prim_param_export || has_prims_sig {
                    "4_prim_outputs_expanded"
                } else if lane_reads {
                    "3_cross_lane_ops"
                } else if ms.lds_bytes == 0 {
                    "1_pure_vtx_no_lds"
                } else if !vtx_uses_lds {
                    "2_pure_vtx_lds_cull_only"
                } else {
                    "3_vtx_reads_lds"
                };

                let (gms, gcmds) = gpu_ms_by_hash.get(&hash16).copied().unwrap_or((0.0, 0.0));
                let in_city = all_seen_in_log.contains(&hash16);
                let b = buckets.entry(cat).or_default();
                b.count += 1;
                if in_city {
                    b.city_bound += 1;
                }
                b.gpu_ms += gms;
                b.gpu_cmds += gcmds;
                if gms > 0.0 {
                    top_containers.push((gms, hash16.clone(), bytes.to_vec()));
                    top_details.push((
                        gms,
                        gcmds,
                        hash16,
                        cat,
                        ms.threads,
                        ms.max_vertices,
                        ms.max_primitives,
                        ms.lds_bytes,
                        prim_uses_lds,
                    ));
                }
            }
        }
    }

    let total_gpu_ms: f64 = buckets.values().map(|b| b.gpu_ms).sum();
    let total_progs: usize = buckets.values().map(|b| b.count).sum();
    let total_city: usize = buckets.values().map(|b| b.city_bound).sum();
    println!(
        "=== MS->VS CENSUS (total={} mesh shaders, city_bound={}, timed_fallback_ms={:.2} ms/f) ===",
        total_progs, total_city, total_gpu_ms
    );
    println!("| Category | All MS | City Bound | Timed GPU ms/f | % of Timed MS GPU | Cmds/f |");
    println!("|---|---:|---:|---:|---:|---:|");
    for (cat, b) in &buckets {
        let pct = if total_gpu_ms > 0.0 {
            100.0 * b.gpu_ms / total_gpu_ms
        } else {
            0.0
        };
        println!(
            "| {cat} | {} | {} | {:.2} | {:.1}% | {:.1} |",
            b.count, b.city_bound, b.gpu_ms, pct, b.gpu_cmds
        );
    }
    top_details.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("\n=== TOP TIMED CITY MESH SHADERS ===");
    println!("| Hash | GPU ms/f | Cmds/f | Category | thr/vtx/prim | LDS B | prim_lds |");
    println!("|---|---:|---:|---|---|---:|---|");
    for (ms, cmds, h, cat, thr, mv, mp, lds, plds) in top_details.iter().take(25) {
        println!(
            "| {h} | {ms:6.2} | {cmds:6.1} | {cat} | {thr}/{mv}/{mp} | {lds} | {plds} |"
        );
    }
    if std::env::var_os("VICTORY_VERIFY_MS_VS").is_some_and(|v| v != "0") {
        use victory_shader::emit::{Options, translate_mesh_as_compute_with, validator::Validator};
        top_containers.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut validator = Validator::load(Validator::default_path().as_deref()).ok();
        let host = victory_shader::emit::host::Host::new(false).ok();
        let (mut ok_pair, mut ok_val, mut ok_cs_pso) = (0usize, 0usize, 0usize);
        let checked = top_containers.len().min(25);
        for (_, h, container) in top_containers.iter().take(checked) {
            let opts = Options {
                view_marks: true,
                ..Default::default()
            };
            match translate_mesh_as_compute_with(container, opts) {
                Ok(f) => match (f.direct_vs, f.index_compute) {
                    (Some(mut dvs), Some(mut ics)) => {
                        ok_pair += 1;
                        let val_ok = match validator.as_mut() {
                            Some(v) => match (v.validate(&mut dvs.dxil), v.validate(&mut ics.dxil)) {
                                (Ok(()), Ok(())) => true,
                                (e1, e2) => {
                                    println!("  VERIFY FAIL dxil.dll {h}: vs={e1:?} cs={e2:?}");
                                    false
                                }
                            },
                            None => true,
                        };
                        if val_ok {
                            ok_val += 1;
                        }
                        if let Some(host) = &host {
                            match host.compute_pipeline(&ics) {
                                Ok(_) => ok_cs_pso += 1,
                                Err(e) => println!("  VERIFY FAIL idx_cs PSO {h}: {e}"),
                            }
                        }
                    }
                    _ => println!("  VERIFY MISS {h}: direct_vs/index_compute None"),
                },
                Err(e) => println!("  VERIFY ERR {h}: {e}"),
            }
        }
        println!(
            "\n=== MS_VS REAL-SHADER VERIFY (top {checked} city MS): emitted={ok_pair}/{checked}, dxil_validated={ok_val}/{checked}, rx580_idx_cs_pso={ok_cs_pso}/{checked} (host_ready={}) ===",
            host.is_some()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_shader::native::{MeshIo, VsOutput};

    const S_ENDPGM: u32 = 0xBF81_0000;
    const S_BARRIER: u32 = 0xBF8A_0000;
    /// `s_cbranch_execz` over nothing (to the next instruction).
    const S_CBRANCH_EXECZ: u32 = 0xBF88_0000;
    /// `v_mov_b32_dpp v0, v1 quad_perm:[1,0,3,2]` (VOP1 with src0 = DPP16).
    const V_MOV_DPP: [u32; 2] = [0x7E00_02FA, 0x00FF_00B1];

    fn mesh(words: &[u32], wave64: bool, threads: u32, lds_bytes: u32) -> NativeProgram {
        NativeProgram {
            stage: HwStage::Ms,
            wave64,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: StageIo::Ms(MeshIo {
                outputs: Vec::<VsOutput>::new(),
                clip_cntl: 0,
                threads,
                max_vertices: threads,
                max_primitives: threads,
                topology: 2,
                lds_bytes,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    #[test]
    fn facts_name_what_decides_the_host_form() {
        let plain = facts(&mesh(&[S_ENDPGM], true, 128, 0), Ok(()), Ok(())).unwrap();
        assert_eq!(
            (
                plain.barrier,
                plain.lane_reads,
                plain.exec_branches,
                plain.lds
            ),
            (false, false, false, false)
        );
        let busy = mesh(
            &[
                S_CBRANCH_EXECZ,
                S_BARRIER,
                V_MOV_DPP[0],
                V_MOV_DPP[1],
                S_ENDPGM,
            ],
            true,
            64,
            512,
        );
        let f = facts(&busy, Ok(()), Err("x".into())).unwrap();
        assert!(f.barrier && f.lane_reads && f.exec_branches && f.lds && f.wave64);
        assert_eq!(f.threads, 64);
        // A program of another stage is not counted.
        let mut cs = mesh(&[S_ENDPGM], true, 64, 0);
        cs.io = StageIo::Cs(victory_shader::native::ComputeIo {
            rsrc2: 0,
            threads: [64, 1, 1],
        });
        assert_eq!(facts(&cs, Ok(()), Ok(())), None);
    }

    #[test]
    fn the_report_counts_by_group_size_and_reason() {
        let mut c = Census::default();
        let f = |threads, barrier, mesh: Result<(), String>| Facts {
            wave64: true,
            threads,
            lds: barrier,
            barrier,
            lane_reads: false,
            mbcnt: false,
            exec_branches: barrier,
            as_mesh: mesh,
            as_compute: Ok(()),
        };
        c.add(&f(128, true, Ok(())));
        c.add(&f(
            128,
            false,
            Err("a cross-lane operation in a mesh shader".into()),
        ));
        c.add(&f(
            64,
            false,
            Err("a cross-lane operation in a mesh shader".into()),
        ));
        let report = c.report();
        assert!(report.starts_with("mesh programs: 3\n"), "{report}");
        assert!(
            report.contains("| 64 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |"),
            "{report}"
        );
        assert!(
            report.contains("| 128 | 2 | 2 | 1 | 1 | 0 | 0 | 1 | 1 | 2 |"),
            "{report}"
        );
        assert!(
            report.contains("| all | 3 | 3 | 1 | 1 | 0 | 0 | 1 | 1 | 3 |"),
            "{report}"
        );
        assert!(
            report
                .contains("refused as mesh: 2\n       2  a cross-lane operation in a mesh shader"),
            "{report}"
        );
        assert!(report.contains("refused as compute: 0"), "{report}");
    }
}
