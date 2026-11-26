//! Applying an external title profile for `VICTORY_FSR` (ported from
//! `ka1qux cea1b44d`, extended so Series S can patch render scale without
//! requiring a `picker` pattern).
//!
//! Nothing about a title is built into this program. The user supplies a
//! profile (`VICTORY_FSR_PROFILE`, `[paths].fsr_profile`, `<exe dir>/fsr_profile.txt`,
//! or `%LOCALAPPDATA%/RpfViewer/boot/fsr_profile.txt`) with byte patterns that
//! must each match **exactly once** in executable sections; patches are written
//! to the prepared copy in memory only.

use anyhow::{Context, Result, bail, ensure};
use victory_loader::PreparedImage;

/// The upscaler kind the picker answers: AMD FidelityFX.
const FIDELITYFX: u32 = 7;
const EXECUTE: u32 = 0x2000_0000;

/// A parsed profile.
#[derive(Debug, Default, PartialEq)]
pub struct Profile {
    pub build: Option<String>,
    picker: Option<Vec<Option<u8>>>,
    scale: Option<ScalePlace>,
}

#[derive(Debug, PartialEq)]
struct ScalePlace {
    pattern: Vec<Option<u8>>,
    loads: Vec<usize>,
    slot: usize,
    edits: Vec<(usize, Vec<Edit>)>,
}

/// A byte of an edit: given, or the preset's quality mode.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Edit {
    Byte(u8),
    Mode,
}

fn number(text: &str) -> Result<usize> {
    let text = text.trim();
    match text.strip_prefix("0x") {
        Some(hex) => usize::from_str_radix(hex, 16),
        None => text.parse(),
    }
    .with_context(|| format!("not a number: {text}"))
}

/// A pattern of hex bytes and `??` (any byte), separated by spaces.
pub fn parse_pattern(text: &str) -> Result<Vec<Option<u8>>> {
    let pattern = text
        .split_whitespace()
        .map(|b| {
            if b == "??" {
                Ok(None)
            } else {
                u8::from_str_radix(b, 16)
                    .map(Some)
                    .with_context(|| format!("not a hex byte or ??: {b}"))
            }
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        pattern.iter().any(Option::is_some),
        "a pattern needs at least one fixed byte"
    );
    Ok(pattern)
}

/// `<offset> <byte>...`: bytes written at `offset` of the scale function,
/// each a hex byte or `{mode}` (the preset's `FFX_UPSCALE_QUALITY_MODE`: 1,
/// 2 or 3), for code that records which mode the title renders in.
fn parse_edit(text: &str) -> Result<(usize, Vec<Edit>)> {
    let mut words = text.split_whitespace();
    let at = number(words.next().context("scale.edit needs an offset")?)?;
    let bytes = words
        .map(|w| {
            if w == "{mode}" {
                Ok(Edit::Mode)
            } else {
                u8::from_str_radix(w, 16)
                    .map(Edit::Byte)
                    .with_context(|| format!("not a hex byte or {{mode}}: {w}"))
            }
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(!bytes.is_empty(), "scale.edit needs bytes");
    Ok((at, bytes))
}

impl Profile {
    pub fn parse(text: &str) -> Result<Self> {
        let mut build = None;
        let (mut picker, mut scale) = (None, None);
        let (mut loads, mut slot) = (None, None);
        let mut edits = Vec::new();
        for (n, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let at = || format!("profile line {}", n + 1);
            let (key, value) = line
                .split_once('=')
                .with_context(|| format!("{}: expected key = value", at()))?;
            let value = value.trim();
            match key.trim() {
                "build" => {
                    ensure!(
                        value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit()),
                        "{}: build is 64 hex digits",
                        at()
                    );
                    build = Some(value.to_ascii_lowercase());
                }
                "picker" => picker = Some(parse_pattern(value).with_context(at)?),
                "scale" => scale = Some(parse_pattern(value).with_context(at)?),
                "scale.loads" => {
                    loads = Some(
                        value
                            .split_whitespace()
                            .map(number)
                            .collect::<Result<Vec<_>>>()
                            .with_context(at)?,
                    );
                }
                "scale.slot" => slot = Some(number(value).with_context(at)?),
                "scale.edit" => edits.push(parse_edit(value).with_context(at)?),
                other => bail!("{}: unknown key {other}", at()),
            }
        }
        ensure!(
            scale.is_some() || edits.is_empty(),
            "scale.edit needs the scale pattern"
        );
        let scale = match (scale, loads, slot) {
            (None, None, None) => None,
            (Some(pattern), Some(loads), Some(slot)) => {
                ensure!(!loads.is_empty(), "scale.loads names no load");
                ensure!(
                    slot + 4 <= pattern.len() && loads.iter().all(|l| l + 8 <= pattern.len()),
                    "scale.loads and scale.slot must lie inside the scale pattern"
                );
                for (at, bytes) in &edits {
                    ensure!(
                        pattern
                            .get(*at..*at + bytes.len())
                            .is_some_and(|window| window.iter().all(Option::is_some)),
                        "scale.edit at {at:#x} must lie on fixed bytes of the scale pattern"
                    );
                }
                Some(ScalePlace {
                    pattern,
                    loads,
                    slot,
                    edits,
                })
            }
            _ => bail!("scale, scale.loads and scale.slot go together"),
        };
        if let Some(p) = &picker {
            ensure!(
                p.len() >= 6,
                "the picker pattern is shorter than its 6-byte replacement"
            );
        }
        ensure!(
            picker.is_some() || scale.is_some(),
            "a profile needs a picker or scale pattern"
        );
        Ok(Self {
            build,
            picker,
            scale,
        })
    }
}

struct Patch {
    what: String,
    rva: u32,
    at: usize,
    bytes: Vec<u8>,
}

#[derive(Debug, PartialEq)]
pub enum Outcome {
    Applied { picker: bool, scale: bool },
    Skipped(String),
}

/// Applies the profile's `scale` patch (if present) and `picker` patch (when
/// `need_picker` is true). Nothing is written unless every required pattern
/// matches exactly once.
pub fn apply(
    image: &mut PreparedImage,
    profile: &Profile,
    scale: f32,
    mode: u32,
    need_picker: bool,
) -> Outcome {
    if let Some(build) = &profile.build
        && *build != image.original_hash.to_hex().as_str()
    {
        return Outcome::Skipped("the profile is for another build of the title".into());
    }
    let sections: Vec<(u32, usize, usize)> = image
        .info
        .sections
        .iter()
        .filter(|s| s.characteristics & EXECUTE != 0)
        .map(|s| {
            let len = match s.virtual_size {
                0 => s.file_size,
                vs => vs.min(s.file_size),
            };
            (s.rva, s.file_offset as usize, len as usize)
        })
        .collect();
    let mut patched_scale = false;
    let mut patched_picker = false;
    let plan = (|| -> Result<Vec<Patch>> {
        let mut patches = Vec::new();
        if let Some(place) = &profile.scale {
            let (rva, at) = find_once(&image.bytes, &sections, &place.pattern, "the render scale")?;
            let mut bytes = image.bytes[at..at + place.pattern.len()].to_vec();
            ensure!(
                patch_scale(&mut bytes, &place.loads, place.slot, scale),
                "the render scale at {rva:#x} is not the code the profile describes"
            );
            for (at, edit) in &place.edits {
                for (i, byte) in edit.iter().enumerate() {
                    bytes[at + i] = match byte {
                        Edit::Byte(b) => *b,
                        Edit::Mode => u8::try_from(mode).context("the quality mode is a byte")?,
                    };
                }
            }
            patches.push(Patch {
                what: format!("render scale {scale}"),
                rva,
                at,
                bytes,
            });
            patched_scale = true;
        }
        if need_picker {
            let picker = profile.picker.as_ref().context("no picker pattern in profile")?;
            let (rva, at) = find_once(&image.bytes, &sections, picker, "the upscaler picker")?;
            patches.push(Patch {
                what: format!("upscaler picker (answers {FIDELITYFX})"),
                rva,
                at,
                bytes: picker_stub(FIDELITYFX).to_vec(),
            });
            patched_picker = true;
        }
        ensure!(!patches.is_empty(), "profile has nothing to patch for this console mode");
        Ok(patches)
    })();
    let patches = match plan {
        Ok(patches) => patches,
        Err(why) => return Outcome::Skipped(format!("{why:#}")),
    };
    for p in patches {
        image.bytes[p.at..p.at + p.bytes.len()].copy_from_slice(&p.bytes);
        println!("patch          {:#x}: {}", p.rva, p.what);
    }
    Outcome::Applied {
        picker: patched_picker,
        scale: patched_scale,
    }
}

fn find_once(
    bytes: &[u8],
    sections: &[(u32, usize, usize)],
    pattern: &[Option<u8>],
    what: &str,
) -> Result<(u32, usize)> {
    let mut found = Vec::new();
    for &(rva, offset, len) in sections {
        let Some(code) = offset.checked_add(len).and_then(|end| bytes.get(offset..end)) else {
            bail!("cannot scan an executable section for {what}");
        };
        found.extend(
            matches(code, pattern)
                .into_iter()
                .map(|m| (rva + m as u32, offset + m)),
        );
    }
    match found[..] {
        [one] => Ok(one),
        [] => bail!("{what}: its code is not in this build of the title"),
        _ => bail!(
            "{what}: its pattern matches {} places in this build",
            found.len()
        ),
    }
}

fn matches(code: &[u8], pattern: &[Option<u8>]) -> Vec<usize> {
    let (anchor_at, anchor) = longest_fixed_run(pattern);
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(hit) = find_bytes(&code[from..], &anchor) {
        let hit = from + hit;
        from = hit + 1;
        let Some(start) = hit.checked_sub(anchor_at) else {
            continue;
        };
        let fits = code.get(start..start + pattern.len()).is_some_and(|window| {
            window
                .iter()
                .zip(pattern)
                .all(|(b, p)| p.is_none_or(|p| p == *b))
        });
        if fits {
            out.push(start);
        }
    }
    out
}

fn find_bytes(hay: &[u8], needle: &[u8]) -> Option<usize> {
    let (&first, rest) = needle.split_first()?;
    let mut at = 0;
    while let Some(i) = hay.get(at..)?.iter().position(|&b| b == first) {
        let start = at + i;
        if hay.get(start + 1..start + needle.len()) == Some(rest) {
            return Some(start);
        }
        at = start + 1;
    }
    None
}

fn longest_fixed_run(pattern: &[Option<u8>]) -> (usize, Vec<u8>) {
    let (mut best, mut start) = ((0, 0), 0);
    for (i, p) in pattern.iter().enumerate() {
        if p.is_none() {
            start = i + 1;
        } else if i + 1 - start > best.1 {
            best = (start, i + 1 - start);
        }
    }
    let run = pattern[best.0..best.0 + best.1].iter().flatten().copied();
    (best.0, run.collect())
}

fn picker_stub(kind: u32) -> [u8; 6] {
    let mut stub = [0xB8, 0, 0, 0, 0, 0xC3];
    stub[1..5].copy_from_slice(&kind.to_le_bytes());
    stub
}

fn patch_scale(code: &mut [u8], loads: &[usize], slot: usize, scale: f32) -> bool {
    const VMOVSS_RIP: [u8; 3] = [0xC5, 0xFA, 0x10];
    let load_ok = |l: usize| {
        code.get(l..l + 8)
            .is_some_and(|i| i[..3] == VMOVSS_RIP && i[3] & 0xC7 == 0x05)
    };
    if !loads.iter().all(|&l| load_ok(l)) || code.get(slot..slot + 4) != Some(&[0xCC; 4]) {
        return false;
    }
    code[slot..slot + 4].copy_from_slice(&scale.to_le_bytes());
    for &l in loads {
        let disp = slot as i64 - (l as i64 + 8);
        code[l + 4..l + 8].copy_from_slice(&(disp as i32).to_le_bytes());
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCALE: &str = "11 22 33 44 55 66 77 88 \
                         C5 FA 10 05 ?? ?? ?? ?? 90 90 \
                         C5 FA 10 0D ?? ?? ?? ?? 99 \
                         CC CC CC CC CC CC";
    const SCALE_ONLY: &str = "\
        scale = 11 22 33 44 55 66 77 88 C5 FA 10 05 ?? ?? ?? ?? 90 90 C5 FA 10 0D ?? ?? ?? ?? 99 CC CC CC CC CC CC\n\
        scale.loads = 8 18\n\
        scale.slot = 0x1b\n";

    fn instance(pattern: &str, fill: u8) -> Vec<u8> {
        parse_pattern(pattern)
            .unwrap()
            .into_iter()
            .map(|p| p.unwrap_or(fill))
            .collect()
    }

    fn image(code: &[u8]) -> PreparedImage {
        let mut bytes = vec![0u8; 0x200];
        bytes.extend_from_slice(code);
        let info = victory_pe::ImageInfo {
            machine: 0x8664,
            characteristics: 0,
            timestamp: 0,
            subsystem: 0,
            dll_characteristics: 0,
            image_base: 0x1_4000_0000,
            size_of_image: 0x2000,
            entry_rva: 0,
            stack_reserve: 0,
            stack_commit: 0,
            sections: vec![victory_pe::SectionInfo {
                name: ".text".into(),
                rva: 0x1000,
                virtual_size: code.len() as u32,
                file_offset: 0x200,
                file_size: code.len() as u32,
                characteristics: EXECUTE | 0x4000_0000,
            }],
            imports: Vec::new(),
            delay_imports: Vec::new(),
            exports: Vec::new(),
            tls: None,
            has_relocations: false,
            has_exception_table: false,
            has_load_config: false,
            codeview: None,
        };
        PreparedImage {
            info,
            bytes,
            original_hash: blake3::hash(b"test-image"),
        }
    }

    #[test]
    fn scale_only_profile_patches_series_s_render_scale() {
        let profile = Profile::parse(SCALE_ONLY).unwrap();
        let mut img = image(&instance(SCALE, 0));
        let scale = 1.0f32 / 3.0;
        assert_eq!(
            apply(&mut img, &profile, scale, 4, false),
            Outcome::Applied {
                picker: false,
                scale: true
            }
        );
        let base = 0x200;
        assert_eq!(img.bytes[base + 27..base + 31], scale.to_le_bytes());
        for load in [8usize, 18] {
            let disp = i32::from_le_bytes(
                img.bytes[base + load + 4..base + load + 8]
                    .try_into()
                    .unwrap(),
            );
            assert_eq!(load as i32 + 8 + disp, 27);
        }
    }

    #[test]
    fn scale_edit_writes_preset_mode_on_fixed_bytes() {
        let profile = Profile::parse(&format!("{SCALE_ONLY}scale.edit = 2 AA {{mode}} BB\n")).unwrap();
        let mut img = image(&instance(SCALE, 0));
        assert_eq!(
            apply(&mut img, &profile, 0.5, 3, false),
            Outcome::Applied {
                picker: false,
                scale: true
            }
        );
        let base = 0x200;
        assert_eq!(img.bytes[base + 2..base + 5], [0xAA, 3, 0xBB]);
        assert_eq!(img.bytes[base..base + 2], [0x11, 0x22]);
        assert_eq!(img.bytes[base + 5], 0x66);
    }
}
