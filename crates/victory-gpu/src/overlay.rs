//! (rx580-main-fps) In-game switch box: drawn into the back buffer's
//! top-right corner at present, with Ctrl+Alt+digit hotkeys that rewrite
//! `VICTORY_LIVE_FILE` (diagnostics builds). `VICTORY_OVERLAY=0` turns it
//! off; Ctrl+Alt+0 hides/shows it. Held Ctrl / Alt / digit keys turn their
//! labels yellow.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{COLORREF, HWND, SIZE};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Gdi::*;
use windows::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
use windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow;

/// Hotkey digit 1..=9 -> live key and the values it cycles through
/// (live-safe ones only: never `indirect_clamp` or `thin`).
const SLOTS: [(&str, &[&str]); 9] = [
    ("batch_state", &["0", "1"]),
    ("mesh_batch", &["8", "32"]),
    ("mesh_pool_mb", &["8", "16", "32", "64"]),
    ("mirror_fast", &["0", "heaps"]),
    ("ei_merge", &["0", "1"]),
    ("ei_flat_sort", &["0", "1", "2"]),
    ("ei_flat", &["0", "1"]),
    ("async_submit", &["0", "1"]),
    ("gpu_timing", &["0", "1"]),
];

const BOX_W: i32 = 460;
const LINE_H: i32 = 18;
const PAD: i32 = 8;
const LINES: i32 = 32;
const BOX_H: i32 = PAD * 2 + LINES * LINE_H;

const WHITE: u32 = 0x00E8_E8E8;
const GRAY: u32 = 0x0080_8080;
const YELLOW: u32 = 0x0000_D8FF;
const GREEN: u32 = 0x0060_E060;
const CYAN: u32 = 0x00E0_D040;
const BACK: u32 = 0x0018_1818;

static VISIBLE: AtomicBool = AtomicBool::new(true);
static WINDOW: AtomicUsize = AtomicUsize::new(0);
static STATUS: Mutex<String> = Mutex::new(String::new());
static CPU_PANEL: Mutex<(String, String)> = Mutex::new((String::new(), String::new()));
static FLASH: Mutex<Option<(String, Instant)>> = Mutex::new(None);
static PAINTER: Mutex<Option<Painter>> = Mutex::new(None);

/// Updates the 5 s CPU submit/recording breakdown lines shown in the overlay.
pub(crate) fn set_cpu_panel(prep: String, rec: String) {
    *CPU_PANEL.lock().unwrap_or_else(|e| e.into_inner()) = (prep, rec);
}

/// Whether the box is drawn this frame.
pub(crate) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let mode = std::env::var_os("VICTORY_OVERLAY");
        // `hidden`: available, but starts hidden until Ctrl+Alt+0.
        if mode.as_ref().is_some_and(|v| v == "hidden") {
            VISIBLE.store(false, Relaxed);
        }
        std::env::var_os("VICTORY_LIVE_FILE").is_some() && mode.is_none_or(|v| v != "0")
    }) && VISIBLE.load(Relaxed)
}

/// The frame-rate text of the caption (fps, ms, draws, RAM, VRAM).
pub(crate) fn status(text: &str) {
    let text = text.trim_start_matches(" | ").trim_start_matches("VIctory ");
    *STATUS.lock().unwrap_or_else(|e| e.into_inner()) = text.to_string();
}

fn live_values() -> Vec<(String, String)> {
    let Some(path) = std::env::var_os("VICTORY_LIVE_FILE") else {
        return Vec::new();
    };
    let Ok(text) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    text.lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .filter_map(|l| l.split_once('='))
        .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
        .collect()
}

fn toggle(slot: usize) {
    let Some(path) = std::env::var_os("VICTORY_LIVE_FILE") else {
        return;
    };
    let Ok(text) = std::fs::read_to_string(&path) else {
        return;
    };
    let (key, vals) = SLOTS[slot];
    let current = text
        .lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .filter_map(|l| l.split_once('='))
        .filter(|(k, _)| k.trim() == key)
        .map(|(_, v)| v.trim().to_string())
        .last();
    let next = match current.as_deref().and_then(|c| vals.iter().position(|v| *v == c)) {
        Some(i) => vals[(i + 1) % vals.len()],
        // Not set: the switch is off, so the first press turns it on.
        None => vals[vals.len() - 1],
    };
    let mut out = String::with_capacity(text.len() + 32);
    let mut found = false;
    for line in text.lines() {
        let is_key = !line.trim_start().starts_with('#')
            && line.split_once('=').is_some_and(|(k, _)| k.trim() == key);
        if is_key {
            out.push_str(&format!("{key}={next}\n"));
            found = true;
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    if !found {
        out.push_str(&format!("{key}={next}\n"));
    }
    let _ = std::fs::write(&path, out);
    tracing::info!("overlay: {key}={next}");
    *FLASH.lock().unwrap_or_else(|e| e.into_inner()) = Some((format!("-> {key}={next}"), Instant::now()));
}

fn key_down(vk: i32) -> bool {
    // SAFETY: plain key state query.
    unsafe { GetAsyncKeyState(vk) < 0 }
}

/// Polls Ctrl+Alt+digit while the game window has focus (presents come
/// seconds apart, too rarely to catch a key press).
fn start_keys(hwnd: HWND) {
    WINDOW.store(hwnd.0 as usize, Relaxed);
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new().name("victory-overlay-keys".into()).spawn(|| {
            let mut was = [false; 10];
            loop {
                std::thread::sleep(Duration::from_millis(15));
                // SAFETY: plain window query.
                let focused = unsafe { GetForegroundWindow() }.0 as usize;
                if focused == 0 || focused != WINDOW.load(Relaxed) {
                    was = [false; 10];
                    continue;
                }
                let held = key_down(0x11) && key_down(0x12);
                for (d, w) in was.iter_mut().enumerate() {
                    let down = key_down(0x30 + d as i32);
                    if held && down && !*w {
                        if d == 0 {
                            VISIBLE.fetch_xor(true, Relaxed);
                        } else {
                            toggle(d - 1);
                        }
                    }
                    *w = down;
                }
            }
        });
    });
}

struct Painter {
    dc: HDC,
    bits: *mut u32,
    /// Upload buffers (ring) for the copy into the back buffer: format,
    /// row pitch, and per buffer the resource and its mapping.
    format: DXGI_FORMAT,
    pitch: u32,
    uploads: Vec<(ID3D12Resource, *mut u8)>,
    next: usize,
}

// SAFETY: the DC, its bitmap and the mappings are used under `PAINTER`'s lock only.
unsafe impl Send for Painter {}

impl Painter {
    fn new() -> Option<Self> {
        // SAFETY: a memory DC with a top-down 32-bit DIB selected into it.
        unsafe {
            let dc = CreateCompatibleDC(None);
            if dc.is_invalid() {
                return None;
            }
            let info = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: BOX_W,
                    biHeight: -BOX_H,
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut bits = std::ptr::null_mut();
            let bitmap = CreateDIBSection(Some(dc), &info, DIB_RGB_COLORS, &mut bits, None, 0).ok()?;
            SelectObject(dc, bitmap.into());
            let font = CreateFontW(
                -15,
                0,
                0,
                0,
                FW_BOLD.0 as i32,
                0,
                0,
                0,
                DEFAULT_CHARSET,
                OUT_DEFAULT_PRECIS,
                CLIP_DEFAULT_PRECIS,
                ANTIALIASED_QUALITY,
                49,
                windows::core::w!("Consolas"),
            );
            SelectObject(dc, font.into());
            SetBkMode(dc, TRANSPARENT);
            Some(Painter {
                dc,
                bits: bits.cast(),
                format: DXGI_FORMAT_UNKNOWN,
                pitch: 0,
                uploads: Vec::new(),
                next: 0,
            })
        }
    }

    fn paint(&mut self, lines: &[Vec<(String, u32)>]) {
        // SAFETY: the DIB is BOX_W x BOX_H 32-bit pixels.
        let px = unsafe { std::slice::from_raw_parts_mut(self.bits, (BOX_W * BOX_H) as usize) };
        px.fill(BACK);
        for x in 0..BOX_W as usize {
            px[x] = YELLOW_BGR;
            px[x + BOX_W as usize] = YELLOW_BGR;
        }
        // SAFETY: our DC.
        unsafe {
            for (row, line) in lines.iter().enumerate() {
                let y = PAD + row as i32 * LINE_H;
                let mut x = PAD;
                for (text, color) in line {
                    let wide: Vec<u16> = text.encode_utf16().collect();
                    SetTextColor(self.dc, COLORREF(*color));
                    let _ = TextOutW(self.dc, x, y, &wide);
                    let mut size = SIZE::default();
                    let _ = GetTextExtentPoint32W(self.dc, &wide, &mut size);
                    x += size.cx;
                }
            }
            let _ = GdiFlush();
        }
    }

    /// Converts the DIB into the next upload buffer in the back buffer's
    /// format; `None` for a format we do not write.
    fn upload(&mut self, device: &ID3D12Device, format: DXGI_FORMAT) -> Option<(ID3D12Resource, u32)> {
        let bpp: u32 = match format {
            DXGI_FORMAT_R16G16B16A16_FLOAT => 8,
            DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_R10G10B10A2_UNORM => 4,
            _ => return None,
        };
        let pitch = (BOX_W as u32 * bpp).next_multiple_of(256);
        if self.format != format || self.pitch != pitch {
            self.uploads.clear();
            for _ in 0..3 {
                // SAFETY: an upload buffer, mapped for its lifetime.
                unsafe {
                    let mut made: Option<ID3D12Resource> = None;
                    device
                        .CreateCommittedResource(
                            &D3D12_HEAP_PROPERTIES {
                                Type: D3D12_HEAP_TYPE_UPLOAD,
                                ..Default::default()
                            },
                            D3D12_HEAP_FLAG_NONE,
                            &D3D12_RESOURCE_DESC {
                                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                                Width: u64::from(pitch) * BOX_H as u64,
                                Height: 1,
                                DepthOrArraySize: 1,
                                MipLevels: 1,
                                Format: DXGI_FORMAT_UNKNOWN,
                                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                                ..Default::default()
                            },
                            D3D12_RESOURCE_STATE_GENERIC_READ,
                            None,
                            &mut made,
                        )
                        .ok()?;
                    let made = made?;
                    let mut mapped = std::ptr::null_mut();
                    made.Map(0, None, Some(&mut mapped)).ok()?;
                    self.uploads.push((made, mapped.cast()));
                }
            }
            (self.format, self.pitch) = (format, pitch);
        }
        let (buffer, mapped) = self.uploads[self.next % self.uploads.len()].clone();
        self.next += 1;
        // SAFETY: the DIB's pixels, and a mapping of pitch x BOX_H bytes.
        unsafe {
            let px = std::slice::from_raw_parts(self.bits, (BOX_W * BOX_H) as usize);
            for y in 0..BOX_H as usize {
                let row = mapped.add(y * pitch as usize);
                for x in 0..BOX_W as usize {
                    let p = px[y * BOX_W as usize + x];
                    let (b, g, r) = (p & 0xff, (p >> 8) & 0xff, (p >> 16) & 0xff);
                    match format {
                        DXGI_FORMAT_R16G16B16A16_FLOAT => {
                            let out = row.add(x * 8).cast::<u16>();
                            out.write_unaligned(half(r as f32 / 255.0));
                            out.add(1).write_unaligned(half(g as f32 / 255.0));
                            out.add(2).write_unaligned(half(b as f32 / 255.0));
                            out.add(3).write_unaligned(0x3c00);
                        }
                        DXGI_FORMAT_R10G10B10A2_UNORM => {
                            let w = |c: u32| c * 1023 / 255;
                            let v = w(r) | (w(g) << 10) | (w(b) << 20) | (3 << 30);
                            row.add(x * 4).cast::<u32>().write_unaligned(v);
                        }
                        DXGI_FORMAT_B8G8R8A8_UNORM => {
                            row.add(x * 4).cast::<u32>().write_unaligned(b | (g << 8) | (r << 16) | (0xff << 24));
                        }
                        _ => {
                            row.add(x * 4).cast::<u32>().write_unaligned(r | (g << 8) | (b << 16) | (0xff << 24));
                        }
                    }
                }
            }
        }
        Some((buffer, pitch))
    }
}

/// The top border, as the DIB holds it (0x00RRGGBB).
const YELLOW_BGR: u32 = 0x00FF_D800;

/// `v` in [0, 1] as a half float.
fn half(v: f32) -> u16 {
    if v <= 0.0 {
        return 0;
    }
    let bits = v.min(1.0).to_bits();
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    if exp <= 0 {
        return 0;
    }
    (((exp as u32) << 10) | ((bits >> 13) & 0x3ff)) as u16
}

fn lines() -> Vec<Vec<(String, u32)>> {
    let (ctrl, alt) = (key_down(0x11), key_down(0x12));
    let live = live_values();
    let mut out: Vec<Vec<(String, u32)>> = Vec::with_capacity(LINES as usize);
    let status = STATUS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let status = if status.is_empty() { "waiting for frames...".to_string() } else { status };
    let (first, rest) = match status.split_once(" | ") {
        Some((a, b)) => (a.to_string(), b.to_string()),
        None => (status, String::new()),
    };
    out.push(vec![(first, CYAN)]);
    out.push(vec![(rest, GRAY)]);
    {
        // Occlusion queries the title asked since the last box (one present).
        use crate::list::{QUERY_MARKS, QUERY_RESOLVES};
        let take = |a: &std::sync::atomic::AtomicU64| a.swap(0, Relaxed);
        let (marks, resolved): (Vec<u64>, Vec<u64>) =
            (QUERY_MARKS.iter().map(take).collect(), QUERY_RESOLVES.iter().map(take).collect());
        out.push(vec![(
            format!(
                "queries/f: occl {} ({} read)  bin {} ({} read)  time {}",
                marks[0] / 2,
                resolved[0],
                marks[1] / 2,
                resolved[1],
                resolved[2]
            ),
            if marks[0] + marks[1] + resolved[0] + resolved[1] > 0 { YELLOW } else { GRAY },
        )]);
    }
    let label = |s: &str, on: bool| (s.to_string(), if on { YELLOW } else { WHITE });
    for (i, (key, _)) in SLOTS.iter().enumerate() {
        let digit = i + 1;
        let value = live.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v.clone()).unwrap_or_else(|| "-".into());
        let on = !matches!(value.as_str(), "0" | "-" | "off" | "false");
        out.push(vec![
            label("Ctrl", ctrl),
            ("+".into(), GRAY),
            label("Alt", alt),
            ("+".into(), GRAY),
            label(&digit.to_string(), key_down(0x30 + digit as i32)),
            (format!("  {key:<19}"), WHITE),
            (value, if on { GREEN } else { GRAY }),
        ]);
    }
    out.push(vec![
        label("Ctrl", ctrl),
        ("+".into(), GRAY),
        label("Alt", alt),
        ("+".into(), GRAY),
        label("0", key_down(0x30)),
        ("  hide / show this box".into(), GRAY),
    ]);
    {
        // What ends mesh fallback batches, per frame since the last box.
        let breaks = crate::draw::BATCH_BREAKS.lock().unwrap_or_else(|e| e.into_inner()).take();
        let mut breaks: Vec<(String, u64)> = breaks.into_iter().flatten().collect();
        breaks.sort_by(|a, b| b.1.cmp(&a.1));
        let total: u64 = breaks.iter().map(|b| b.1).sum();
        let mut line = vec![(format!("batch ends/f {total}: "), CYAN)];
        for (at, n) in breaks.iter().take(3) {
            line.push((format!("{at} {n}  "), WHITE));
        }
        out.push(line);
    }
    {
        let mode = crate::live::ei_merge();
        let (calls, eis, pipe_runs) = crate::draw::take_ei_merge_box();
        if mode > 0 || calls > 0 {
            out.push(vec![
                (format!("ei_merge({mode}): "), CYAN),
                (format!("{calls} calls -> {eis} EIs "), GREEN),
                (format!("(pipe {pipe_runs})"), GRAY),
            ]);
        } else {
            out.push(vec![("ei_merge: off".into(), GRAY)]);
        }
    }
    {
        let mode = crate::live::ei_flat();
        let sort = crate::live::ei_flat_sort();
        let (runs, recs, d_cs, d_gfx, gfx_sub) = crate::draw::take_ei_flat_box();
        let (f_runs, f_recs, fb_recs) = crate::draw::take_ei_flat_run_box();
        let (s_before, s_after) = crate::draw::take_ei_flat_sort_box();
        let making = crate::pipeline::host::flat_making();
        if mode > 0 || f_runs > 0 || making > 0 {
            let mut row = vec![
                (
                    if sort > 0 {
                        format!("ei_flat({mode}) s{sort}: ")
                    } else {
                        format!("ei_flat({mode}): ")
                    },
                    CYAN,
                ),
                (format!("{f_recs}->{f_runs}r "), GREEN),
                (format!("({fb_recs}fb)"), WHITE),
            ];
            if s_before > 0 {
                row.push((format!(" [{s_before}->{s_after}]"), GRAY));
            }
            if making > 0 {
                row.push((format!(" m{making}"), YELLOW));
            }
            out.push(row);
        } else if runs > 0 {
            let r = runs as f64;
            out.push(vec![
                (format!("ei_flat({mode}): "), CYAN),
                (format!("{runs}r/{recs}rec "), WHITE),
                (
                    format!("cs{:.1} gfx{:.1} gsub{gfx_sub}", d_cs as f64 / r, d_gfx as f64 / r),
                    GRAY,
                ),
            ]);
        } else {
            out.push(vec![(format!("ei_flat({mode}): idle"), GRAY)]);
        }
    }
    {
        let on = crate::live::async_mesh();
        let (batches, overlapped) = crate::draw::take_async_mesh_box();
        if on && crate::live::gpu_timing() {
            out.push(vec![("async_mesh: paused while gpu_timing=1".into(), YELLOW)]);
        } else if on || batches > 0 {
            out.push(vec![
                ("async_mesh: ".into(), CYAN),
                (format!("{batches} batches "), GREEN),
                (format!("({overlapped} overlapped)"), WHITE),
            ]);
        } else {
            out.push(vec![("async_mesh: off".into(), GRAY)]);
        }
    }
    {
        let on = crate::live::ms_vs();
        let (vs_calls, fb_calls) = crate::draw::take_ms_vs_box();
        let making = crate::pipeline::host::ms_vs_making();
        if on || vs_calls + fb_calls > 0 || making > 0 {
            let mut row = vec![
                ("ms_vs: ".into(), CYAN),
                (format!("{vs_calls} vs "), GREEN),
                (format!("/ {fb_calls} fb"), WHITE),
            ];
            if making > 0 {
                row.push((format!(" (making {making})"), YELLOW));
            }
            out.push(row);
        } else {
            out.push(vec![("ms_vs: off".into(), GRAY)]);
        }
    }
    {
        let floor = crate::resource::evict_floor_frames();
        let [ev_n, ev_b, ev_rem, ev_soon, sp_n, sp_b] = crate::resource::take_eviction_box();
        let active = ev_n > 0 || ev_rem > 0 || sp_n > 0;
        let color = if active { YELLOW } else { GRAY };
        out.push(vec![
            (format!("evict(f{floor}): "), CYAN),
            (
                format!(
                    "{ev_n} ({:.0}MB) rem {ev_rem}({ev_soon}) sp {sp_n}({:.0}MB)",
                    ev_b as f64 / 1e6,
                    sp_b as f64 / 1e6,
                ),
                color,
            ),
        ]);
    }
    {
        let cap = crate::live::tex_cap();
        let aux = crate::live::effective_tex_cap_aux();
        let press = crate::live::tex_cap_pressure();
        let (n_capped, saved_bytes) = crate::resource::tex_cap_stats();
        let vram_str = crate::resource::cached_vram_mb().map_or_else(
            || "-/-".to_string(),
            |(used, budget)| format!("{:.1}/{:.1}G", used / 1e3, budget / 1e3),
        );
        let active = cap > 0 || n_capped > 0;
        let label = if cap > 0 {
            let p = if press { "p" } else { "" };
            format!("tex_cap({cap}/{aux}{p}): ")
        } else {
            "tex_cap: ".to_string()
        };
        out.push(vec![
            (label, CYAN),
            (
                format!(
                    "{n_capped} capped, saved {:.0} MB, VRAM {vram_str}",
                    saved_bytes as f64 / (1024.0 * 1024.0),
                ),
                if active { GREEN } else { GRAY },
            ),
        ]);
    }
    {
        let on = crate::live::write_watch();
        let (promoted, gww, flt, vp_us) = crate::watch::take_write_watch_box();
        let active = on || promoted > 0 || gww > 0;
        out.push(vec![
            (
                if on {
                    "write_watch(1): ".to_string()
                } else {
                    "write_watch: ".to_string()
                },
                CYAN,
            ),
            (
                format!(
                    "{promoted}p  gww {gww}/f  flt {flt}/f  vp {:.1}ms",
                    vp_us as f64 / 1e3,
                ),
                if active { GREEN } else { GRAY },
            ),
        ]);
    }
    {
        let (prep, rec) = CPU_PANEL.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if !prep.is_empty() {
            out.push(vec![("prep: ".into(), CYAN), (prep, WHITE)]);
        } else {
            out.push(vec![("prep: measuring (5 s)...".into(), GRAY)]);
        }
        if !rec.is_empty() {
            out.push(vec![("rec: ".into(), CYAN), (rec, WHITE)]);
        } else {
            out.push(vec![("rec: measuring (5 s)...".into(), GRAY)]);
        }
    }
    if crate::live::gpu_timing() {
        // The costliest GPU commands (kind + pipeline), from the last timing line.
        let (total, top) = crate::host::GPU_TOP.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if top.is_empty() {
            out.push(vec![("GPU top: measuring (5 s)...".into(), YELLOW)]);
        } else {
            out.push(vec![(format!("GPU top (commands {total:.0} ms/f):"), YELLOW)]);
            for (ms, key) in top {
                let key: String = key.chars().take(34).collect();
                out.push(vec![(format!("{ms:6.1} ms "), YELLOW), (key, WHITE)]);
            }
        }
    }
    let flash = FLASH.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some((text, at)) = flash
        && at.elapsed() < Duration::from_secs(4)
    {
        out.push(vec![(text, YELLOW)]);
    }
    out
}

/// Records the box's copy into `back` (in COPY_DEST state) on `list`.
pub(crate) fn draw(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    format: DXGI_FORMAT,
    width: u32,
    height: u32,
    hwnd: HWND,
) {
    start_keys(hwnd);
    if width < BOX_W as u32 + 24 || height < BOX_H as u32 + 24 {
        return;
    }
    let mut guard = PAINTER.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = Painter::new();
    }
    let Some(painter) = guard.as_mut() else { return };
    painter.paint(&lines());
    let Some((buffer, pitch)) = painter.upload(device, format) else {
        return;
    };
    // SAFETY: live resources; the footprint matches the upload buffer.
    unsafe {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(back),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&buffer),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: format,
                        Width: BOX_W as u32,
                        Height: BOX_H as u32,
                        Depth: 1,
                        RowPitch: pitch,
                    },
                },
            },
        };
        list.CopyTextureRegion(&to, width - BOX_W as u32 - 12, 12, 0, &from, None);
    }
    // The upload buffer stays alive in the ring; the copy runs before the
    // ring comes back to it (presents are waited for).
    drop(buffer);
}
