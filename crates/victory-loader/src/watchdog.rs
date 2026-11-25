//! The title's own hang watchdog, turned off.
//!
//! A thread of the title checks a per-frame heartbeat every second and,
//! after about 30 s without one, writes to address 0 on purpose (a crash
//! the title's crash reporter then uploads). On a slow host a world load
//! has frames that long: the pipelines a frame waits for while a world
//! loads (Series S, RX 580: a frame of 14.2 s), and the run died at
//! title+0x2215c35 ("write 0x0: nothing mapped there"). The two patches
//! are ScarlettPort's (`VICTORY_NO_WATCHDOG`, GPL-3), for the one build
//! they were taken from: the check's jump past the countdown, and the
//! store to 0 in the GPU-lost handler made a no-op. Each is written only
//! where the title's bytes are the expected ones.
//! `VICTORY_NO_WATCHDOG=0` leaves the title's watchdog on.

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// The build the patches are for (the start of its hash).
const BUILD: &str = "b99f876b74d4a77f";

/// (rva, the title's bytes, ours).
const PATCHES: [(usize, &[u8], &[u8]); 2] = [
    (
        0x221_5c27,
        &[0x48, 0x8B, 0x05, 0x1A, 0x07, 0xFA, 0x04],
        &[0xEB, 0x18, 0x90, 0x90, 0x90, 0x90, 0x90],
    ),
    (
        0x23c_f683,
        &[0xC7, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00, 0x21, 0xD4, 0x8B, 0x4D],
        &[0x66, 0x66, 0x2E, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
    ),
];

/// Turns the watchdog off in the title mapped at `base` (`size` bytes) if
/// it is the build of [`BUILD`] (`hash`: the original file's, in hex).
/// Returns how many patches were written.
pub fn disable_title_watchdog(base: usize, size: usize, hash: &str) -> usize {
    if std::env::var_os("VICTORY_NO_WATCHDOG").is_some_and(|v| v == "0") || !hash.starts_with(BUILD) {
        return 0;
    }
    let mut done = 0;
    for (rva, theirs, ours) in PATCHES {
        if rva + theirs.len() > size {
            continue;
        }
        let at = (base + rva) as *mut u8;
        // SAFETY: inside the mapped image (checked above).
        let now = unsafe { std::slice::from_raw_parts(at, theirs.len()) };
        if now == ours {
            done += 1;
            continue;
        }
        if now != theirs {
            eprintln!("VIctory: title watchdog: unexpected bytes at title+{rva:#x}, left alone");
            continue;
        }
        let mut old = 0;
        // SAFETY: our own process's mapped image; the protection is put back.
        unsafe {
            if VirtualProtect(at.cast(), ours.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                eprintln!("VIctory: title watchdog: title+{rva:#x} could not be made writable");
                continue;
            }
            std::ptr::copy_nonoverlapping(ours.as_ptr(), at, ours.len());
            VirtualProtect(at.cast(), ours.len(), old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), at.cast(), ours.len());
        }
        done += 1;
    }
    eprintln!("VIctory: title watchdog off ({done} of {} patches)", PATCHES.len());
    done
}
