//! User-space copies and in-place AVX2 descriptor comparisons that fail
//! cleanly instead of crashing on unmapped title memory (`VICTORY_SAFE_COPY`,
//! `VICTORY_SYNC_IN_PLACE`; both off by default for safe A/B testing).
//!
//! Title memory may be unmapped or remapped by title threads while we read it.
//! Using `ReadProcessMemory` avoids faults at the cost of ~35,000+ kernel
//! transitions/frame (~70 ms/frame). Here `victory_safe_copy` (`rep movsb`) and
//! `victory_safe_changed` (AVX2 32-byte in-place compare) run in user space;
//! any access violation inside their tight instruction ranges is redirected by
//! `crate::watch`'s vectored handler (first in the process) to the leaf failing
//! exit, which returns 0 (`false`).

#[cfg(target_arch = "x86_64")]
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(target_arch = "x86_64")]
std::arch::global_asm!(
    ".globl victory_safe_copy",
    ".globl victory_safe_copy_at",
    ".globl victory_safe_copy_after",
    ".globl victory_safe_copy_failed",
    // Windows x64 ABI: rcx = dst, rdx = src, r8 = len; eax = 1 on success, 0 on fault.
    // Leaf function (preserves rsi/rdi in volatile r10/r11, touches no stack).
    "victory_safe_copy:",
    "mov r10, rsi",
    "mov r11, rdi",
    "mov rdi, rcx",
    "mov rsi, rdx",
    "mov rcx, r8",
    "victory_safe_copy_at:",
    "rep movsb",
    "victory_safe_copy_after:",
    "mov eax, 1",
    "mov rsi, r10",
    "mov rdi, r11",
    "ret",
    "victory_safe_copy_failed:",
    "xor eax, eax",
    "mov rsi, r10",
    "mov rdi, r11",
    "ret",
    ".globl victory_safe_changed",
    ".globl victory_safe_changed_at",
    ".globl victory_safe_changed_after",
    ".globl victory_safe_changed_failed",
    // Windows x64 ABI: rcx = title, rdx = seen, r8 = records (32 B each), r9 = bits (zeroed).
    // Reads each 32-byte record once with AVX2; where it differs from `seen`,
    // updates `seen` and sets its bit in `bits`. eax = 1 if all read, 0 on fault.
    "victory_safe_changed:",
    "xor r10d, r10d",
    "test r8, r8",
    "jz 3f",
    "2:",
    "victory_safe_changed_at:",
    "vmovdqu ymm0, ymmword ptr [rcx]",
    "victory_safe_changed_after:",
    "vpcmpeqb ymm1, ymm0, ymmword ptr [rdx]",
    "vpmovmskb eax, ymm1",
    "cmp eax, -1",
    "je 4f",
    "vmovdqu ymmword ptr [rdx], ymm0",
    "bts qword ptr [r9], r10",
    "4:",
    "add rcx, 32",
    "add rdx, 32",
    "inc r10",
    "cmp r10, r8",
    "jb 2b",
    "3:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    "victory_safe_changed_failed:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
);

#[cfg(target_arch = "x86_64")]
unsafe extern "system" {
    fn victory_safe_copy(dst: *mut u8, src: *const u8, len: usize) -> u32;
    fn victory_safe_copy_at();
    fn victory_safe_copy_after();
    fn victory_safe_copy_failed();
    fn victory_safe_changed(title: *const u8, seen: *mut u8, records: usize, bits: *mut u64) -> u32;
    fn victory_safe_changed_at();
    fn victory_safe_changed_after();
    fn victory_safe_changed_failed();
}

#[cfg(target_arch = "x86_64")]
fn ensure_handler() {
    static INSTALLED: AtomicBool = AtomicBool::new(false);
    if !INSTALLED.load(Ordering::Relaxed) {
        crate::watch::install();
        INSTALLED.store(true, Ordering::Relaxed);
    }
}

/// Whether user-space safe copies are active (`VICTORY_SAFE_COPY=1` or live `safe_copy=1`;
/// default off).
pub(crate) fn on() -> bool {
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
    #[cfg(target_arch = "x86_64")]
    {
        let enabled = {
            #[cfg(feature = "diagnostics")]
            {
                crate::live::safe_copy()
            }
            #[cfg(not(feature = "diagnostics"))]
            {
                static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *ON.get_or_init(|| {
                    std::env::var_os("VICTORY_SAFE_COPY").is_some_and(|v| v != "0")
                })
            }
        };
        if enabled {
            ensure_handler();
        }
        enabled
    }
}

/// Whether descriptor heap sync compares 32-byte records in-place with AVX2
/// (`VICTORY_SYNC_IN_PLACE=1` or live `sync_in_place=1`; default off).
pub(crate) fn sync_in_place() -> bool {
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
    #[cfg(target_arch = "x86_64")]
    {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return false;
        }
        let enabled = {
            #[cfg(feature = "diagnostics")]
            {
                crate::live::sync_in_place()
            }
            #[cfg(not(feature = "diagnostics"))]
            {
                static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *ON.get_or_init(|| {
                    std::env::var_os("VICTORY_SYNC_IN_PLACE").is_some_and(|v| v != "0")
                })
            }
        };
        if enabled {
            ensure_handler();
        }
        enabled
    }
}

/// Copies `len` bytes from `src` to `dst` in user space. Returns `false` if a
/// page faults as unreadable/unwritable (after copying bytes up to that page).
///
/// # Safety
/// Caller must ensure `ensure_handler()` ran (via [`on()`]) and whichever side
/// is host memory is valid for `len` bytes without aliasing Rust references.
#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn copy(dst: *mut u8, src: *const u8, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    // SAFETY: faults inside `victory_safe_copy_at..after` redirect to `_failed`.
    unsafe { victory_safe_copy(dst, src, len) != 0 }
}

/// Compares `records` 32-byte records at `title` against `seen` in-place with
/// AVX2, updating `seen` and setting bits in `bits` where records differ.
/// Returns `false` if a page of `title` faults (records before it are done).
///
/// # Safety
/// `seen` must have at least `records * 32` writable bytes with no concurrent
/// readers/writers, `bits` must be zeroed with at least `records.div_ceil(64)`
/// words, AVX2 must be supported, and `crate::watch::install()` must have run.
#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn changed(
    title: *const u8,
    seen: *mut u8,
    records: usize,
    bits: &mut [u64],
) -> bool {
    assert!(bits.len() >= records.div_ceil(64));
    if records == 0 {
        return true;
    }
    // SAFETY: faults inside `victory_safe_changed_at..after` redirect to `_failed`.
    unsafe { victory_safe_changed(title, seen, records, bits.as_mut_ptr()) != 0 }
}

/// For `crate::watch`'s vectored handler: if RIP `at` lies inside a safe-copy
/// or safe-changed faultable instruction, returns its leaf failing-exit address.
#[cfg(target_arch = "x86_64")]
pub(crate) fn failing_exit(at: usize) -> Option<usize> {
    let (from, to) = (
        victory_safe_copy_at as *const () as usize,
        victory_safe_copy_after as *const () as usize,
    );
    if (from..to).contains(&at) {
        return Some(victory_safe_copy_failed as *const () as usize);
    }
    let (from, to) = (
        victory_safe_changed_at as *const () as usize,
        victory_safe_changed_after as *const () as usize,
    );
    if (from..to).contains(&at) {
        return Some(victory_safe_changed_failed as *const () as usize);
    }
    None
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        VirtualFree,
    };

    #[test]
    fn safe_copy_copies_and_catches_unmapped() {
        ensure_handler();
        // SAFETY: 2 committed 4 KiB pages, freed below.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                8192,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            ) as *mut u8
        };
        assert!(!p.is_null());
        // SAFETY: valid 8192 bytes.
        unsafe {
            for i in 0..8192 {
                p.add(i).write((i & 0xff) as u8);
            }
        }
        let mut dst = vec![0u8; 8192];
        // SAFETY: both buffers valid, handler installed.
        assert!(unsafe { copy(dst.as_mut_ptr(), p, 8192) });
        assert!(dst.iter().enumerate().all(|(i, &b)| b == (i & 0xff) as u8));
        // Decommit second page: copy must return false cleanly without crashing.
        // SAFETY: second page of our allocation.
        unsafe { VirtualFree(p.add(4096).cast(), 4096, MEM_DECOMMIT) };
        dst.fill(0);
        // SAFETY: unmapped read redirects to failing exit.
        assert!(!unsafe { copy(dst.as_mut_ptr(), p, 8192) });
        assert_eq!(dst[4095], 0xff);
        // SAFETY: our allocation.
        unsafe { VirtualFree(p.cast(), 0, MEM_RELEASE) };
    }

    #[test]
    fn safe_changed_finds_diffs_and_catches_unmapped() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        ensure_handler();
        let len = 3 * 4096;
        // SAFETY: 3 committed 4 KiB pages, freed below.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as *mut u8
        };
        assert!(!p.is_null());
        // SAFETY: valid `len` bytes.
        let title = unsafe {
            for i in 0..len {
                p.add(i).write(((i * 7 + 3) & 0xff) as u8);
            }
            std::slice::from_raw_parts(p, len).to_vec()
        };
        let records = len / 32;
        let mut seen = title.clone();
        let diffs = [0usize, 1, 63, 64, 65, 200, records - 1];
        for &n in &diffs {
            seen[n * 32 + (n % 32)] ^= 0x5A;
        }
        let mut bits = vec![0u64; records.div_ceil(64)];
        // SAFETY: valid buffers and handler installed.
        assert!(unsafe { changed(p, seen.as_mut_ptr(), records, &mut bits) });
        let found: Vec<usize> = (0..records)
            .filter(|n| (bits[n / 64] >> (n % 64)) & 1 != 0)
            .collect();
        assert_eq!(found, diffs);
        assert_eq!(seen, title);

        // Second pass with no changes sets 0 bits.
        bits.fill(0);
        assert!(unsafe { changed(p, seen.as_mut_ptr(), records, &mut bits) });
        assert!(bits.iter().all(|&w| w == 0));

        // Decommit middle page: record 0 succeeds, record 200 (after hole) is untouched.
        seen[0] ^= 0x11;
        seen[200 * 32] ^= 0x22;
        // SAFETY: middle page of our allocation.
        unsafe { VirtualFree(p.add(4096).cast(), 4096, MEM_DECOMMIT) };
        bits.fill(0);
        assert!(!unsafe { changed(p, seen.as_mut_ptr(), records, &mut bits) });
        let found: Vec<usize> = (0..records)
            .filter(|n| (bits[n / 64] >> (n % 64)) & 1 != 0)
            .collect();
        assert_eq!(found, vec![0]);
        assert_eq!(seen[0], title[0]);
        assert_ne!(seen[200 * 32], title[200 * 32]);
        // SAFETY: our allocation.
        unsafe { VirtualFree(p.cast(), 0, MEM_RELEASE) };
    }
}
