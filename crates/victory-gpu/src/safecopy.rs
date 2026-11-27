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
    ".globl victory_safe_copy_diff",
    ".globl victory_safe_copy_diff_at1",
    ".globl victory_safe_copy_diff_after1",
    ".globl victory_safe_copy_diff_at2",
    ".globl victory_safe_copy_diff_after2",
    ".globl victory_safe_copy_diff_failed",
    // Windows x64 ABI: rcx = dst, rdx = src, r8 = len, r9 = written_out (*mut usize).
    // Compares 32 bytes at a time with AVX2 and writes `[dst]` ONLY where bytes differ.
    // Returns eax = 1 on success, 0 on fault on `[src]`. Leaf function, no stack.
    "victory_safe_copy_diff:",
    "xor r10d, r10d",
    "cmp r8, 32",
    "jb 3f",
    "1:",
    "victory_safe_copy_diff_at1:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "victory_safe_copy_diff_after1:",
    "vpcmpeqb ymm1, ymm0, ymmword ptr [rcx]",
    "vpmovmskb eax, ymm1",
    "cmp eax, -1",
    "je 2f",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "add r10, 32",
    "2:",
    "add rdx, 32",
    "add rcx, 32",
    "sub r8, 32",
    "cmp r8, 32",
    "jae 1b",
    "3:",
    "test r8, r8",
    "jz 5f",
    "4:",
    "victory_safe_copy_diff_at2:",
    "mov al, byte ptr [rdx]",
    "victory_safe_copy_diff_after2:",
    "cmp al, byte ptr [rcx]",
    "je 6f",
    "mov byte ptr [rcx], al",
    "inc r10",
    "6:",
    "inc rdx",
    "inc rcx",
    "dec r8",
    "jnz 4b",
    "5:",
    "mov qword ptr [r9], r10",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    "victory_safe_copy_diff_failed:",
    "mov qword ptr [r9], r10",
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
    fn victory_safe_copy_diff(
        dst: *mut u8,
        src: *const u8,
        len: usize,
        written_out: *mut usize,
    ) -> u32;
    fn victory_safe_copy_diff_at1();
    fn victory_safe_copy_diff_after1();
    fn victory_safe_copy_diff_at2();
    fn victory_safe_copy_diff_after2();
    fn victory_safe_copy_diff_failed();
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

/// Whether AVX2 compare-and-copy is active (`VICTORY_COPY_DIFF=1` or live `copy_diff=1`;
/// default off). Only runs on x86_64 with AVX2.
pub(crate) fn copy_diff_on() -> bool {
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
                crate::live::copy_diff() || crate::live::copy_sub()
            }
            #[cfg(not(feature = "diagnostics"))]
            {
                static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *ON.get_or_init(|| {
                    std::env::var_os("VICTORY_COPY_DIFF").is_some_and(|v| v != "0")
                        || std::env::var_os("VICTORY_COPY_SUB").is_some_and(|v| v == "1")
                        || std::env::var_os("VICTORY_COPY_FAST").is_some_and(|v| v == "1")
                })
            }
        };
        if enabled {
            ensure_handler();
        }
        enabled
    }
}

/// Compares `len` bytes of `src` (title memory) against `dst` (WRITE_BACK host
/// memory) in 32-byte AVX2 chunks and writes `dst` ONLY where bytes differ.
/// Returns `Some(bytes_written)` on full success, or `None` if `src` faulted
/// on an unmapped page.
///
/// # Safety
/// Caller must ensure `ensure_handler()` ran (via [`copy_diff_on()`]), `dst` is
/// valid writable cached host memory for `len` bytes without aliasing Rust
/// references, and AVX2 is supported.
#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn copy_diff(dst: *mut u8, src: *const u8, len: usize) -> Option<usize> {
    if len == 0 {
        return Some(0);
    }
    let mut written = 0usize;
    // SAFETY: faults inside `victory_safe_copy_diff_at{1,2}` redirect to `_failed`.
    let ok = unsafe { victory_safe_copy_diff(dst, src, len, &raw mut written) != 0 };
    ok.then_some(written)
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
    let (from1, to1) = (
        victory_safe_copy_diff_at1 as *const () as usize,
        victory_safe_copy_diff_after1 as *const () as usize,
    );
    let (from2, to2) = (
        victory_safe_copy_diff_at2 as *const () as usize,
        victory_safe_copy_diff_after2 as *const () as usize,
    );
    if (from1..to1).contains(&at) || (from2..to2).contains(&at) {
        return Some(victory_safe_copy_diff_failed as *const () as usize);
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

    #[test]
    fn safe_copy_diff_writes_only_changed_and_catches_unmapped() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        ensure_handler();
        // 2 committed 4 KiB pages + 13 tail bytes to test both AVX2 loop and scalar tail.
        let alloc_len = 8192;
        let len = 4096 + 45;
        // SAFETY: committed pages freed below.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), alloc_len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
                as *mut u8
        };
        assert!(!p.is_null());
        // SAFETY: valid `len` bytes.
        unsafe {
            for i in 0..len {
                p.add(i).write(((i * 13 + 5) & 0xff) as u8);
            }
        }
        let mut dst = vec![0u8; len];
        // First copy: all bytes differ (except any accidental zero match in tail/32B chunks).
        // SAFETY: valid buffers and handler installed.
        let w1 = unsafe { copy_diff(dst.as_mut_ptr(), p, len) }.expect("first diff succeeds");
        assert!(w1 > 0);
        // SAFETY: valid slice.
        assert_eq!(dst, unsafe { std::slice::from_raw_parts(p, len) });

        // Identical second pass: 0 bytes written.
        let w2 = unsafe { copy_diff(dst.as_mut_ptr(), p, len) }.expect("unchanged pass succeeds");
        assert_eq!(w2, 0);

        // Mutate one byte in chunk 3 and one byte in tail: exactly 32 + 1 = 33 bytes written.
        // SAFETY: valid offsets inside committed allocation.
        unsafe {
            p.add(3 * 32 + 7).write(p.add(3 * 32 + 7).read() ^ 0xFF);
            p.add(len - 3).write(p.add(len - 3).read() ^ 0xFF);
        }
        let w3 = unsafe { copy_diff(dst.as_mut_ptr(), p, len) }.expect("partial diff succeeds");
        assert_eq!(w3, 33);
        assert_eq!(dst, unsafe { std::slice::from_raw_parts(p, len) });

        // Decommit second page: must return None cleanly without crashing.
        // SAFETY: second page of our allocation.
        unsafe { VirtualFree(p.add(4096).cast(), 4096, MEM_DECOMMIT) };
        assert!(unsafe { copy_diff(dst.as_mut_ptr(), p, len) }.is_none());
        // SAFETY: our allocation.
        unsafe { VirtualFree(p.cast(), 0, MEM_RELEASE) };
    }
}
