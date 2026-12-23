#[cfg(target_os = "zkvm")]
use core::arch::asm;

/// Compresses one expanded 64-word SHA-256 schedule into the eight-word state in place.
/// Words have SHA-256 numeric semantics; padding and final big-endian encoding belong to the
/// caller.
///
/// # Safety
///
/// `w` must reference 64 initialized u32 words and `state` eight initialized, writable u32 words.
/// Both must be four-byte aligned with disjoint ranges.
#[allow(unused_variables)]
#[no_mangle]
pub unsafe extern "C" fn syscall_sha256_compress(w: *mut [u32; 64], state: *mut [u32; 8]) {
    #[cfg(target_os = "zkvm")]
    unsafe {
        asm!(
            "ecall",
            in("t0") crate::syscalls::SHA_COMPRESS as usize,
            in("a0") w,
            in("a1") state,
        );
    }
    #[cfg(not(target_os = "zkvm"))]
    unreachable!()
}
