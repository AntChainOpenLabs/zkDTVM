#[cfg(target_os = "zkvm")]
use core::arch::asm;

/// Expands a SHA-256 schedule in place: reads w[0..16], writes w[16..64].
/// The first 16 numeric words decode the message block's bytes in big-endian order.
///
/// # Safety
///
/// `w` must reference 64 initialized writable u32 words, aligned to four bytes.
#[allow(unused_variables)]
#[no_mangle]
pub unsafe extern "C" fn syscall_sha256_extend(w: *mut [u32; 64]) {
    #[cfg(target_os = "zkvm")]
    unsafe {
        asm!(
            "ecall",
            in("t0") crate::syscalls::SHA_EXTEND as usize,
            in("a0") w,
            in("a1") 0usize
        );
    }

    #[cfg(not(target_os = "zkvm"))]
    unreachable!()
}
