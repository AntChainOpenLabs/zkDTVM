#[cfg(target_os = "zkvm")]
use core::arch::asm;

/// Applies `Keccak-f[1600]` in place to a 200-byte state (25 u64 lanes / 50 u32 words).
/// This is a permutation; a Keccak256 hash also needs absorb, padding, and squeeze.
///
/// # Safety
///
/// `state` must reference 200 initialized writable bytes aligned to four bytes.
#[allow(unused_variables)]
#[no_mangle]
pub unsafe extern "C" fn syscall_keccak_permute(state: *mut [u64; 25]) {
    #[cfg(target_os = "zkvm")]
    unsafe {
        asm!(
            "ecall",
            in("t0") crate::syscalls::KECCAK_PERMUTE as usize,
            in("a0") state,
            in("a1") 0usize
        );
    }

    #[cfg(not(target_os = "zkvm"))]
    unreachable!()
}
