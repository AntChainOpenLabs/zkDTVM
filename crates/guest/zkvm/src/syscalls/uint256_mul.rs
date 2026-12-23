#[cfg(target_os = "zkvm")]
use core::arch::asm;

/// Multiplies two LE 256-bit integers, reduces by the supplied modulus, and overwrites `x`.
/// A zero modulus selects the low 256 bits of the product.
///
/// # Safety
///
/// The caller must ensure that `x` holds 8 words and `y_and_modulus` holds the 8-word multiplier
/// followed by the 8-word modulus, all initialized LE limbs. Both pointers must be aligned to a
/// four-byte boundary and `x` must be writable. The inputs are read before `x` is overwritten.
#[allow(unused_variables)]
#[no_mangle]
pub unsafe extern "C" fn syscall_uint256_mulmod(x: *mut [u32; 8], y_and_modulus: *const [u32; 16]) {
    #[cfg(target_os = "zkvm")]
    unsafe {
        asm!(
            "ecall",
            in("t0") crate::syscalls::UINT256_MUL as usize,
            in("a0") x,
            in("a1") y_and_modulus,
        );
    }

    #[cfg(not(target_os = "zkvm"))]
    unreachable!()
}
