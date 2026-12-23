#[cfg(target_os = "zkvm")]
use core::arch::asm;

/// Adds two Bls12381 points.
///
/// The result is stored in the first point.
///
/// # Safety
///
/// Both pointers address initialized, four-byte-aligned arrays of 24 u32 words:
/// x then y, with each coordinate encoded in little-endian words. `p` is writable and
/// `q` is readable. The points are valid and have distinct x coordinates modulo the prime;
/// distinct points P and -P still require the complete high-level addition path.
#[allow(unused_variables)]
#[no_mangle]
pub unsafe extern "C" fn syscall_bls12381_add(p: *mut [u32; 24], q: *const [u32; 24]) {
    #[cfg(target_os = "zkvm")]
    unsafe {
        asm!(
            "ecall",
            in("t0") crate::syscalls::BLS12381_ADD as usize,
            in("a0") p,
            in("a1") q,
        );
    }

    #[cfg(not(target_os = "zkvm"))]
    unreachable!()
}

/// Double the Bls12381 point and write the result back to `p`.
///
/// # Safety
///
/// The caller must ensure that `p` is valid pointer to data that is aligned along a four byte
/// boundary, containing a valid finite point as LE x then LE y, with a nonzero doubling
/// denominator.
#[allow(unused_variables)]
#[no_mangle]
pub unsafe extern "C" fn syscall_bls12381_double(p: *mut [u32; 24]) {
    #[cfg(target_os = "zkvm")]
    unsafe {
        asm!(
            "ecall",
            in("t0") crate::syscalls::BLS12381_DOUBLE as usize,
            in("a0") p,
            in("a1") 0usize,
        );
    }
    #[cfg(not(target_os = "zkvm"))]
    unreachable!()
}
