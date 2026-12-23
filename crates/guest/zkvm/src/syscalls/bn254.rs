#[cfg(target_os = "zkvm")]
use core::arch::asm;

/// Adds two Bn254 points.
///
/// The result is stored in the first point.
///
/// # Safety
///
/// Both pointers address initialized, four-byte-aligned arrays of 16 u32 words:
/// x then y, with each coordinate encoded in little-endian words. `p` is writable and
/// `q` is readable. The points are valid and have distinct x coordinates modulo the prime;
/// distinct points P and -P still require the complete high-level addition path.
#[allow(unused_variables)]
#[no_mangle]
pub unsafe extern "C" fn syscall_bn254_add(p: *mut [u32; 16], q: *const [u32; 16]) {
    #[cfg(target_os = "zkvm")]
    unsafe {
        asm!(
            "ecall",
            in("t0") crate::syscalls::BN254_ADD as usize,
            in("a0") p,
            in("a1") q,
        );
    }

    #[cfg(not(target_os = "zkvm"))]
    unreachable!()
}

/// Double the Bn254 point and write the result back to `p`.
///
/// # Safety
///
/// The caller must ensure that `p` is valid pointer to data that is aligned along a four byte
/// boundary, containing a valid finite point as LE x then LE y, with a nonzero doubling
/// denominator.
#[allow(unused_variables)]
#[no_mangle]
pub unsafe extern "C" fn syscall_bn254_double(p: *mut [u32; 16]) {
    #[cfg(target_os = "zkvm")]
    unsafe {
        asm!(
            "ecall",
            in("t0") crate::syscalls::BN254_DOUBLE as usize,
            in("a0") p,
            in("a1") 0usize,
        );
    }

    #[cfg(not(target_os = "zkvm"))]
    unreachable!()
}
