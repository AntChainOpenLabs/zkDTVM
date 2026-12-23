#[cfg(target_os = "zkvm")]
use core::arch::asm;

/// Multiplication operation between a 256-bit and a 2048-bit unsigned integer.
///
/// The low 2048-bit result is written to the `lo` pointer, and the high 256-bit overflow is written
/// to the `hi` pointer.
///
/// # Safety
///
/// All pointers must be four-byte aligned. `a` and `b` are initialized arrays of
/// 8 and 64 words. `lo` and `hi` are writable arrays of 64 and 8 words with disjoint
/// output ranges.
#[allow(unused_variables)]
#[no_mangle]
pub unsafe extern "C" fn syscall_u256x2048_mul(
    a: *const [u32; 8],
    b: *const [u32; 64],
    lo: *mut [u32; 64],
    hi: *mut [u32; 8],
) {
    #[cfg(target_os = "zkvm")]
    unsafe {
        asm!(
            "ecall",
            in("t0") crate::syscalls::U256XU2048_MUL as usize,
            in("a0") a,
            in("a1") b,
            in("a2") lo,
            in("a3") hi,
        );
    }

    #[cfg(not(target_os = "zkvm"))]
    unreachable!()
}
