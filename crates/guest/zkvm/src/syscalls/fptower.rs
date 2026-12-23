#[cfg(target_os = "zkvm")]
use core::arch::asm;

// All Fp/Fp2 operations overwrite x and only read y. The ABI owns syscall numbers.
macro_rules! field_syscalls {
    ($($(#[$doc:meta])* $name:ident => $code:ident),* $(,)?) => {$(
        $(#[$doc])*
        /// # Safety
        ///
        /// Both operands use four-byte-aligned initialized u32 storage; x is writable and y is read-only.
        /// The result replaces x. Input encodings and output widths are fixed by this syscall.
        /// The operands may be identical: the machine reads both before writing `x`.
        #[allow(unused_variables)]
        #[no_mangle]
        pub unsafe extern "C" fn $name(x: *mut u32, y: *const u32) {
            #[cfg(target_os = "zkvm")]
            unsafe {
                asm!("ecall", in("t0") crate::syscalls::$code as usize, in("a0") x, in("a1") y);
            }
            #[cfg(not(target_os = "zkvm"))]
            unreachable!()
        }
    )*};
}

field_syscalls! {
    /// Add BLS12381 base-field operands, each 12 little-endian words.
    syscall_bls12381_fp_addmod => BLS12381_FP_ADD,
    /// Subtract BLS12381 base-field operands, each 12 little-endian words.
    syscall_bls12381_fp_submod => BLS12381_FP_SUB,
    /// Multiply BLS12381 base-field operands, each 12 little-endian words.
    syscall_bls12381_fp_mulmod => BLS12381_FP_MUL,
    /// Add BLS12381 Fp2 operands, each 24 words: c0 then c1, each 12 little-endian words.
    syscall_bls12381_fp2_addmod => BLS12381_FP2_ADD,
    /// Subtract BLS12381 Fp2 operands, each 24 words: c0 then c1, each 12 little-endian words.
    syscall_bls12381_fp2_submod => BLS12381_FP2_SUB,
    /// Multiply BLS12381 Fp2 operands, each 24 words: c0 then c1, each 12 little-endian words.
    syscall_bls12381_fp2_mulmod => BLS12381_FP2_MUL,
    /// Add BN254 base-field operands, each 8 little-endian words.
    syscall_bn254_fp_addmod => BN254_FP_ADD,
    /// Subtract BN254 base-field operands, each 8 little-endian words.
    syscall_bn254_fp_submod => BN254_FP_SUB,
    /// Multiply BN254 base-field operands, each 8 little-endian words.
    syscall_bn254_fp_mulmod => BN254_FP_MUL,
    /// Add BN254 Fp2 operands, each 16 words: c0 then c1, each 8 little-endian words.
    syscall_bn254_fp2_addmod => BN254_FP2_ADD,
    /// Subtract BN254 Fp2 operands, each 16 words: c0 then c1, each 8 little-endian words.
    syscall_bn254_fp2_submod => BN254_FP2_SUB,
    /// Multiply BN254 Fp2 operands, each 16 words: c0 then c1, each 8 little-endian words.
    syscall_bn254_fp2_mulmod => BN254_FP2_MUL,
}
