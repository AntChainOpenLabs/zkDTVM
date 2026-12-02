// Memory-access and event conventions adapted from SP1; comparison reference:
// https://github.com/succinctlabs/sp1/blob/38f0f143dece864e8bffafad64196a924f190336/crates/core/executor/src/syscalls/precompiles/uint256.rs
use curves::uint256::mul_mod;

use abi::consts::WORD_BYTES;

use crate::syscalls::{GuestCallContext, Syscall, SyscallCode};

const U256_NUM_WORDS: usize = 8;

pub(crate) struct Uint256MulSyscall;

impl Syscall for Uint256MulSyscall {
    fn execute<C: GuestCallContext>(
        &self,
        rt: &mut C,
        syscall_code: SyscallCode,
        arg1: u32,
        arg2: u32,
    ) -> Result<Option<u32>, crate::RunError> {
        let x_ptr = arg1;
        let y_ptr = arg2;
        crate::memory::check_word_span(x_ptr, U256_NUM_WORDS)?;
        crate::memory::check_word_span(y_ptr, 2 * U256_NUM_WORDS)?;

        if rt.try_fixed_words(syscall_code, arg1, arg2) {
            return Ok(None);
        }

        // First read the words for the x value. We can read a read_words_untraced here because we
        // write the computed result to x later.
        let x = rt.read_words_untraced(x_ptr, U256_NUM_WORDS);

        // Read the y value.
        let y = rt.mr_slice(y_ptr, U256_NUM_WORDS);

        // The modulus is stored after the y value. We increment the pointer by the number of words.
        let modulus_ptr = y_ptr + U256_NUM_WORDS as u32 * WORD_BYTES as u32;
        let modulus = rt.mr_slice(modulus_ptr, U256_NUM_WORDS);

        let result = mul_mod(
            x.as_slice().try_into().unwrap(),
            y.as_slice().try_into().unwrap(),
            modulus.as_slice().try_into().unwrap(),
        );

        rt.mw_slice(x_ptr, &result);
        rt.record_words(&[&x, &y, &modulus, &result]);

        Ok(None)
    }
}
