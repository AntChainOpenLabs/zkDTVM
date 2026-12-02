// Memory-access and event conventions adapted from SP1; comparison reference:
// https://github.com/succinctlabs/sp1/blob/38f0f143dece864e8bffafad64196a924f190336/crates/core/executor/src/syscalls/precompiles/u256x2048_mul.rs
use crate::{
    syscalls::{GuestCallContext, Syscall, SyscallCode},
    ArchitecturalRegister::{X12, X13},
};

const U256_NUM_WORDS: usize = 8;
const U2048_NUM_WORDS: usize = 64;

pub(crate) struct U256xU2048MulSyscall;

impl Syscall for U256xU2048MulSyscall {
    fn execute<C: GuestCallContext>(
        &self,
        rt: &mut C,
        _: SyscallCode,
        arg1: u32,
        arg2: u32,
    ) -> Result<Option<u32>, crate::RunError> {
        let a_ptr = arg1;
        let b_ptr = arg2;

        let lo_ptr = rt.register(X12);
        let hi_ptr = rt.register(X13);
        crate::memory::check_word_span(a_ptr, U256_NUM_WORDS)?;
        crate::memory::check_word_span(b_ptr, U2048_NUM_WORDS)?;
        crate::memory::check_word_span(lo_ptr, U2048_NUM_WORDS)?;
        crate::memory::check_word_span(hi_ptr, U256_NUM_WORDS)?;

        let a: [u32; U256_NUM_WORDS] = core::array::from_fn(|i| rt.mr(a_ptr + 4 * i as u32));
        let b: [u32; U2048_NUM_WORDS] = core::array::from_fn(|i| rt.mr(b_ptr + 4 * i as u32));
        let mut product = [0u32; U256_NUM_WORDS + U2048_NUM_WORDS];
        for (i, a) in a.into_iter().enumerate() {
            let mut carry = 0;
            for (b, out) in b.into_iter().zip(&mut product[i..i + U2048_NUM_WORDS]) {
                let sum = u64::from(a) * u64::from(b) + u64::from(*out) + carry;
                *out = sum as u32;
                carry = sum >> 32;
            }
            product[i + U2048_NUM_WORDS] = carry as u32;
        }
        let (lo, hi) = product.split_at(U2048_NUM_WORDS);
        rt.mw_slice(lo_ptr, lo);
        rt.mw_slice(hi_ptr, hi);
        rt.record_words(&[&a, &b, lo, hi]);

        Ok(None)
    }
}
