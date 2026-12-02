// Syscall state, memory and event conventions adapted from SP1; comparison reference:
// https://github.com/succinctlabs/sp1/blob/38f0f143dece864e8bffafad64196a924f190336/crates/core/executor/src/syscalls/precompiles/keccak256/permute.rs

use crate::syscalls::{GuestCallContext, Syscall, SyscallCode};

use tiny_keccak::keccakf;

pub(crate) const STATE_SIZE: usize = 25;

// The permutation state is 25 u64's.  Our word size is 32 bits, so it is 50 words.
pub const STATE_NUM_WORDS: usize = STATE_SIZE * 2;

pub(crate) struct Keccak256PermuteSyscall;

impl Syscall for Keccak256PermuteSyscall {
    fn execute<C: GuestCallContext>(
        &self,
        rt: &mut C,
        syscall_code: SyscallCode,
        arg1: u32,
        arg2: u32,
    ) -> Result<Option<u32>, crate::RunError> {
        let state_ptr = arg1;
        crate::memory::check_word_span(state_ptr, STATE_NUM_WORDS)?;
        if arg2 != 0 {
            return Err(crate::RunError::InvalidSyscallUsage(u64::from(syscall_code.syscall_id())));
        }

        if rt.try_fixed_words(syscall_code, arg1, arg2) {
            return Ok(None);
        }

        let state_values = rt.read_words_untraced(state_ptr, STATE_NUM_WORDS);
        let mut state: [u64; STATE_SIZE] = std::array::from_fn(|i| {
            u64::from(state_values[2 * i]) | (u64::from(state_values[2 * i + 1]) << 32)
        });
        keccakf(&mut state);

        // Keep the entry snapshot in the event and write one clock after that snapshot.

        let values_to_write: [u32; STATE_NUM_WORDS] =
            std::array::from_fn(|i| (state[i / 2] >> (32 * (i % 2))) as u32);
        rt.mw_slice(state_ptr, &values_to_write);
        rt.record_words(&[&state_values, &values_to_write]);

        Ok(None)
    }
}
