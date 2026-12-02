use crate::syscalls::{GuestCallContext, Syscall, SyscallCode};

use ::protocol::sha256::{compression_round, SHA_COMPRESS_K};

pub(crate) struct Sha256CompressSyscall;

impl Syscall for Sha256CompressSyscall {
    fn execute<C: GuestCallContext>(
        &self,
        rt: &mut C,
        syscall_code: SyscallCode,
        arg1: u32,
        arg2: u32,
    ) -> Result<Option<u32>, crate::RunError> {
        let w_ptr = arg1;
        let h_ptr = arg2;
        crate::memory::check_word_span(w_ptr, 64)?;
        crate::memory::check_word_span(h_ptr, 8)?;

        if rt.try_fixed_words(syscall_code, arg1, arg2) {
            return Ok(None);
        }

        let initial = core::array::from_fn(|i| rt.read_word_untraced(h_ptr + 4 * i as u32));
        let mut state = initial;
        let mut schedule = [0; 64];
        for (i, (word, constant)) in schedule.iter_mut().zip(SHA_COMPRESS_K).enumerate() {
            *word = rt.mr(w_ptr + 4 * i as u32);
            compression_round(&mut state, *word, constant);
        }
        let output: [u32; 8] = core::array::from_fn(|i| initial[i].wrapping_add(state[i]));
        rt.mw_slice(h_ptr, &output);
        rt.record_words(&[&schedule, &initial, &output]);

        Ok(None)
    }
}
