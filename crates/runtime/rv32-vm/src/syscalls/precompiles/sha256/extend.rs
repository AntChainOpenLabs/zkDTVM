use crate::syscalls::{GuestCallContext, Syscall, SyscallCode};
use ::protocol::sha256::schedule_word;

pub(crate) struct Sha256ExtendSyscall;

impl Syscall for Sha256ExtendSyscall {
    fn execute<C: GuestCallContext>(
        &self,
        rt: &mut C,
        syscall_code: SyscallCode,
        arg1: u32,
        arg2: u32,
    ) -> Result<Option<u32>, crate::RunError> {
        let w_ptr = arg1;
        crate::memory::check_word_span(w_ptr, 64)?;
        if arg2 != 0 {
            return Err(crate::RunError::InvalidSyscallUsage(u64::from(syscall_code.syscall_id())));
        }

        if rt.try_fixed_words(syscall_code, arg1, arg2) {
            return Ok(None);
        }

        let mut schedule = [0; 64];
        for (i, word) in schedule[..16].iter_mut().enumerate() {
            *word = rt.read_word_untraced(w_ptr + 4 * i as u32);
        }
        for i in 16..64 {
            let [a, b, c, d] = [15, 2, 16, 7].map(|offset| rt.mr(w_ptr + 4 * (i - offset) as u32));
            schedule[i] = schedule_word(a, b, c, d);
            rt.mw(w_ptr + 4 * i as u32, schedule[i]);
        }
        rt.record_words(&[&schedule]);

        Ok(None)
    }
}
