use super::{GuestCallContext, Syscall, SyscallCode};

pub(crate) struct CommitSyscall;

impl Syscall for CommitSyscall {
    fn execute<C: GuestCallContext>(
        &self,
        ctx: &mut C,
        _: SyscallCode,
        word_idx: u32,
        public_values_digest_word: u32,
    ) -> Result<Option<u32>, crate::RunError> {
        ctx.commit(word_idx, public_values_digest_word);

        Ok(None)
    }
}
