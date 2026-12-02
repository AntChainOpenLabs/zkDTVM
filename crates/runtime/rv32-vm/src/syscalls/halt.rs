use super::{GuestCallContext, Syscall, SyscallCode};

pub(crate) struct HaltSyscall;

impl Syscall for HaltSyscall {
    fn execute<C: GuestCallContext>(
        &self,
        ctx: &mut C,
        _: SyscallCode,
        exit_code: u32,
        _: u32,
    ) -> Result<Option<u32>, crate::RunError> {
        ctx.set_next_pc(0);
        ctx.set_exit_code(exit_code);
        Ok(None)
    }
}
