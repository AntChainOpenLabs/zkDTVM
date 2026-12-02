use super::{GuestCallContext, Syscall, SyscallCode};

pub(crate) struct HintLenSyscall;

impl Syscall for HintLenSyscall {
    fn execute<C: GuestCallContext>(
        &self,
        ctx: &mut C,
        _: SyscallCode,
        _arg1: u32,
        _arg2: u32,
    ) -> Result<Option<u32>, crate::RunError> {
        // Oversized frame lengths truncate here, but HINT_READ compares the original usize
        // length before consuming the frame; address-span limits are checked separately.
        Ok(Some(ctx.hint_len()))
    }
}

pub(crate) struct HintReadSyscall;

impl Syscall for HintReadSyscall {
    fn execute<C: GuestCallContext>(
        &self,
        ctx: &mut C,
        _: SyscallCode,
        ptr: u32,
        len: u32,
    ) -> Result<Option<u32>, crate::RunError> {
        ctx.read_hint(ptr, len)?;
        Ok(None)
    }
}

/// Validate once, before consuming input or writing any memory. Empty chunks remain legal.
pub(crate) fn validate_hint(
    input_len: Option<usize>,
    address: u32,
    len: u32,
) -> Result<(), crate::RunError> {
    validate_hint_frame(input_len, address, len)?;
    if len != 0 {
        crate::memory::check_word_span(address, (len as usize).div_ceil(4))?;
    }
    Ok(())
}

/// Validate frame length and four-byte destination alignment before consuming input.
/// An aligned zero-length frame is valid without dereferencing its destination;
/// `None` denotes EOF and is different from `Some(0)`. Nonempty memory bounds belong to each
/// backend.
fn validate_hint_frame(
    input_len: Option<usize>,
    address: u32,
    len: u32,
) -> Result<(), crate::RunError> {
    if input_len != Some(len as usize) || !address.is_multiple_of(4) {
        return Err(crate::RunError::InvalidSyscallUsage(u64::from(
            SyscallCode::HINT_READ.syscall_id(),
        )));
    }
    Ok(())
}
