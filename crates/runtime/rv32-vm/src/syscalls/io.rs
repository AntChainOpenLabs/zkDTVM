use super::GuestCallContext;
use crate::RunError;

pub(super) fn read_payload(
    context: &mut impl GuestCallContext,
    pointer: u32,
    len: u32,
) -> Result<Vec<u8>, RunError> {
    crate::memory::check_byte_span(pointer, len)?;
    context.reserve_host_write(len as usize)?;
    Ok((0..len).map(|offset| context.byte(pointer + offset)).collect())
}

pub(super) fn public_write(
    context: &mut impl GuestCallContext,
    pointer: u32,
    len: u32,
) -> Result<Option<u32>, RunError> {
    let bytes = read_payload(context, pointer, len)?;
    context.append_public_output(&bytes);
    Ok(None)
}

pub(super) fn debug_write(
    context: &mut impl GuestCallContext,
    pointer: u32,
    len: u32,
) -> Result<Option<u32>, RunError> {
    let bytes = read_payload(context, pointer, len)?;
    let text = core::str::from_utf8(&bytes)
        .map_err(|_| RunError::InvalidSyscallUsage(abi::syscalls::DEBUG_WRITE.into()))?;
    let complete = context.process_text_write(1, text);
    if !complete.is_empty() {
        context.write_host(1, complete.as_bytes());
    }
    Ok(None)
}
