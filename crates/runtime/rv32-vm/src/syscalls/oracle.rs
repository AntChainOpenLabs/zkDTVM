use abi::OracleId;

use super::{io::read_payload, GuestCallContext};
use crate::RunError;

pub(super) fn execute(
    context: &mut impl GuestCallContext,
    packed: u32,
    pointer: u32,
) -> Result<Option<u32>, RunError> {
    let (id, len) = OracleId::unpack_arg0(packed)
        .ok_or(RunError::InvalidSyscallUsage(abi::syscalls::HINT_ORACLE.into()))?;
    let payload = read_payload(context, pointer, len.into())?;
    let reply = curves::oracle::eval_oracle(id, &payload).map_err(RunError::Oracle)?;
    for frame in reply.rev() {
        context.push_input_front(frame);
    }
    Ok(None)
}
