use rv32::execution::{RunOutcome, RunRequest};

use super::{CallHeader, PortableRam, WindowGuest};
use crate::{CapturePolicy, ExecutionConfig, Image, RunError, WitnessCapture};

pub(crate) fn execute<C: CapturePolicy>(
    image: &Image,
    guest: &mut WindowGuest<PortableRam<'_>, ExecutionConfig, C>,
    mut call: impl FnMut(CallHeader),
) -> Result<(), RunError> {
    loop {
        guest.allowance(1)?;
        if let Some(call_edge) = guest.edge(image)?.and_then(|edge| edge.call) {
            call(call_edge.header);
        }
        if guest.pc() == 0
            || guest.pc().wrapping_sub(image.pc_base) as usize / 4 == image.instructions.len()
        {
            return Ok(());
        }
    }
}

pub(crate) fn recorded(
    image: &Image,
    request: RunRequest,
    context: ExecutionConfig,
) -> Result<(RunOutcome, Vec<CallHeader>, Vec<u32>), RunError> {
    let mut guest = WindowGuest::<_, _, WitnessCapture>::new(
        PortableRam::new(image),
        context,
        image.pc_start,
        request,
    );
    let mut calls = Vec::new();
    execute(image, &mut guest, |call| calls.push(call))?;
    let words = guest.take_precompiles();
    Ok((guest.finish().0, calls, words))
}
