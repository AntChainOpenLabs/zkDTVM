use std::{
    io,
    sync::{Arc, Mutex},
    time::Instant,
};

use rv32::execution::{HostServices, RunOutcome, RunRequest};
use rv32_vm::{CapturePolicy, Image, PortableRam, WindowGuest};

use super::{boundary, close, record_edge, CompletedWindow, WindowWords};
use crate::window::WindowCounts;

pub(super) fn capture<C, H>(
    image: &Image,
    window_steps: u32,
    request: RunRequest,
    host: H,
    mut publish: impl FnMut(CompletedWindow) -> Result<(), String>,
) -> Result<(RunOutcome, Instant), String>
where
    C: CapturePolicy,
    H: HostServices<Error = io::Error>,
{
    let mut guest =
        WindowGuest::<_, _, C>::new(PortableRam::new(image), host, image.pc_start, request);
    let mut start = boundary(&guest);
    let mut words = WindowWords::borrow(&Arc::new(Mutex::new(Vec::new())));
    let mut calls = Vec::new();
    let mut counts = WindowCounts::default();
    let mut microsteps = 0;
    while !guest.is_halted() {
        if boundary(&guest).step - start.step == window_steps {
            let window =
                close(&mut guest, start, &mut words, &mut calls, &mut counts, &mut microsteps);
            start = window.end;
            publish(window)?;
        }
        guest.allowance(1).map_err(|error| error.to_string())?;
        if let Some(edge) = guest.edge(image).map_err(|error| error.to_string())? {
            record_edge(edge, &mut words.words, &mut calls, &mut counts, &mut microsteps);
        }
    }
    let halted = Instant::now();
    if boundary(&guest).step != start.step {
        publish(close(&mut guest, start, &mut words, &mut calls, &mut counts, &mut microsteps))?;
    }
    Ok((guest.finish().0, halted))
}
