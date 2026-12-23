//! Inspect execution with the portable window runner used by the prover.

use aot::runner::rv64::Program;
use rv64_vm::{syscalls::SyscallCode, ExecutionConfig, Image};
use serde::Serialize;
use std::{collections::BTreeMap, sync::Arc};

/// CPU output for the device witness parity test.
#[doc(hidden)]
#[allow(clippy::type_complexity)]
pub fn blake2f_round_cpu_reference(
    calls: &[(u32, [u64; 16], [u64; 16], u32)],
) -> Result<(Vec<rv64::witness::Blake2fSegment>, usize, Vec<u8>, Vec<u8>, Vec<u32>), &'static str> {
    use rv64_air::numeric::blake2f;

    let calls = calls
        .iter()
        .map(|&(step, state, message, rounds)| {
            blake2f::Call::from_capture(step, 0x1000, rounds.into(), state, message, state)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let (segments, rows) = blake2f::build_round_segments(&[&calls])?;
    let (planes, counts) = blake2f::packed_round_planes(&segments, rows, true);
    let bins = counts.expect("byte collection requested").into_native_bins();
    Ok((segments, rows, planes.widths, planes.data, bins))
}

#[derive(Serialize)]
pub struct CaptureStats {
    pub start_pc: u64,
    pub next_pc: u64,
    pub cpu_events: u32,
    pub guest_calls: BTreeMap<String, usize>,
    pub hint_imports: usize,
    pub instruction_ram_accesses: u32,
}

pub fn inspect(image: Image, initial_memory: Vec<(u64, u64)>) -> Result<Vec<CaptureStats>, String> {
    const LOG_WINDOW_CAPACITY: usize = 16;

    let runner = Program::portable(Arc::new(image), initial_memory.into(), LOG_WINDOW_CAPACITY);
    let mut windows = Vec::new();
    runner.execute(Default::default(), ExecutionConfig::default(), |window| {
        let mut guest_calls = BTreeMap::new();
        for header in &window.calls.headers {
            let code = SyscallCode::try_from_u32(header.selector).ok_or("unknown RV64 syscall")?;
            *guest_calls.entry(code.to_string()).or_default() += 1;
        }
        windows.push(CaptureStats {
            start_pc: window.start.pc,
            next_pc: window.end.pc,
            cpu_events: window.counts.cpu_rows,
            guest_calls,
            hint_imports: window.calls.imports.len(),
            instruction_ram_accesses: window.counts.ram.into_iter().sum(),
        });
        Ok(())
    })?;
    Ok(windows)
}
