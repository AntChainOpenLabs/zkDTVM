//! Inspect execution with the portable window runner used by the prover.

use rv32_vm::{ExecutionConfig, Image, SnapshotCapture};
use serde::Serialize;
use std::{collections::BTreeMap, sync::Arc};

#[derive(Serialize)]
pub struct CaptureStats {
    pub start_pc: u32,
    pub next_pc: u32,
    pub cpu_events: u32,
    pub guest_calls: BTreeMap<String, usize>,
    pub hint_imports: usize,
    pub instruction_ram_accesses: u32,
}

pub fn inspect(image: Image) -> Result<Vec<CaptureStats>, String> {
    let runner = aot::runner::WindowRunner::portable(Arc::new(image), 16);
    let mut output = Vec::new();
    runner.capture::<SnapshotCapture, _>(
        Default::default(),
        ExecutionConfig::default(),
        |window| {
            let mut guest_calls = BTreeMap::new();
            for call in &window.calls {
                *guest_calls.entry(call.header.code.to_string()).or_default() += 1;
            }
            output.push(CaptureStats {
                start_pc: window.start.pc,
                next_pc: window.end.pc,
                cpu_events: window.counts.cpu_rows,
                guest_calls,
                hint_imports: window.calls.iter().filter(|call| call.import.is_some()).count(),
                instruction_ram_accesses: window.counts.ram.into_iter().sum(),
            });
            Ok(())
        },
    )?;
    Ok(output)
}
