//! Fixed-window capture for RV64. Both engines publish the same replay inputs.
use super::WindowWords;
use crate::window::{self, ExecutorWindow, WindowBoundary, WindowCounts, WINDOW_STEPS};
use rv64::{
    execution::{HostServices, RunOutcome, RunRequest},
    semantics,
    syscalls::SyscallCode,
    Image, Inst, Opcode, Operands, RunError, ValueSource,
};
use rv64_vm::rv64::{Calls, CaptureStorage, CapturedRun, Memory, PortableRam, Services};
use std::{
    io,
    sync::{Arc, Mutex},
    time::Instant,
};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use super::native;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use native::Ram;

pub struct Captured<C> {
    pub start: WindowBoundary,
    pub end: WindowBoundary,
    pub counts: WindowCounts,
    pub old_words: WindowWords,
    pub calls: C,
}

pub struct Program {
    engine: Engine,
}

enum Engine {
    Portable {
        image: Arc<Image>,
        initial: Arc<[(u64, u64)]>,
        steps: u32,
        words_pool: Arc<Mutex<Vec<Vec<u64>>>>,
    },
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    Native(native::Program),
}

impl Program {
    /// Low RAM, shared and private protection maps, and the import bitmap.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub const RESIDENT_BYTES: usize = super::native::RESIDENT_BYTES;

    /// Leave room for the extra CPU row of each two-row guest call.
    pub fn portable(image: Arc<Image>, memory: Arc<[(u64, u64)]>, log_capacity: usize) -> Self {
        let steps = 1 << log_capacity.saturating_sub(1).min(WINDOW_STEPS.ilog2() as usize);
        let words_pool = Arc::new(Mutex::new(Vec::new()));
        Self { engine: Engine::Portable { image, initial: memory, steps, words_pool } }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub fn prepare(
        image: Arc<Image>,
        identity: [u8; 32],
        memory: &[(u64, u64)],
        cache: &std::path::Path,
    ) -> Result<Self, String> {
        let program = native::Program::prepare(image, identity, memory, cache)?;
        Ok(Self { engine: Engine::Native(program) })
    }

    pub fn image(&self) -> &Image {
        match &self.engine {
            Engine::Portable { image, .. } => image,
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            Engine::Native(program) => program.image(),
        }
    }

    pub fn execute<H: HostServices<Error = io::Error>>(
        &self,
        request: RunRequest,
        host: H,
        publish: impl FnMut(Captured<Calls>) -> Result<(), String>,
    ) -> Result<(RunOutcome, Instant), String> {
        self.execute_with_storage(request, host, CaptureStorage::default, publish)
            .map(|(run, halt)| (run.outcome, halt))
    }

    /// Reserve the RAM map for the request and a separate owner for each
    /// snapshot. Publication transfers the snapshot credit to replay.
    pub fn execute_with_storage<H: HostServices<Error = io::Error>>(
        &self,
        request: RunRequest,
        host: H,
        storage: impl Fn() -> CaptureStorage,
        publish: impl FnMut(Captured<Calls>) -> Result<(), String>,
    ) -> Result<(CapturedRun, Instant), String> {
        let limit = request.policy.max_cycles;
        let steps = match &self.engine {
            Engine::Portable { steps, .. } => *steps,
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            Engine::Native(_) => WINDOW_STEPS,
        };
        let mut services = Services::with_storage(request, host, storage(), storage());
        let (cycles, halt) = self.capture_with(
            limit,
            storage(),
            || {
                let mut credit = storage();
                credit.charge(steps as usize * size_of::<u64>()).map_err(|e| e.to_string())?;
                Ok(Calls { storage: credit, ..Default::default() })
            },
            |step, registers, memory, calls| {
                services
                    .execute(step, registers, memory, calls)
                    .map_err(|e| format!("RV64 step {step} selector {:#x}: {e}", registers[5]))
            },
            publish,
        )?;
        Ok((services.finish(cycles), halt))
    }

    pub fn capture<C: Default>(
        &self,
        max_cycles: Option<u64>,
        call: impl FnMut(u32, &mut [u64; 32], &mut dyn Memory, &mut C) -> Result<bool, String>,
        publish: impl FnMut(Captured<C>) -> Result<(), String>,
    ) -> Result<(u64, Instant), String> {
        self.capture_with(max_cycles, CaptureStorage::default(), || Ok(C::default()), call, publish)
    }

    fn capture_with<C>(
        &self,
        max_cycles: Option<u64>,
        storage: CaptureStorage,
        mut begin: impl FnMut() -> Result<C, String>,
        mut call: impl FnMut(u32, &mut [u64; 32], &mut dyn Memory, &mut C) -> Result<bool, String>,
        mut publish: impl FnMut(Captured<C>) -> Result<(), String>,
    ) -> Result<(u64, Instant), String> {
        let (image, mut memory, steps, pool) = match &self.engine {
            Engine::Portable { image, initial, steps, words_pool } => {
                (image, PortableRam::with_storage(initial, storage)?, *steps, words_pool)
            }
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            Engine::Native(program) => {
                return program.capture(
                    max_cycles,
                    storage,
                    begin,
                    |step, regs, ram, calls| call(step, regs, ram, calls),
                    publish,
                );
            }
        };
        let mut state = ExecutorWindow { pc: u64::from(image.pc_start), ..Default::default() };
        let mut step = 1u32;
        loop {
            let start = WindowBoundary { pc: state.pc, step, registers: state.registers };
            let mut calls = begin()?;
            let mut words = WindowWords::borrow(pool, steps);
            let mut counts = WindowCounts::default();
            let mut halted_at = None;
            while step - start.step < steps {
                let cycles = u64::from(step - 1);
                if max_cycles.is_some_and(|n| cycles >= n) {
                    return Err(RunError::ExceededCycleLimit(cycles).to_string());
                }
                let next = step
                    .checked_add(1)
                    .ok_or_else(|| RunError::ExecutionTimeExhausted.to_string())?;
                if state.pc & 3 != 0 {
                    return Err(RunError::MisalignedInstruction(state.pc).to_string());
                }
                let offset =
                    state.pc.checked_sub(u64::from(image.pc_base)).ok_or("PC below ROM")?;
                let inst = image
                    .instructions
                    .get(usize::try_from(offset / 4).map_err(|_| "PC above ROM")?)
                    .ok_or("PC above ROM")?;
                if inst.kind == Opcode::ECALL {
                    let selector = state.registers[5];
                    let halt = call(step, &mut state.registers, &mut memory, &mut calls)?;
                    if selector == SyscallCode::U256XU2048_MUL as u64 {
                        counts.cpu_rows += 1;
                    }
                    if halt {
                        state.pc = 0;
                        halted_at = Some(Instant::now());
                        step = next;
                        break;
                    }
                    state.pc = state.pc.checked_add(4).ok_or("PC above ROM")?;
                } else {
                    edge(*inst, &mut state, &mut memory, &mut counts, &mut words.words)
                        .map_err(|e| e.to_string())?;
                }
                step = next;
            }
            counts.cpu_rows += step - start.step;
            let end = WindowBoundary { pc: state.pc, step, registers: state.registers };
            publish(Captured { start, end, counts, old_words: words, calls })?;
            if let Some(halt) = halted_at {
                return Ok((u64::from(step - 1), halt));
            }
        }
    }
}

pub(super) fn edge(
    inst: Inst,
    state: &mut ExecutorWindow,
    memory: &mut impl Memory,
    counts: &mut WindowCounts,
    words: &mut Vec<u64>,
) -> Result<(), RunError> {
    use semantics::{alu, branch, cell_address, load, sext, store};
    let registers = &mut state.registers;
    let read = |source| match source {
        ValueSource::Immediate(value) => sext(value),
        ValueSource::Register(reg) => registers[reg as usize],
    };
    let pc = state.pc;
    let mut next = pc.checked_add(4).ok_or(RunError::Unimplemented())?;
    let mut access = |address| {
        let cell = cell_address(inst.kind, address)?;
        let bucket = (cell >> 25).min((counts.ram.len() - 1) as u64);
        counts.ram[bucket as usize] += 1;
        let before = if inst.kind == Opcode::SD {
            0
        } else {
            let value = memory.read(cell)?;
            words.push(value);
            value
        };
        Ok::<_, RunError>((cell, before))
    };
    match inst.operands {
        Operands::Binary { destination, left, right } => {
            if destination as usize != 0 {
                if let Some(family) = window::alu_family(inst.kind) {
                    counts.alu[family] += 1;
                }
                registers[destination as usize] = alu(inst.kind, read(left), read(right));
            }
        }
        Operands::Load { destination, base, offset } => {
            let address = registers[base as usize].wrapping_add(sext(offset));
            let (_, before) = access(address)?;
            registers[destination as usize] = load(inst.kind, address, before);
        }
        Operands::Store { source, base, offset } => {
            let address = registers[base as usize].wrapping_add(sext(offset));
            let (cell, before) = access(address)?;
            memory.write(cell, store(inst.kind, address, registers[source as usize], before))?;
        }
        Operands::Branch { left, right, offset } => {
            if branch(inst.kind, registers[left as usize], registers[right as usize]) {
                next = pc.wrapping_add(sext(offset));
            }
        }
        Operands::Jump { destination, base, offset } => {
            let from = base.map_or(pc, |reg| registers[reg as usize]);
            let target = from.wrapping_add(sext(offset)) & !1;
            registers[destination as usize] = next;
            next = target;
        }
        Operands::PcRelative { destination, offset } => {
            registers[destination as usize] = pc.wrapping_add(sext(offset));
        }
        Operands::Breakpoint => return Err(RunError::Breakpoint()),
        _ => return Err(RunError::Unimplemented()),
    }
    if next & 3 != 0 {
        return Err(RunError::MisalignedInstruction(next));
    }
    registers[0] = 0;
    state.pc = next;
    Ok(())
}
