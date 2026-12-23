//! Execution-only RV64 path. Use the same scalar semantics and guest services
//! as fixed-window capture, without retaining the per-call witness stream.
use super::{Calls, Memory, Services};
use crate::{ExecutionConfig, Image, Opcode, Operands, RunError, RunReport, ValueSource};
use hashbrown::HashMap;
use rv64::{
    execution::{HostServices, RunOutcome, RunRequest},
    semantics::{alu, branch, cell_address, load, sext, store},
};

/// Sparse RV64 memory. A read of an absent cell reserves it against later hint imports.
#[derive(Default)]
pub struct PortableRam(HashMap<u64, u64>, super::CaptureStorage);

impl PortableRam {
    /// Accept the same ordered, aligned initial cells as the native runner.
    pub fn new(cells: &[(u64, u64)]) -> Result<Self, String> {
        Self::with_storage(cells, super::CaptureStorage::default())
    }

    pub fn with_storage(
        cells: &[(u64, u64)],
        mut storage: super::CaptureStorage,
    ) -> Result<Self, String> {
        storage
            .charge(cells.len().checked_mul(64).ok_or("RV64 RAM size")?)
            .map_err(|e| e.to_string())?;
        let mut previous = 0;
        let mut memory = HashMap::with_capacity(cells.len());
        for &(address, value) in cells {
            if address <= previous || cell_address(Opcode::LD, address).is_err() {
                return Err("invalid ordered RV64 image".into());
            }
            memory.insert(address, value);
            previous = address;
        }
        Ok(Self(memory, storage))
    }

    fn insert(&mut self, address: u64, value: u64) -> Result<(), RunError> {
        self.1.charge(64)?;
        self.0.try_reserve(1).map_err(|_| RunError::CaptureLimit)?;
        self.0.insert(address, value);
        Ok(())
    }
}

impl Memory for PortableRam {
    fn read(&mut self, address: u64) -> Result<u64, RunError> {
        cell_address(Opcode::LD, address)?;
        if let Some(&value) = self.0.get(&address) {
            return Ok(value);
        }
        self.insert(address, 0)?;
        Ok(0)
    }

    fn write(&mut self, address: u64, value: u64) -> Result<(), RunError> {
        cell_address(Opcode::SD, address)?;
        if let Some(cell) = self.0.get_mut(&address) {
            *cell = value;
            return Ok(());
        }
        self.insert(address, value)
    }

    fn import(&mut self, address: u64, bytes: &[u8]) -> Result<(), RunError> {
        let invalid = || RunError::InvalidSyscallUsage(abi::syscalls::HINT_READ.into());
        if address & 3 != 0 || bytes.len() as u64 > abi::consts::MAX_HINT_FRAME_BYTES {
            return Err(invalid());
        }
        if bytes.is_empty() {
            return Ok(());
        }
        let end =
            address.checked_add(bytes.len().next_multiple_of(8) as u64).ok_or_else(invalid)?;
        if address & 7 != 0
            || address < 32
            || end > 1 << 48
            || (address..end).step_by(8).any(|a| self.0.contains_key(&a))
        {
            return Err(invalid());
        }
        let count = bytes.len().div_ceil(8);
        self.1.charge(count.checked_mul(64).ok_or(RunError::CaptureLimit)?)?;
        self.0.try_reserve(count).map_err(|_| RunError::CaptureLimit)?;
        for (i, chunk) in bytes.chunks(8).enumerate() {
            let mut cell = [0; 8];
            cell[..chunk.len()].copy_from_slice(chunk);
            self.0.insert(address + i as u64 * 8, u64::from_le_bytes(cell));
        }
        Ok(())
    }
}

/// Execute a decoded RV64 image with the ordered initial RAM cells described
/// by [`run_with_host`] and the given input frames.
pub fn run(
    image: Image,
    cells: Vec<(u64, u64)>,
    request: RunRequest,
    host: ExecutionConfig,
) -> Result<(RunOutcome, RunReport), RunError> {
    run_with_host(&image, &cells, request, host)
}

/// Execute a reusable decoded image with fresh guest state and custom host I/O.
///
/// Supply loader-format cells with strictly increasing, eight-byte-aligned
/// addresses in `[32, 2^48)`. Explicit zero values are allowed. The interpreter
/// builds its map directly and relies on the caller for ordering and uniqueness.
pub fn run_with_host(
    image: &Image,
    cells: &[(u64, u64)],
    request: RunRequest,
    host: impl HostServices<Error = std::io::Error>,
) -> Result<(RunOutcome, RunReport), RunError> {
    let mut ram = PortableRam(cells.iter().copied().collect(), Default::default());
    let limit = request.policy.max_cycles;
    let mut services = Services::new(request, host);
    services.profile = Some(RunReport::default());
    let mut regs = [0u64; 32];
    let mut pc = u64::from(image.pc_start);
    let mut step = 0u32;
    loop {
        if limit.is_some_and(|n| u64::from(step) >= n) {
            return Err(RunError::ExceededCycleLimit(u64::from(step)));
        }
        step = instruction_step(step)?;
        if pc & 3 != 0 {
            return Err(RunError::MisalignedInstruction(pc));
        }
        let index = pc.checked_sub(u64::from(image.pc_base)).ok_or(RunError::Unimplemented())? / 4;
        let inst = image
            .instructions
            .get(usize::try_from(index).map_err(|_| RunError::Unimplemented())?)
            .ok_or(RunError::Unimplemented())?;
        let op = inst.kind;
        services.profile.as_mut().unwrap().opcode_counts[op] += 1;
        let read = |source| match source {
            ValueSource::Immediate(v) => sext(v),
            ValueSource::Register(r) => regs[r as usize],
        };
        let mut next = pc.checked_add(4).ok_or(RunError::Unimplemented())?;
        match inst.operands {
            Operands::Binary { destination, left, right } => {
                regs[destination as usize] = alu(op, read(left), read(right));
            }
            Operands::Load { destination, base, offset } => {
                let address = regs[base as usize].wrapping_add(sext(offset));
                regs[destination as usize] =
                    load(op, address, ram.read(cell_address(op, address)?)?);
            }
            Operands::Store { source, base, offset } => {
                let address = regs[base as usize].wrapping_add(sext(offset));
                let cell = cell_address(op, address)?;
                let before = if op == Opcode::SD { 0 } else { ram.read(cell)? };
                ram.write(cell, store(op, address, regs[source as usize], before))?;
            }
            Operands::Branch { left, right, offset } => {
                if branch(op, regs[left as usize], regs[right as usize]) {
                    next = pc.wrapping_add(sext(offset));
                }
            }
            Operands::Jump { destination, base, offset } => {
                let from = base.map_or(pc, |r| regs[r as usize]);
                let target = from.wrapping_add(sext(offset)) & !1;
                regs[destination as usize] = next;
                next = target;
            }
            Operands::PcRelative { destination, offset } => {
                regs[destination as usize] = pc.wrapping_add(sext(offset));
            }
            Operands::GuestCall => {
                if services.dispatch::<false>(step, &mut regs, &mut ram, &mut Calls::default())? {
                    let mut profile = services.profile.take().unwrap();
                    profile.touched_memory_addresses = ram.0.len() as u64;
                    return Ok((services.finish(u64::from(step)).outcome, profile));
                }
            }
            Operands::Breakpoint => return Err(RunError::Breakpoint()),
            Operands::Unimplemented => return Err(RunError::Unimplemented()),
        }
        regs[0] = 0;
        pc = next;
    }
}

// Capture uses one-based steps and must represent the cut after HALT.
fn instruction_step(completed: u32) -> Result<u32, RunError> {
    if completed >= u32::MAX - 1 {
        return Err(RunError::ExecutionTimeExhausted);
    }
    Ok(completed + 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{syscalls::SyscallCode, Inst};

    #[test]
    fn digest_words_and_exit_codes_check_the_full_register() {
        let mut service = Services::new(RunRequest::default(), ExecutionConfig::default());
        let mut ram = PortableRam::default();
        let mut calls = Calls::default();
        let mut regs = [0; 32];
        regs[5] = SyscallCode::COMMIT as u64;
        regs[11] = 0x1234_5678_89ab_cdef;
        for index in [0, 7, 8, 1 << 32] {
            regs[10] = index;
            let result = service.execute(1, &mut regs, &mut ram, &mut calls);
            if index < 8 {
                assert_eq!(result, Ok(false));
            } else {
                assert_eq!(result, Err(RunError::InvalidSyscallUsage(regs[5])));
            }
        }
        assert_eq!(service.digest, [0x89ab_cdef, 0, 0, 0, 0, 0, 0, 0x89ab_cdef]);

        regs[5] = SyscallCode::HALT as u64;
        let invalid = Err(RunError::InvalidSyscallUsage(regs[5]));
        regs[10] = 1 << 32;
        assert_eq!(service.execute(2, &mut regs, &mut ram, &mut calls), invalid);
        regs[10] = 1;
        service.sponges.insert(32, (1, [0; 25]));
        assert_eq!(service.execute(2, &mut regs, &mut ram, &mut calls), invalid);
        service.sponges.clear();
        assert_eq!(
            service.execute(2, &mut regs, &mut ram, &mut calls),
            Err(RunError::HaltWithNonZeroExitCode(1))
        );
        regs[10] = 0;
        assert_eq!(service.execute(2, &mut regs, &mut ram, &mut calls), Ok(true));
    }

    #[test]
    fn rejected_hint_preserves_the_next_frame() {
        let request = RunRequest { input: vec![vec![1; 9]], ..Default::default() };
        let mut service = Services::new(request, ExecutionConfig::default());
        let mut ram = PortableRam::default();
        let mut calls = Calls::default();
        let mut regs = [0; 32];
        regs[5] = SyscallCode::HINT_READ as u64;
        for (address, length) in [(32, 8), (36, 9), (32, 9)] {
            regs[10] = address;
            regs[11] = length;
            let result = service.execute(1, &mut regs, &mut ram, &mut calls);
            if (address, length) == (32, 9) {
                assert_eq!(result, Ok(false));
            } else {
                assert_eq!(result, Err(RunError::InvalidSyscallUsage(regs[5])));
                assert!(calls.imports.is_empty());
            }
        }
        assert_eq!(calls.imports, [vec![1; 9]]);
        assert_eq!(ram.read(40), Ok(1));
    }

    #[test]
    fn write_buffers_require_session_credit() {
        use super::super::CaptureStorage;
        let mut memory = PortableRam::default();
        let mut regs = [0; 32];
        regs[5] = SyscallCode::PUBLIC_WRITE as u64;
        regs[10] = 32;
        regs[11] = 8;
        for (scratch, output) in [(0, 8), (8, 0), (8, 8)] {
            let credit = |limit| {
                CaptureStorage::new(
                    move |n| {
                        if n > limit {
                            Err("write budget".into())
                        } else {
                            Ok(())
                        }
                    },
                )
            };
            let mut service = Services::with_storage(
                RunRequest::default(),
                ExecutionConfig::default(),
                credit(scratch),
                credit(output),
            );
            let result = service.execute(1, &mut regs, &mut memory, &mut Calls::default());
            if scratch == 8 && output == 8 {
                assert_eq!(result, Ok(false));
                assert_eq!(service.finish(1).outcome.public_output, vec![0; 8]);
            } else {
                assert_eq!(result, Err(RunError::CaptureLimit));
                assert!(service.finish(1).outcome.public_output.is_empty());
            }
        }
    }

    #[test]
    fn oracle_reply_requires_credit_before_evaluation() {
        use super::super::CaptureStorage;
        let credit =
            CaptureStorage::new(|n| if n <= 32 { Ok(()) } else { Err("oracle budget".into()) });
        let mut service = Services::with_storage(
            RunRequest::default(),
            ExecutionConfig::default(),
            credit,
            Default::default(),
        );
        let mut memory = PortableRam::new(&[(32, 1)]).unwrap();
        let mut regs = [0; 32];
        regs[5] = SyscallCode::HINT_ORACLE as u64;
        regs[10] = abi::OracleId::Bn254FrInverse.pack_arg0(32).into();
        regs[11] = 32;
        let mut calls = Calls::default();
        assert_eq!(
            service.execute(1, &mut regs, &mut memory, &mut calls),
            Err(RunError::CaptureLimit)
        );
        assert!(calls.pushed_lengths.is_empty());
        assert!(service.input.is_empty());
    }

    #[test]
    fn final_instruction_leaves_a_representable_cut() {
        assert_eq!(instruction_step(u32::MAX - 2).unwrap(), u32::MAX - 1);
        assert!(matches!(instruction_step(u32::MAX - 1), Err(RunError::ExecutionTimeExhausted)));
    }

    #[test]
    fn fresh_input_never_overlaps_touched_cells() {
        let mut ram = PortableRam::default();
        assert!(ram.import(36, &[0; 4]).is_err());
        ram.import(40, &[1; 9]).unwrap();
        // The second cell conflicts. The first must still be available for import.
        assert!(ram.import(32, &[2; 9]).is_err());
        ram.import(32, &[3; 8]).unwrap();
        assert_eq!(ram.read(40), Ok(u64::from_le_bytes([1; 8])));
        assert_eq!(ram.read(48), Ok(1));
        assert!(ram.import(48, &[0]).is_err());
        assert_eq!(ram.read(56), Ok(0));
        assert!(ram.import(56, &[1]).is_err());
        ram.import(4, &[]).unwrap();
    }

    #[test]
    fn debug_spans_survive_until_halt() {
        use Opcode::*;
        let mut cells = Vec::new();
        let mut code = Vec::new();
        for (address, text) in
            [(128, "cycle-tracker-report-start: work"), (192, "cycle-tracker-report-end: work")]
        {
            for (i, bytes) in text.as_bytes().chunks(8).enumerate() {
                let mut word = [0; 8];
                word[..bytes.len()].copy_from_slice(bytes);
                cells.push((u64::from(address) + 8 * i as u64, u64::from_le_bytes(word)));
            }
            code.extend([
                Inst::new(ADD, 5, abi::syscalls::DEBUG_WRITE, 0, true, true),
                Inst::new(ADD, 10, address, 0, true, true),
                Inst::new(ADD, 11, text.len() as u32, 0, true, true),
                Inst::new(ECALL, 0, 0, 0, false, false),
            ]);
        }
        for reg in [5, 10, 11] {
            code.push(Inst::new(ADD, reg, 0, 0, true, true));
        }
        code.push(Inst::new(ECALL, 0, 0, 0, false, false));
        let (outcome, report) =
            run(Image::new(code, 32, 32), cells, RunRequest::default(), ExecutionConfig::default())
                .unwrap();
        assert_eq!(outcome.cycles, 12);
        assert_eq!(report.total_instruction_count(), 12);
        assert_eq!(report.cycle_tracker["work"], 4);
        assert_eq!(report.invocation_tracker["work"], 1);
    }

    #[test]
    fn full_width_eof_and_instruction_limit() {
        use Opcode::*;
        let image = || {
            Image::new(
                vec![
                    Inst::new(ADD, 5, abi::syscalls::HINT_LEN, 0, true, true),
                    Inst::new(ECALL, 0, 0, 0, false, false),
                    // EOF + 1 must be zero across all 64 bits for HALT.
                    Inst::new(ADD, 10, 5, 1, false, true),
                    Inst::new(ADD, 5, 0, 0, true, true),
                    Inst::new(ECALL, 0, 0, 0, false, false),
                ],
                32,
                32,
            )
        };
        let (output, counts) =
            run(image(), vec![], RunRequest::default(), ExecutionConfig::default()).unwrap();
        assert_eq!(output.cycles, 5);
        assert_eq!(counts.total_instruction_count(), 5);
        assert_eq!(counts.total_syscall_count(), 2);
        let mut request = RunRequest::default();
        request.policy.max_cycles = Some(4);
        assert!(matches!(
            run(image(), vec![], request, ExecutionConfig::default()),
            Err(RunError::ExceededCycleLimit(4))
        ));
    }
}
