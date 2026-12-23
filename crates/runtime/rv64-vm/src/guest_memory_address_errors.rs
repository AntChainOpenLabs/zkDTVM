//! RV64 memory, guest-call and resource boundaries.

use rv64::execution::{RunOutcome, RunRequest};

use crate::{
    rv64::{run, Memory, PortableRam},
    syscalls::SyscallCode,
    test::{add, call, ecall, program},
    ExecutionConfig, Inst, Opcode, RunError, RunReport,
};

const TOP: u64 = (1 << 48) - 4;
const OUTPUT: u64 = 0x8000;

type Outcome = Result<(RunOutcome, RunReport), RunError>;

fn assert_output(result: Outcome, expected: &[u8]) {
    assert_eq!(result.unwrap().0.public_output, expected);
}

fn assert_rejected(result: Outcome, opcode: Opcode, address: u64) {
    assert_eq!(result.unwrap_err(), RunError::InvalidMemoryAccess64(opcode, address));
}

fn memory_program(opcode: Opcode, address: u64, initial: u32, source: u32) -> Outcome {
    // Load the address from RAM so the upper bits reach the instruction unchanged.
    let mut instructions = vec![
        Inst::new(Opcode::LD, 10, 0, 0x1000, false, true),
        add(6, source),
        Inst::new(opcode, 6, 10, 0, false, true),
    ];
    if matches!(opcode, Opcode::SB | Opcode::SH | Opcode::SW) {
        instructions.push(Inst::new(
            Opcode::LW,
            6,
            10,
            0u32.wrapping_sub((address & 3) as u32),
            false,
            true,
        ));
    }
    instructions.extend([
        add(10, OUTPUT as u32),
        Inst::new(Opcode::SW, 6, 10, 0, false, true),
        add(5, SyscallCode::PUBLIC_WRITE as u32),
        add(11, 4),
        ecall(),
    ]);
    let mut cells = vec![(0x1000, address)];
    if (32..1 << 48).contains(&address) {
        cells.push((address & !7, u64::from(initial) << (8 * (address & 4))));
    }
    cells.sort_unstable();
    run(program(instructions), cells, RunRequest::default(), ExecutionConfig::default())
}

fn guest_calls(
    calls: &[(SyscallCode, u64, u64)],
    input: Vec<Vec<u8>>,
    config: ExecutionConfig,
) -> Outcome {
    let mut instructions = Vec::new();
    let mut initial = Vec::new();
    for &(code, a, b) in calls {
        let ptr = 0x1000 + 8 * initial.len() as u32;
        initial.extend([(u64::from(ptr), a), (u64::from(ptr) + 8, b)]);
        instructions.extend([
            add(5, code as u32),
            Inst::new(Opcode::LD, 10, 0, ptr, false, true),
            Inst::new(Opcode::LD, 11, 0, ptr + 8, false, true),
            ecall(),
        ]);
    }
    run(program(instructions), initial, RunRequest { input, ..Default::default() }, config)
}

#[test]
fn invalid_syscall_selectors_preserve_the_guest_value() {
    let execute = |selector| {
        let image = program(vec![Inst::new(Opcode::LD, 5, 0, 0x1000, false, true), ecall()]);
        run(image, vec![(0x1000, selector)], RunRequest::default(), ExecutionConfig::default())
            .unwrap_err()
    };
    let high = (1u64 << 32) | u64::from(abi::syscalls::HINT_LEN);
    assert_eq!(execute(high), RunError::InvalidSyscallUsage(high));
    for selector in [0x107, abi::syscalls::UINT256_DIVREM | (5 << 16)] {
        assert_eq!(execute(selector.into()), RunError::UnsupportedSyscall(selector));
    }
}

#[test]
fn guest_memory_address_errors_word_and_byte_boundaries() {
    const WORD: u32 = 0x80ff_7f01;
    for address in [32, TOP] {
        assert_output(memory_program(Opcode::LW, address, WORD, 0), &WORD.to_le_bytes());
        assert_output(memory_program(Opcode::SW, address, 0, WORD), &WORD.to_le_bytes());
    }
    for offset in 0..4 {
        let byte = (WORD >> (offset * 8)) as u8;
        assert_output(
            memory_program(Opcode::LB, TOP + offset, WORD, 0),
            &(byte as i8 as i32 as u32).to_le_bytes(),
        );
        assert_output(
            memory_program(Opcode::LBU, TOP + offset, WORD, 0),
            &(byte as u32).to_le_bytes(),
        );
        let stored = (WORD & !(0xff << (offset * 8))) | (0xa5 << (offset * 8));
        assert_output(memory_program(Opcode::SB, TOP + offset, WORD, 0xa5), &stored.to_le_bytes());
    }
    for offset in [0, 2] {
        let half = ((WORD >> (offset * 8)) as u16) as i16 as i32 as u32;
        assert_output(memory_program(Opcode::LH, TOP + offset, WORD, 0), &half.to_le_bytes());
    }
    for (opcode, address) in [
        (Opcode::LW, 0),
        (Opcode::SW, 28),
        (Opcode::LB, 31),
        (Opcode::LW, TOP + 4),
        (Opcode::SW, TOP + 4),
        (Opcode::LBU, u64::MAX),
        (Opcode::LD, TOP),
        (Opcode::SD, TOP),
        (Opcode::LW, 33),
        (Opcode::LH, TOP + 1),
        (Opcode::SH, TOP + 3),
        (Opcode::SW, 34),
    ] {
        assert_rejected(memory_program(opcode, address, WORD, 0), opcode, address);
    }
}

#[test]
fn guest_memory_address_errors_precompile_spans() {
    use SyscallCode::*;
    let modulus = TOP - 7 * 4;
    let args = [0x1000, 0x2000, 0x3000, 0x4000];
    for (code, input, bad) in [
        (SHA_COMPRESS, [8, 32, 0, 0], 8),
        (UINT256_MUL, [0x1000, modulus, 0, 0], modulus),
        (U256XU2048_MUL, [8, 0x2000, TOP, TOP], 8),
        (U256XU2048_MUL, [0x1000, 16, TOP, TOP], 16),
        (U256XU2048_MUL, [0x1000, 0x2000, TOP, 0x4000], TOP),
        (U256XU2048_MUL, [0x1000, 0x2000, 0x3000, TOP], TOP),
    ] {
        let mut ram = PortableRam::new(&args.map(|base| (base, 7))).unwrap();
        let error = call(&mut ram, code, input).err().unwrap();
        assert_eq!(error, RunError::InvalidMemoryAccess64(Opcode::ECALL, bad));
        for address in args {
            assert_eq!(ram.read(address).unwrap(), 7, "partial write at {address:#x}");
        }
    }
}

#[test]
fn guest_control_and_precompile_arguments_return_errors() {
    use SyscallCode::*;
    for (code, a, b) in [(COMMIT, 8, 0), (KECCAK_PERMUTE, OUTPUT, 1), (SHA_EXTEND, OUTPUT, 1)] {
        assert_eq!(
            guest_calls(&[(code, a, b)], vec![], ExecutionConfig::default()).unwrap_err(),
            RunError::InvalidSyscallUsage(code as u64)
        );
    }
    let mut ram = PortableRam::new(&[(OUTPUT, 0xff)]).unwrap();
    assert!(matches!(
        call(&mut ram, DEBUG_WRITE, [OUTPUT, 1, 0, 0]),
        Err(RunError::InvalidSyscallUsage(_))
    ));
    assert_rejected(
        guest_calls(&[(PUBLIC_WRITE, TOP + 3, 2)], vec![], ExecutionConfig::default()),
        Opcode::ECALL,
        TOP + 3,
    );
}

#[test]
fn hint_errors_and_partial_cells() {
    use SyscallCode::*;
    let read = (HINT_READ, OUTPUT, 1);
    let last = TOP - 4;
    for (calls, input) in [
        (vec![(HINT_READ, OUTPUT, 4)], vec![]),
        (vec![(HINT_READ, OUTPUT, 4)], vec![vec![1]]),
        (vec![(HINT_READ, OUTPUT + 1, 1)], vec![vec![1]]),
        (vec![(HINT_READ, OUTPUT + 4, 1)], vec![vec![1]]),
        (vec![read, read], vec![vec![1], vec![2]]),
        (vec![(HINT_READ, last, 9)], vec![vec![1; 9]]),
    ] {
        assert!(matches!(
            guest_calls(&calls, input, ExecutionConfig::default()),
            Err(RunError::InvalidSyscallUsage(_))
        ));
    }
    let result = guest_calls(
        &[(HINT_READ, 0, 0), (HINT_READ, last, 3), (PUBLIC_WRITE, last, 8)],
        vec![vec![], vec![1, 2, 3]],
        ExecutionConfig::default(),
    );
    assert_output(result, &[1, 2, 3, 0, 0, 0, 0, 0]);
}

#[test]
fn host_write_budgets_apply_before_allocation_and_accumulate() {
    let write = (SyscallCode::PUBLIC_WRITE, OUTPUT, 4);
    let execute = |per_write, total| {
        guest_calls(
            &[write, write],
            vec![],
            ExecutionConfig {
                max_write_bytes: Some(per_write),
                remaining_write_bytes: Some(total),
            },
        )
    };
    for (per_write, total) in [(3, 100), (4, 7)] {
        assert_eq!(execute(per_write, total).unwrap_err(), RunError::HostIoLimitExceeded);
    }
    assert_output(execute(4, 8), &[0; 8]);
}

#[test]
fn cycle_limit_stops_before_the_next_instruction() {
    let mut request = RunRequest::default();
    request.policy.max_cycles = Some(2);
    assert_eq!(
        run(program(vec![]), vec![], request, ExecutionConfig::default()).unwrap_err(),
        RunError::ExceededCycleLimit(2)
    );
}
