//! Native session address boundaries; deliberately uses decoded instructions, not guest ELFs.
use rv32::execution::{RunOutcome, RunRequest};

use crate::{
    engine::window::tests::{execute, recorded},
    syscalls::SyscallCode,
    ExecutionConfig, FastInterpreter, Image, Inst, Opcode, PortableRam, RunError, TestImageExt,
    WindowGuest, WindowMemory, WitnessCapture,
};

const TOP: u32 = 0x7f00_0000;
const OUTPUT: u32 = 0x8000;

fn add(register: u8, value: u32) -> Inst {
    Inst::new(Opcode::ADD, register, 0, value, false, true)
}

fn ecall() -> Inst {
    Inst::new(Opcode::ECALL, 5, 10, 11, false, false)
}

fn tracked(image: Image) -> Result<RunOutcome, RunError> {
    tracked_with(image, RunRequest::default(), ExecutionConfig::default())
}

fn tracked_with(
    image: Image,
    request: RunRequest,
    context: ExecutionConfig,
) -> Result<RunOutcome, RunError> {
    Ok(recorded(&image, request, context)?.0)
}

fn assert_output(image: Image, expected: &[u8]) {
    let (fast, _) = FastInterpreter::new(
        image.clone().with_test_halt(),
        RunRequest::default(),
        ExecutionConfig::default(),
    )
    .run()
    .expect("FastInterpreter accepts legal memory");
    assert_eq!(fast.public_output, expected);
    let tracked = tracked(image).expect("tracked execution accepts legal memory");
    assert_eq!(tracked.public_output, expected);
}

fn assert_rejected(image: Image, opcode: Opcode, address: u32) {
    let expected = RunError::InvalidMemoryAccess(opcode, address);
    let fast = FastInterpreter::new(
        image.clone().with_test_halt(),
        RunRequest::default(),
        ExecutionConfig::default(),
    )
    .run();
    assert_eq!(fast.unwrap_err(), expected);
    assert_eq!(tracked(image.clone()).unwrap_err(), expected);

    let mut guest = WindowGuest::<_, _, WitnessCapture>::new(
        PortableRam::new(&image),
        ExecutionConfig::default(),
        image.pc_start,
        RunRequest::default(),
    );
    assert_eq!(execute(&image, &mut guest, |_| {}).unwrap_err(), expected);
    assert!(guest.take_precompiles().is_empty(), "failed call must emit no precompile event");
    for (addr, value) in image.memory_image.iter() {
        assert_eq!(guest.memory.word(addr), value, "failed operation changed memory at {addr:#x}");
    }
}

fn publish(instructions: &mut Vec<Inst>, word_count: u32) {
    instructions.extend([
        add(5, SyscallCode::PUBLIC_WRITE as u32),
        add(10, OUTPUT),
        add(11, word_count * 4),
        ecall(),
    ]);
}

fn memory_program(opcode: Opcode, address: u32, initial: u32, source: u32) -> Image {
    let mut instructions = vec![add(10, address), add(6, source)];
    instructions.push(Inst::new(opcode, 6, 10, 0, false, true));
    if matches!(opcode, Opcode::SB | Opcode::SH | Opcode::SW) {
        instructions.extend([add(10, address & !3), Inst::new(Opcode::LW, 6, 10, 0, false, true)]);
    }
    instructions.extend([add(10, OUTPUT), Inst::new(Opcode::SW, 6, 10, 0, false, true)]);
    publish(&mut instructions, 1);
    let mut image = Image::new(instructions, 0, 0);
    let base = address & !3;
    if base >= 32 && base <= TOP {
        image.memory_image.insert(base, initial);
    }
    image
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
        (Opcode::LBU, u32::MAX),
        (Opcode::LW, 33),
        (Opcode::LH, TOP + 1),
        (Opcode::SH, TOP + 3),
        (Opcode::SW, 34),
    ] {
        assert_rejected(memory_program(opcode, address, WORD, 0), opcode, address);
    }
}

fn precompile_program(code: SyscallCode, a: u32, b: u32, lo: u32, hi: u32) -> Image {
    Image::new(
        vec![add(5, code as u32), add(10, a), add(11, b), add(12, lo), add(13, hi), ecall()],
        0,
        0,
    )
}

#[test]
fn guest_memory_address_errors_precompile_spans() {
    let modulus_overflow = TOP - 7 * 4; // y fits; its following eight-word modulus does not.
    for (code, a, b, lo, hi, bad) in [
        (SyscallCode::SHA_COMPRESS, 10, 30, 0, 0, 10),
        (SyscallCode::UINT256_MUL, 0x1000, modulus_overflow, 0, 0, modulus_overflow),
        (SyscallCode::U256XU2048_MUL, 0x1000, 0x2000, TOP, 0x4000, TOP),
        (SyscallCode::U256XU2048_MUL, 0x1000, 0x2000, 0x3000, TOP, TOP),
    ] {
        let mut image = precompile_program(code, a, b, lo, hi);
        // A nonzero sentinel detects partial writes even when the arithmetic inputs are zero.
        for base in [0x1000, 0x2000, 0x3000, 0x4000, modulus_overflow] {
            for i in 0..64 {
                let addr = base + i * 4;
                if addr <= TOP {
                    image.memory_image.insert(addr, 7);
                }
            }
        }
        assert_rejected(image, Opcode::ECALL, bad);
    }
}

fn guest_calls(calls: &[(SyscallCode, u32, u32, u32)]) -> Image {
    let mut instructions = Vec::new();
    for &(code, a0, a1, a2) in calls {
        instructions.extend([add(5, code as u32), add(10, a0), add(11, a1), add(12, a2), ecall()]);
    }
    instructions.extend([add(5, SyscallCode::HALT as u32), add(10, 0), add(11, 0), ecall()]);
    Image::new(instructions, 0, 0)
}

#[test]
fn guest_control_and_precompile_arguments_return_errors() {
    for (code, a0, a1) in [
        (SyscallCode::COMMIT, 8, 0),
        (SyscallCode::KECCAK_PERMUTE, OUTPUT, 1),
        (SyscallCode::SHA_EXTEND, OUTPUT, 1),
    ] {
        let image = guest_calls(&[(code, a0, a1, 0)]);
        let expected = RunError::InvalidSyscallUsage(u64::from(code.syscall_id()));
        assert_eq!(
            FastInterpreter::new(
                image.clone().with_test_halt(),
                RunRequest::default(),
                ExecutionConfig::default()
            )
            .run()
            .unwrap_err(),
            expected
        );
        assert_eq!(tracked(image).unwrap_err(), expected);
    }
    let mut invalid_utf8 = guest_calls(&[(SyscallCode::DEBUG_WRITE, OUTPUT, 1, 0)]);
    invalid_utf8.memory_image.insert(OUTPUT, 0xff);
    assert!(matches!(tracked(invalid_utf8).unwrap_err(), RunError::InvalidSyscallUsage(_)));
    assert_rejected(
        guest_calls(&[(SyscallCode::PUBLIC_WRITE, u32::MAX, 2, 0)]),
        Opcode::ECALL,
        u32::MAX,
    );
}

#[test]
fn hint_errors_and_partial_word_preserve_native_contract() {
    let run = |calls: &[(SyscallCode, u32, u32, u32)], input: Vec<Vec<u8>>| {
        let image = guest_calls(calls);
        let tracked = tracked_with(
            image.clone(),
            RunRequest { input: input.clone(), ..Default::default() },
            ExecutionConfig::default(),
        );
        let fast = FastInterpreter::new(
            image,
            RunRequest { input, ..Default::default() },
            ExecutionConfig::default(),
        )
        .run();
        match (&tracked, &fast) {
            (Ok(tracked), Ok((fast, _))) => assert_eq!(tracked.public_output, fast.public_output),
            (Err(tracked), Err(fast)) => assert_eq!(tracked, fast),
            _ => panic!("hint result differs between tracked and fast sessions"),
        }
        fast
    };
    for (address, len, input) in
        [(OUTPUT, 4, vec![]), (OUTPUT, 4, vec![vec![1]]), (OUTPUT + 1, 1, vec![vec![1]])]
    {
        assert!(matches!(
            run(&[(SyscallCode::HINT_READ, address, len, 0)], input),
            Err(RunError::InvalidSyscallUsage(_))
        ));
    }
    let read = (SyscallCode::HINT_READ, OUTPUT, 1, 0);
    assert!(matches!(
        run(&[read, read], vec![vec![1], vec![2]]),
        Err(RunError::InvalidSyscallUsage(_))
    ));
    let (outcome, _) = run(
        &[
            (SyscallCode::HINT_READ, 0, 0, 0),
            (SyscallCode::HINT_READ, TOP, 3, 0),
            (SyscallCode::PUBLIC_WRITE, TOP, 4, 0),
        ],
        vec![vec![], vec![1, 2, 3]],
    )
    .unwrap();
    assert_eq!(outcome.public_output, [1, 2, 3, 0]);
    assert!(matches!(
        run(&[(SyscallCode::HINT_READ, TOP, 5, 0)], vec![vec![1; 5]]),
        Err(RunError::InvalidMemoryAccess(_, _))
    ));
}

#[test]
fn host_write_budgets_apply_before_allocation_and_accumulate() {
    let write = (SyscallCode::PUBLIC_WRITE, OUTPUT, 4, 0);
    for (per_write, total) in [(3, 100), (4, 7)] {
        let mut context = ExecutionConfig::default();
        context.max_write_bytes = Some(per_write);
        context.remaining_write_bytes = Some(total);
        assert_eq!(
            FastInterpreter::new(guest_calls(&[write, write]), RunRequest::default(), context)
                .run()
                .unwrap_err(),
            RunError::HostIoLimitExceeded
        );
    }
    let mut context = ExecutionConfig::default();
    context.max_write_bytes = Some(4);
    context.remaining_write_bytes = Some(8);
    assert_eq!(
        FastInterpreter::new(guest_calls(&[write, write]), RunRequest::default(), context)
            .run()
            .unwrap()
            .0
            .public_output,
        [0; 8]
    );
}
