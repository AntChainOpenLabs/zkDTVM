use crate::programs::tests::{simple_memory_program, simple_program};

use rv32::execution::{RunPolicy, RunRequest};

use crate::{
    ArchitecturalRegister, ExecutionConfig, Image, Inst, Opcode, PlainRuntime, RunError,
    TestImageExt,
};

fn plain(program: Image, policy: RunPolicy) -> PlainRuntime<ExecutionConfig> {
    let request = RunRequest { input: Vec::new(), policy };
    PlainRuntime::new(program.with_test_halt(), request, ExecutionConfig::default())
}

fn _assert_send<T: Send>() {}

/// Runtime needs to be Send so we can use it across async calls.
fn _assert_runtime_is_send() {
    #[allow(clippy::used_underscore_items)]
    _assert_send::<PlainRuntime<ExecutionConfig>>();
}

#[test]
fn test_simple_program_run() {
    let program = simple_program();
    let mut runtime = plain(program, RunPolicy::default());
    runtime.run().unwrap();
    assert_eq!(runtime.register(ArchitecturalRegister::X31), 42);
}

#[test]
fn fast_cycle_limit_comes_from_run_request() {
    let request = RunRequest { input: Vec::new(), policy: RunPolicy { max_cycles: Some(0) } };
    let mut runtime =
        PlainRuntime::new(simple_program().with_test_halt(), request, ExecutionConfig::default());
    assert_eq!(runtime.run(), Err(RunError::ExceededCycleLimit(0)));
}

#[test]
fn register_and_immediate_arithmetic() {
    for (opcode, expected) in [
        (Opcode::ADD, 42),
        (Opcode::SUB, 32),
        (Opcode::XOR, 32),
        (Opcode::OR, 37),
        (Opcode::AND, 5),
        (Opcode::SLL, 1184),
        (Opcode::SRL, 1),
        (Opcode::SRA, 1),
        (Opcode::SLT, 0),
        (Opcode::SLTU, 0),
    ] {
        simple_op_code_test(opcode, expected, 37, 5);
    }

    for (opcode, initial, first, second, expected) in [
        (Opcode::ADD, 5, 37, 42, 84),
        (Opcode::ADD, 5, u32::MAX, 4, 8),
        (Opcode::XOR, 5, 37, 42, 10),
        (Opcode::OR, 5, 37, 42, 47),
        (Opcode::AND, 5, 37, 42, 0),
    ] {
        let program = Image::new(
            vec![
                Inst::new(Opcode::ADD, 29, 0, initial, false, true),
                Inst::new(opcode, 30, 29, first, false, true),
                Inst::new(opcode, 31, 30, second, false, true),
            ],
            0,
            0,
        );
        let mut runtime = plain(program, RunPolicy::default());
        runtime.run().unwrap();
        assert_eq!(runtime.register(ArchitecturalRegister::X31), expected, "{opcode:?}");
    }
}

#[test]
fn immediate_shifts_and_comparisons() {
    for (opcode, initial, immediate, expected) in [
        (Opcode::SLL, 5, 4, 80),
        (Opcode::SRL, 42, 4, 2),
        (Opcode::SRA, 42, 4, 2),
        (Opcode::SLT, 42, 4, 0),
        (Opcode::SLTU, 42, 4, 0),
    ] {
        let program = Image::new(
            vec![
                Inst::new(Opcode::ADD, 29, 0, initial, false, true),
                Inst::new(opcode, 31, 29, immediate, false, true),
            ],
            0,
            0,
        );
        let mut runtime = plain(program, RunPolicy::default());
        runtime.run().unwrap();
        assert_eq!(runtime.register(ArchitecturalRegister::X31), expected, "{opcode:?}");
    }
}

#[test]
fn test_jalr() {
    //   addi x11, x11, 100
    //   jalr x5, x11, 8
    //
    // `JALR rd offset(rs)` reads the value at rs, adds offset to it and uses it as the
    // destination address. It then stores the address of the next instruction in rd in case
    // we'd want to come back here.

    let instructions = vec![
        Inst::new(Opcode::ADD, 11, 11, 100, false, true),
        Inst::new(Opcode::JALR, 5, 11, 8, false, true),
    ];
    let program = Image::new(instructions, 0, 0);
    let mut runtime = plain(program, RunPolicy::default());
    assert_eq!(runtime.run(), Err(RunError::Unimplemented()));
    assert_eq!(runtime.registers()[ArchitecturalRegister::X5 as usize], 8);
    assert_eq!(runtime.registers()[ArchitecturalRegister::X11 as usize], 100);
    assert_eq!(runtime.pc(), 108);
}

fn simple_op_code_test(opcode: Opcode, expected: u32, a: u32, b: u32) {
    let instructions = vec![
        Inst::new(Opcode::ADD, 10, 0, a, false, true),
        Inst::new(Opcode::ADD, 11, 0, b, false, true),
        Inst::new(opcode, 12, 10, 11, false, false),
    ];
    let program = Image::new(instructions, 0, 0);
    let mut runtime = plain(program, RunPolicy::default());
    runtime.run().unwrap();
    assert_eq!(runtime.registers()[ArchitecturalRegister::X12 as usize], expected);
}

#[test]
#[allow(clippy::unreadable_literal)]
fn multiplication_tests() {
    simple_op_code_test(Opcode::MULHU, 0x00000000, 0x00000000, 0x00000000);
    simple_op_code_test(Opcode::MULHU, 0x00000000, 0x00000001, 0x00000001);
    simple_op_code_test(Opcode::MULHU, 0x00000000, 0x00000003, 0x00000007);
    simple_op_code_test(Opcode::MULHU, 0x00000000, 0x00000000, 0xffff8000);
    simple_op_code_test(Opcode::MULHU, 0x00000000, 0x80000000, 0x00000000);
    simple_op_code_test(Opcode::MULHU, 0x7fffc000, 0x80000000, 0xffff8000);
    simple_op_code_test(Opcode::MULHU, 0x0001fefe, 0xaaaaaaab, 0x0002fe7d);
    simple_op_code_test(Opcode::MULHU, 0x0001fefe, 0x0002fe7d, 0xaaaaaaab);
    simple_op_code_test(Opcode::MULHU, 0xfe010000, 0xff000000, 0xff000000);
    simple_op_code_test(Opcode::MULHU, 0xfffffffe, 0xffffffff, 0xffffffff);
    simple_op_code_test(Opcode::MULHU, 0x00000000, 0xffffffff, 0x00000001);
    simple_op_code_test(Opcode::MULHU, 0x00000000, 0x00000001, 0xffffffff);

    simple_op_code_test(Opcode::MULHSU, 0x00000000, 0x00000000, 0x00000000);
    simple_op_code_test(Opcode::MULHSU, 0x00000000, 0x00000001, 0x00000001);
    simple_op_code_test(Opcode::MULHSU, 0x00000000, 0x00000003, 0x00000007);
    simple_op_code_test(Opcode::MULHSU, 0x00000000, 0x00000000, 0xffff8000);
    simple_op_code_test(Opcode::MULHSU, 0x00000000, 0x80000000, 0x00000000);
    simple_op_code_test(Opcode::MULHSU, 0x80004000, 0x80000000, 0xffff8000);
    simple_op_code_test(Opcode::MULHSU, 0xffff0081, 0xaaaaaaab, 0x0002fe7d);
    simple_op_code_test(Opcode::MULHSU, 0x0001fefe, 0x0002fe7d, 0xaaaaaaab);
    simple_op_code_test(Opcode::MULHSU, 0xff010000, 0xff000000, 0xff000000);
    simple_op_code_test(Opcode::MULHSU, 0xffffffff, 0xffffffff, 0xffffffff);
    simple_op_code_test(Opcode::MULHSU, 0xffffffff, 0xffffffff, 0x00000001);
    simple_op_code_test(Opcode::MULHSU, 0x00000000, 0x00000001, 0xffffffff);

    simple_op_code_test(Opcode::MULH, 0x00000000, 0x00000000, 0x00000000);
    simple_op_code_test(Opcode::MULH, 0x00000000, 0x00000001, 0x00000001);
    simple_op_code_test(Opcode::MULH, 0x00000000, 0x00000003, 0x00000007);
    simple_op_code_test(Opcode::MULH, 0x00000000, 0x00000000, 0xffff8000);
    simple_op_code_test(Opcode::MULH, 0x00000000, 0x80000000, 0x00000000);
    simple_op_code_test(Opcode::MULH, 0x00000000, 0x80000000, 0x00000000);
    simple_op_code_test(Opcode::MULH, 0xffff0081, 0xaaaaaaab, 0x0002fe7d);
    simple_op_code_test(Opcode::MULH, 0xffff0081, 0x0002fe7d, 0xaaaaaaab);
    simple_op_code_test(Opcode::MULH, 0x00010000, 0xff000000, 0xff000000);
    simple_op_code_test(Opcode::MULH, 0x00000000, 0xffffffff, 0xffffffff);
    simple_op_code_test(Opcode::MULH, 0xffffffff, 0xffffffff, 0x00000001);
    simple_op_code_test(Opcode::MULH, 0xffffffff, 0x00000001, 0xffffffff);

    simple_op_code_test(Opcode::MUL, 0x00001200, 0x00007e00, 0xb6db6db7);
    simple_op_code_test(Opcode::MUL, 0x00001240, 0x00007fc0, 0xb6db6db7);
    simple_op_code_test(Opcode::MUL, 0x00000000, 0x00000000, 0x00000000);
    simple_op_code_test(Opcode::MUL, 0x00000001, 0x00000001, 0x00000001);
    simple_op_code_test(Opcode::MUL, 0x00000015, 0x00000003, 0x00000007);
    simple_op_code_test(Opcode::MUL, 0x00000000, 0x00000000, 0xffff8000);
    simple_op_code_test(Opcode::MUL, 0x00000000, 0x80000000, 0x00000000);
    simple_op_code_test(Opcode::MUL, 0x00000000, 0x80000000, 0xffff8000);
    simple_op_code_test(Opcode::MUL, 0x0000ff7f, 0xaaaaaaab, 0x0002fe7d);
    simple_op_code_test(Opcode::MUL, 0x0000ff7f, 0x0002fe7d, 0xaaaaaaab);
    simple_op_code_test(Opcode::MUL, 0x00000000, 0xff000000, 0xff000000);
    simple_op_code_test(Opcode::MUL, 0x00000001, 0xffffffff, 0xffffffff);
    simple_op_code_test(Opcode::MUL, 0xffffffff, 0xffffffff, 0x00000001);
    simple_op_code_test(Opcode::MUL, 0xffffffff, 0x00000001, 0xffffffff);
}

fn neg(a: u32) -> u32 {
    u32::MAX - a + 1
}

#[test]
fn division_tests() {
    simple_op_code_test(Opcode::DIVU, 3, 20, 6);
    simple_op_code_test(Opcode::DIVU, 715_827_879, u32::MAX - 20 + 1, 6);
    simple_op_code_test(Opcode::DIVU, 0, 20, u32::MAX - 6 + 1);
    simple_op_code_test(Opcode::DIVU, 0, u32::MAX - 20 + 1, u32::MAX - 6 + 1);

    simple_op_code_test(Opcode::DIVU, 1 << 31, 1 << 31, 1);
    simple_op_code_test(Opcode::DIVU, 0, 1 << 31, u32::MAX - 1 + 1);

    simple_op_code_test(Opcode::DIVU, u32::MAX, 1 << 31, 0);
    simple_op_code_test(Opcode::DIVU, u32::MAX, 1, 0);
    simple_op_code_test(Opcode::DIVU, u32::MAX, 0, 0);

    simple_op_code_test(Opcode::DIV, 3, 18, 6);
    simple_op_code_test(Opcode::DIV, neg(6), neg(24), 4);
    simple_op_code_test(Opcode::DIV, neg(2), 16, neg(8));
    simple_op_code_test(Opcode::DIV, neg(1), 0, 0);

    // Overflow cases
    simple_op_code_test(Opcode::DIV, 1 << 31, 1 << 31, neg(1));
    simple_op_code_test(Opcode::REM, 0, 1 << 31, neg(1));
}

#[test]
fn remainder_tests() {
    simple_op_code_test(Opcode::REM, 7, 16, 9);
    simple_op_code_test(Opcode::REM, neg(4), neg(22), 6);
    simple_op_code_test(Opcode::REM, 1, 25, neg(3));
    simple_op_code_test(Opcode::REM, neg(2), neg(22), neg(4));
    simple_op_code_test(Opcode::REM, 0, 873, 1);
    simple_op_code_test(Opcode::REM, 0, 873, neg(1));
    simple_op_code_test(Opcode::REM, 5, 5, 0);
    simple_op_code_test(Opcode::REM, neg(5), neg(5), 0);
    simple_op_code_test(Opcode::REM, 0, 0, 0);

    simple_op_code_test(Opcode::REMU, 4, 18, 7);
    simple_op_code_test(Opcode::REMU, 6, neg(20), 11);
    simple_op_code_test(Opcode::REMU, 23, 23, neg(6));
    simple_op_code_test(Opcode::REMU, neg(21), neg(21), neg(11));
    simple_op_code_test(Opcode::REMU, 5, 5, 0);
    simple_op_code_test(Opcode::REMU, neg(1), neg(1), 0);
    simple_op_code_test(Opcode::REMU, 0, 0, 0);
}

#[test]
#[allow(clippy::unreadable_literal)]
fn shift_tests() {
    simple_op_code_test(Opcode::SLL, 0x00000001, 0x00000001, 0);
    simple_op_code_test(Opcode::SLL, 0x00000002, 0x00000001, 1);
    simple_op_code_test(Opcode::SLL, 0x00000080, 0x00000001, 7);
    simple_op_code_test(Opcode::SLL, 0x00004000, 0x00000001, 14);
    simple_op_code_test(Opcode::SLL, 0x80000000, 0x00000001, 31);
    simple_op_code_test(Opcode::SLL, 0xffffffff, 0xffffffff, 0);
    simple_op_code_test(Opcode::SLL, 0xfffffffe, 0xffffffff, 1);
    simple_op_code_test(Opcode::SLL, 0xffffff80, 0xffffffff, 7);
    simple_op_code_test(Opcode::SLL, 0xffffc000, 0xffffffff, 14);
    simple_op_code_test(Opcode::SLL, 0x80000000, 0xffffffff, 31);
    simple_op_code_test(Opcode::SLL, 0x21212121, 0x21212121, 0);
    simple_op_code_test(Opcode::SLL, 0x42424242, 0x21212121, 1);
    simple_op_code_test(Opcode::SLL, 0x90909080, 0x21212121, 7);
    simple_op_code_test(Opcode::SLL, 0x48484000, 0x21212121, 14);
    simple_op_code_test(Opcode::SLL, 0x80000000, 0x21212121, 31);
    simple_op_code_test(Opcode::SLL, 0x21212121, 0x21212121, 0xffffffe0);
    simple_op_code_test(Opcode::SLL, 0x42424242, 0x21212121, 0xffffffe1);
    simple_op_code_test(Opcode::SLL, 0x90909080, 0x21212121, 0xffffffe7);
    simple_op_code_test(Opcode::SLL, 0x48484000, 0x21212121, 0xffffffee);
    simple_op_code_test(Opcode::SLL, 0x00000000, 0x21212120, 0xffffffff);

    simple_op_code_test(Opcode::SRL, 0xffff8000, 0xffff8000, 0);
    simple_op_code_test(Opcode::SRL, 0x7fffc000, 0xffff8000, 1);
    simple_op_code_test(Opcode::SRL, 0x01ffff00, 0xffff8000, 7);
    simple_op_code_test(Opcode::SRL, 0x0003fffe, 0xffff8000, 14);
    simple_op_code_test(Opcode::SRL, 0x0001ffff, 0xffff8001, 15);
    simple_op_code_test(Opcode::SRL, 0xffffffff, 0xffffffff, 0);
    simple_op_code_test(Opcode::SRL, 0x7fffffff, 0xffffffff, 1);
    simple_op_code_test(Opcode::SRL, 0x01ffffff, 0xffffffff, 7);
    simple_op_code_test(Opcode::SRL, 0x0003ffff, 0xffffffff, 14);
    simple_op_code_test(Opcode::SRL, 0x00000001, 0xffffffff, 31);
    simple_op_code_test(Opcode::SRL, 0x21212121, 0x21212121, 0);
    simple_op_code_test(Opcode::SRL, 0x10909090, 0x21212121, 1);
    simple_op_code_test(Opcode::SRL, 0x00424242, 0x21212121, 7);
    simple_op_code_test(Opcode::SRL, 0x00008484, 0x21212121, 14);
    simple_op_code_test(Opcode::SRL, 0x00000000, 0x21212121, 31);
    simple_op_code_test(Opcode::SRL, 0x21212121, 0x21212121, 0xffffffe0);
    simple_op_code_test(Opcode::SRL, 0x10909090, 0x21212121, 0xffffffe1);
    simple_op_code_test(Opcode::SRL, 0x00424242, 0x21212121, 0xffffffe7);
    simple_op_code_test(Opcode::SRL, 0x00008484, 0x21212121, 0xffffffee);
    simple_op_code_test(Opcode::SRL, 0x00000000, 0x21212121, 0xffffffff);

    simple_op_code_test(Opcode::SRA, 0x00000000, 0x00000000, 0);
    simple_op_code_test(Opcode::SRA, 0xc0000000, 0x80000000, 1);
    simple_op_code_test(Opcode::SRA, 0xff000000, 0x80000000, 7);
    simple_op_code_test(Opcode::SRA, 0xfffe0000, 0x80000000, 14);
    simple_op_code_test(Opcode::SRA, 0xffffffff, 0x80000001, 31);
    simple_op_code_test(Opcode::SRA, 0x7fffffff, 0x7fffffff, 0);
    simple_op_code_test(Opcode::SRA, 0x3fffffff, 0x7fffffff, 1);
    simple_op_code_test(Opcode::SRA, 0x00ffffff, 0x7fffffff, 7);
    simple_op_code_test(Opcode::SRA, 0x0001ffff, 0x7fffffff, 14);
    simple_op_code_test(Opcode::SRA, 0x00000000, 0x7fffffff, 31);
    simple_op_code_test(Opcode::SRA, 0x81818181, 0x81818181, 0);
    simple_op_code_test(Opcode::SRA, 0xc0c0c0c0, 0x81818181, 1);
    simple_op_code_test(Opcode::SRA, 0xff030303, 0x81818181, 7);
    simple_op_code_test(Opcode::SRA, 0xfffe0606, 0x81818181, 14);
    simple_op_code_test(Opcode::SRA, 0xffffffff, 0x81818181, 31);
}

#[test]
#[allow(clippy::unreadable_literal)]
fn test_simple_memory_program_run() {
    let program = simple_memory_program();
    let mut runtime = plain(program, RunPolicy::default());
    runtime.run().unwrap();

    // Assert SW & LW case
    assert_eq!(runtime.register(ArchitecturalRegister::X28), 0x12348765);

    // Assert LBU cases
    assert_eq!(runtime.register(ArchitecturalRegister::X27), 0x65);
    assert_eq!(runtime.register(ArchitecturalRegister::X26), 0x87);
    assert_eq!(runtime.register(ArchitecturalRegister::X25), 0x34);
    assert_eq!(runtime.register(ArchitecturalRegister::X24), 0x12);

    // Assert LB cases
    assert_eq!(runtime.register(ArchitecturalRegister::X23), 0x65);
    assert_eq!(runtime.register(ArchitecturalRegister::X22), 0xffffff87);

    // Assert LHU cases
    assert_eq!(runtime.register(ArchitecturalRegister::X21), 0x8765);
    assert_eq!(runtime.register(ArchitecturalRegister::X20), 0x1234);

    // Assert LH cases
    assert_eq!(runtime.register(ArchitecturalRegister::X19), 0xffff8765);
    assert_eq!(runtime.register(ArchitecturalRegister::X18), 0x1234);

    // Assert SB cases
    assert_eq!(runtime.register(ArchitecturalRegister::X16), 0x12348725);
    assert_eq!(runtime.register(ArchitecturalRegister::X15), 0x12342525);
    assert_eq!(runtime.register(ArchitecturalRegister::X14), 0x12252525);
    assert_eq!(runtime.register(ArchitecturalRegister::X13), 0x25252525);

    // Assert SH cases
    assert_eq!(runtime.register(ArchitecturalRegister::X12), 0x12346525);
    assert_eq!(runtime.register(ArchitecturalRegister::X11), 0x65256525);
}
