use rv32::execution::RunRequest;
use rv32_vm::{syscalls::SyscallCode, ExecutionConfig, FastInterpreter, Image, Inst, Opcode};

#[test]
fn guest_hint_values_preserve_chunks_and_empty_inputs() {
    let mut instructions = Vec::new();
    for (code, a0, a1) in [
        (SyscallCode::HINT_READ, 0x400, 0),
        (SyscallCode::HINT_READ, 0x400, 3),
        (SyscallCode::PUBLIC_WRITE, 0x400, 3),
        (SyscallCode::HALT, 0, 0),
    ] {
        instructions.extend([
            Inst::new(Opcode::ADD, 5, 0, code as u32, false, true),
            Inst::new(Opcode::ADD, 10, 0, a0, false, true),
            Inst::new(Opcode::ADD, 11, 0, a1, false, true),
            Inst::new(Opcode::ECALL, 5, 10, 11, false, false),
        ]);
    }
    let image = Image::new(instructions, 0x0020_1000, 0x0020_1000);
    let request = RunRequest { input: vec![vec![], vec![1, 2, 3]], ..Default::default() };
    let (outcome, _) =
        FastInterpreter::new(image, request, ExecutionConfig::default()).run().unwrap();
    assert_eq!(outcome.public_output, [1, 2, 3]);
}
