use prover::pipeline::CpuApplication;
use prover_core::schema::manifest::profile::Profile;
use rv64_vm::{syscalls::SyscallCode, ExecutionConfig, Image, Inst, Opcode};
use std::sync::Arc;

const EMPTY_OUTPUT_SHA256: [u8; 32] = [
    0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f, 0xb9, 0x24,
    0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b, 0x78, 0x52, 0xb8, 0x55,
];

#[test]
fn capture_windows_feed_physical_request_and_complete_native_closure() {
    let add = |register, value| Inst::new(Opcode::ADD, register, 0, value, false, true);
    let ecall = || Inst::new(Opcode::ECALL, 5, 10, 11, false, false);
    let mut code = vec![add(6, 1); 70];
    code.extend([
        add(5, SyscallCode::HINT_LEN as u32),
        ecall(),
        add(5, SyscallCode::HINT_READ as u32),
        add(10, 0x4000),
        add(11, 5),
        ecall(),
        add(14, 0x4000),
        Inst::new(Opcode::LW, 15, 14, 0, false, true),
        add(14, 0x3000),
        Inst::new(Opcode::SW, 15, 14, 0, false, true),
    ]);
    // Open two independent destinations, then reuse the first after FINAL.
    // The intervening instructions carry the open calls across window and shard boundaries.
    for (op, dst) in [
        (SyscallCode::KECCAK256_INIT, 0x6004),
        (SyscallCode::KECCAK256_INIT, 0x7000),
        (SyscallCode::KECCAK256_MID, 0x6004),
        (SyscallCode::KECCAK256_FINAL, 0x7000),
        (SyscallCode::KECCAK256_FINAL, 0x6004),
        (SyscallCode::KECCAK256_SHORT, 0x6004),
    ] {
        code.extend([add(5, op as u32), add(10, dst), add(11, 0x8000), ecall()]);
        code.extend([add(6, 1); 17]);
    }
    code.push(add(5, SyscallCode::COMMIT as u32));
    for (index, word) in EMPTY_OUTPUT_SHA256.chunks_exact(4).enumerate() {
        code.extend([
            add(10, index as u32),
            add(11, u32::from_le_bytes(word.try_into().unwrap())),
            ecall(),
        ]);
    }
    code.extend([add(5, SyscallCode::HALT as u32), add(10, 0), ecall()]);
    let image = Arc::new(Image::new(code, 0x200000, 0x200000));
    let app = CpuApplication::prepare_with_test_capacity((image, Arc::from([])), [0x51; 32], 96, 4)
        .expect("derive native and recursive keys before stdin");
    let key = app.verifying_key();
    let stdin = vec![vec![1, 2, 3, 4, 5]];

    let core = app
        .prove_hart(stdin.clone(), ExecutionConfig::default(), Default::default())
        .expect("produce actual Hart regions");
    let bundle = core.proof;
    let exec_shards = bundle.regions.iter().filter(|region| region.profile == Profile::Cpu).count();
    assert!(exec_shards > 1, "the CPU capacity must exercise independent shard closure");
    assert!(core.public_values.is_empty());
    bundle.verify(&key, &[]).expect("trusted complete direct Hart verification");

    let sealed = app
        .prove_seal_from(
            stdin,
            ExecutionConfig::default(),
            Default::default(),
            std::time::Instant::now(),
        )
        .expect("prove the same normal request through the prepared Bridge readers and Seal");
    let proof = sealed.proof;
    assert!(sealed.public_values.is_empty());
    key.verify_seal(&proof, &[]).unwrap();
}
