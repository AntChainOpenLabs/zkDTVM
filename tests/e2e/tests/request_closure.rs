#![cfg(feature = "internal-modes")]

use prover::pipeline::CpuApplication;
use rv32_vm::{syscalls::SyscallCode, ExecutionConfig, Image, Inst, Opcode};
use std::sync::Arc;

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
    // SHA-256(empty) is the actual public-value digest of this guest.
    let output = [
        0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f, 0xb9,
        0x24, 0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b, 0x78, 0x52,
        0xb8, 0x55,
    ];
    code.push(add(5, SyscallCode::COMMIT as u32));
    for (index, word) in output.chunks_exact(4).enumerate() {
        code.extend([
            add(10, index as u32),
            add(11, u32::from_le_bytes(word.try_into().unwrap())),
            ecall(),
        ]);
    }
    code.extend([add(5, SyscallCode::HALT as u32), add(10, 0), ecall()]);
    let image = Arc::new(Image::new(code, 0x200000, 0x200000));
    let app = CpuApplication::prepare_with_test_capacity(Arc::clone(&image), [0x51; 32], 96, 4)
        .expect("derive native and recursive keys before stdin");
    let key = app.verifying_key();
    let stdin = vec![vec![1, 2, 3, 4, 5]];

    let core = app
        .prove_hart(stdin.clone(), ExecutionConfig::default(), Default::default())
        .expect("produce actual Hart regions");
    let bundle = core.proof;
    let exec_shards = bundle
        .regions
        .iter()
        .filter(|region| region.profile == prover_core::schema::manifest::profile::Profile::Cpu)
        .count();
    assert!(exec_shards > 1, "the CPU capacity must exercise independent shard closure");
    assert_eq!(prover::application::OutputHash::Sha256.digest(&core.public_values), output);
    bundle.verify(&key, &core.public_values).expect("trusted complete direct Hart verification");

    let sealed = app
        .prove_seal_from(
            stdin,
            ExecutionConfig::default(),
            Default::default(),
            std::time::Instant::now(),
        )
        .expect("prove the same normal request through the prepared Bridge readers and Seal");
    let proof = sealed.proof;
    key.verify_seal(&proof, &sealed.public_values).unwrap();
    assert_eq!(prover::application::OutputHash::Sha256.digest(&sealed.public_values), output);
}
