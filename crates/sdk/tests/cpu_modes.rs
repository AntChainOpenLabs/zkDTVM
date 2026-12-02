//! Ordinary CPU proving and independent trusted-key reload.
#![cfg(feature = "cpu")]

use std::{
    path::{Path, PathBuf},
    process::Command,
};
use zkdtvm::{CpuConfig, Input, OutputHash, Prover, Receipt, SealKey, Verifier};

fn directory() -> PathBuf {
    std::env::var_os("ZKDTVM_TEST_SDK_ARTIFACTS").map_or_else(
        || std::env::temp_dir().join(format!("zkdtvm-sdk-cpu-modes-{}", std::process::id())),
        PathBuf::from,
    )
}

// A small real RV32 ELF reads two frames, computes Keccak and SHA in guest RAM and
// commits the digest of its empty public output. The ELF is ordinary input to
// prepare; the prover has no fixture-specific branch or expected answer.
fn small_elf() -> Vec<u8> {
    small_elf_with_prefix(false)
}

fn small_elf_with_prefix(private_prefix: bool) -> Vec<u8> {
    use rv32_vm::syscalls::SyscallCode;
    let mut code = Vec::<u32>::new();
    let addi =
        |rd: u32, rs: u32, value: u32| ((value & 4095) << 20) | (rs << 15) | (rd << 7) | 0x13;
    let load = |code: &mut Vec<u32>, rd: u32, value: u32| {
        let high = value.wrapping_add(2048) & !4095;
        code.push(high | (rd << 7) | 0x37);
        code.push(addi(rd, rd, value.wrapping_sub(high)));
    };
    let call = |code: &mut Vec<u32>, syscall: SyscallCode, a: u32, b: u32| {
        load(code, 5, syscall as u32);
        load(code, 10, a);
        load(code, 11, b);
        code.push(0x73);
    };
    call(&mut code, SyscallCode::HINT_LEN, 0, 0);
    call(&mut code, SyscallCode::HINT_READ, 0x800, 4);
    load(&mut code, 21, 0x800);
    code.push((21 << 15) | (2 << 12) | (20 << 7) | 0x03); // lw s4,0(s5)
    call(&mut code, SyscallCode::HINT_LEN, 0, 0);
    code.push(addi(11, 5, 0)); // HINT_LEN returns the actual length in t0.
    load(&mut code, 5, SyscallCode::HINT_READ as u32);
    load(&mut code, 10, 0x900);
    code.push(0x73);
    let branch = |rs: u32, nonzero: bool, offset: i32| {
        let offset = offset as u32;
        ((offset >> 12 & 1) << 31)
            | ((offset >> 5 & 63) << 25)
            | (rs << 15)
            | ((nonzero as u32) << 12)
            | ((offset >> 1 & 15) << 8)
            | ((offset >> 11 & 1) << 7)
            | 0x63
    };
    let check = code.len();
    code.push(0); // beq s4,zero,done
    let body = code.len();
    call(&mut code, SyscallCode::KECCAK_PERMUTE, 0x800, 0);
    call(&mut code, SyscallCode::SHA_EXTEND, 0xb00, 0);
    call(&mut code, SyscallCode::SHA_COMPRESS, 0xb00, 0xc00);
    load(&mut code, 21, 256);
    code.push(addi(21, 21, u32::MAX));
    code.push(branch(21, true, -4));
    code.push(addi(20, 20, u32::MAX));
    code.push(branch(20, true, (body as i32 - code.len() as i32) * 4));
    code[check] = branch(20, false, (code.len() as i32 - check as i32) * 4);
    if private_prefix {
        // Reuse the normal U256 read/read and write/write alias history.
        // The actual four arguments bind both input pointers and both outputs.
        for i in 0..64u32 {
            load(&mut code, 21, 0x1000 + 4 * i);
            load(&mut code, 22, 0xa5a5_0000 ^ i.wrapping_mul(0x0102_0304));
            code.push((22 << 20) | (21 << 15) | (2 << 12) | 0x23);
        }
        load(&mut code, 12, 0x2000);
        load(&mut code, 13, 0x2000);
        call(&mut code, SyscallCode::U256XU2048_MUL, 0x1000, 0x1000);
        // Push the two frames of sqrt(4) modulo 11 ahead of the host input.
        load(&mut code, 21, 0x10000);
        load(&mut code, 22, 0x0100_0000);
        code.push((22 << 20) | (21 << 15) | (2 << 12) | 0x23);
        load(&mut code, 21, 0x10004);
        load(&mut code, 22, 0x0002_0b04);
        code.push((22 << 20) | (21 << 15) | (2 << 12) | 0x23);
        call(&mut code, SyscallCode::HINT_ORACLE, abi::OracleId::FpSqrt.pack_arg0(7), 0x10000);
        call(&mut code, SyscallCode::HINT_LEN, 0, 0);
        call(&mut code, SyscallCode::HINT_READ, 0x50000, 1);
        call(&mut code, SyscallCode::HINT_READ, 0x50004, 1);
    }
    let digest = OutputHash::Sha256.digest(&[]);
    for (index, bytes) in digest.chunks_exact(4).enumerate() {
        call(
            &mut code,
            SyscallCode::COMMIT,
            index as u32,
            u32::from_le_bytes(bytes.try_into().unwrap()),
        );
    }
    call(&mut code, SyscallCode::HALT, 0, 0);
    let base = 0x0020_1000u32;
    let size = code.len() as u32 * 4;
    let section_offset = 256 + size;
    let mut elf = vec![0; section_offset as usize + 40];
    elf[..7].copy_from_slice(b"\x7fELF\x01\x01\x01");
    elf[16..20].copy_from_slice(&[2, 0, 243, 0]);
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..28].copy_from_slice(&base.to_le_bytes());
    elf[28..32].copy_from_slice(&52u32.to_le_bytes());
    elf[32..36].copy_from_slice(&section_offset.to_le_bytes());
    elf[40..50].copy_from_slice(&[52, 0, 32, 0, 1, 0, 40, 0, 1, 0]);
    for (i, word) in [1, 256, base, base, size, size, 5, 4].into_iter().enumerate() {
        elf[52 + i * 4..56 + i * 4].copy_from_slice(&word.to_le_bytes());
    }
    for (i, word) in code.into_iter().enumerate() {
        elf[256 + i * 4..260 + i * 4].copy_from_slice(&word.to_le_bytes());
    }
    elf
}

fn prove_case(app: &zkdtvm::App, directory: &Path, calls: u32, frame: Vec<u8>) {
    std::fs::create_dir_all(directory).unwrap();
    let key = app.seal_key();
    std::fs::write(directory.join("application.id"), key.as_bytes()).unwrap();
    let mut input = Input::new();
    input.write_u32(calls).write_frame(frame);
    let receipt = app.prove(input).unwrap();
    assert!(receipt.public_bytes().is_empty());
    Verifier::new().unwrap().verify_receipt(&key, &receipt).unwrap();
    std::fs::write(directory.join("receipt.bin"), receipt.to_bytes()).unwrap();
    let status = Command::new(std::env::current_exe().unwrap())
        .env("ZKDTVM_TEST_SDK_ARTIFACTS", directory)
        .args(["--exact", "verify_saved", "--ignored", "--nocapture"])
        .status()
        .unwrap();
    assert!(status.success());
}

#[test]
#[ignore = "complete ordinary CPU chain; release only"]
fn ordinary_cpu_small_seal() {
    let prover = Prover::cpu(CpuConfig::default()).unwrap();
    let app = prover.prepare(&small_elf(), OutputHash::Sha256).unwrap();
    prove_case(&app, &directory(), 1, vec![1, 2, 3, 4, 5]);
}

#[test]
#[ignore = "dynamic frame lengths, zero/multiple function batches and boundary tails"]
fn ordinary_cpu_dynamic_seals() {
    let prover = Prover::cpu(CpuConfig::default()).unwrap();
    let app = prover.prepare(&small_elf(), OutputHash::Sha256).unwrap();
    for (calls, frame) in
        [(0u32, vec![]), (1, vec![1, 2, 3, 4, 5]), (129, vec![0xa5; (2 * (1 << 11) + 1) * 4 - 1])]
    {
        prove_case(&app, &directory().join(format!("calls-{calls}")), calls, frame);
    }
}

#[test]
#[ignore = "private prefix and rollback through the full CPU Seal pipeline"]
fn ordinary_cpu_private_prefix() {
    let prover = Prover::cpu(CpuConfig::default()).unwrap();
    let app = prover.prepare(&small_elf_with_prefix(true), OutputHash::Sha256).unwrap();
    prove_case(
        &app,
        &directory().join("private-prefix"),
        1,
        vec![0xa5; (2 * (1 << 11) + 1) * 4 - 1],
    );
}

#[test]
#[ignore = "independent verifier invoked by the parent integration test"]
fn verify_saved() {
    let directory = directory();
    let raw = std::fs::read(directory.join("application.id")).unwrap();
    let key = SealKey::from_bytes(raw.try_into().unwrap());
    assert_eq!(key.to_uri().parse::<SealKey>().unwrap(), key);
    let receipt =
        Receipt::from_bytes(&std::fs::read(directory.join("receipt.bin")).unwrap()).unwrap();
    Verifier::new().unwrap().verify_receipt(&key, &receipt).unwrap();
    assert!(receipt.public_bytes().is_empty());
}
