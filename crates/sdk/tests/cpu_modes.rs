//! Ordinary CPU proving and independent trusted-key reload.
use rv64_vm::syscalls::SyscallCode;
use std::{
    path::{Path, PathBuf},
    process::Command,
};
use zkdtvm::{CpuConfig, Input, OutputHash, Prover, Receipt, SealKey, Verifier};

#[path = "../../proof/prover/tests/support/mixed.rs"]
mod mixed;
use mixed::{fixture_elf, DEFAULT_BASE, HIGH_BASE};

// 2,049 eight-byte cells with three valid bytes in the last cell.
const LONG_FRAME: usize = 2048 * 8 + 3;

fn directory() -> PathBuf {
    std::env::var_os("ZKDTVM_TEST_SDK_ARTIFACTS").map_or_else(
        || std::env::temp_dir().join(format!("zkdtvm-sdk-cpu-modes-{}", std::process::id())),
        PathBuf::from,
    )
}

fn prepare_fixture(alias_and_oracle: bool) -> (zkdtvm::App, SealKey) {
    let elf = fixture_elf(alias_and_oracle, DEFAULT_BASE);
    let hash = OutputHash::Sha256;
    let key = zkdtvm::derive_seal_key(&elf, hash).unwrap();
    let prover = Prover::cpu(CpuConfig::default()).unwrap();
    let app = prover.prepare(&elf, hash).unwrap();
    assert_eq!(app.seal_key(), key);
    (app, key)
}

fn prove_case(app: &zkdtvm::App, key: SealKey, directory: &Path, calls: u32, frame: Vec<u8>) {
    std::fs::create_dir_all(directory).unwrap();
    std::fs::write(directory.join("application.id"), key.as_bytes()).unwrap();
    let mut input = Input::new();
    input.write_u32(calls).write_frame(frame);
    let receipt = app.prove(input).unwrap();
    assert!(receipt.public_bytes().is_empty());
    Verifier::new().unwrap().verify_receipt(&key, &receipt).unwrap();
    std::fs::write(directory.join("receipt.bin"), receipt.to_bytes()).unwrap();
    let output = Command::new(std::env::current_exe().unwrap())
        .env("ZKDTVM_TEST_SDK_ARTIFACTS", directory)
        .args(["--exact", "verify_saved", "--ignored", "--format", "pretty", "--color", "never"])
        .output()
        .unwrap();
    let passed = String::from_utf8_lossy(&output.stdout)
        .lines()
        .any(|line| line == "test verify_saved ... ok");
    assert!(output.status.success() && passed, "{output:?}");
}

#[test]
#[ignore = "full high-address CPU and optional CUDA proof"]
fn high_pc_and_sparse_memory() {
    let elf = fixture_elf(false, HIGH_BASE);
    let hash = OutputHash::Sha256;
    let key = zkdtvm::derive_seal_key(&elf, hash).unwrap();
    let mut input = Input::new();
    input.write_u32(1).write_frame(vec![1, 2, 3]);
    let report = zkdtvm::execute(&elf, input.clone()).unwrap();
    assert_eq!(report.exit_code, 0);
    assert!(report.public_output.is_empty());
    let verify = |prover: Prover| {
        let app = prover.prepare(&elf, hash).unwrap();
        assert_eq!(app.seal_key(), key);
        let receipt = app.prove(input.clone()).unwrap();
        assert_eq!(receipt.cycles(), Some(report.cycles));
        assert!(receipt.public_bytes().is_empty());
        Verifier::new().unwrap().verify_seal(&key, receipt.seal_bytes(), Some(&[])).unwrap();
    };
    verify(Prover::cpu(CpuConfig::default()).unwrap());
    #[cfg(feature = "cuda")]
    verify(Prover::cuda(zkdtvm::GpuConfig::new(vec![0])).unwrap());
}

#[test]
fn execute_rejects_elf32() {
    use zkdtvm::{ExecutionError, ProveError};

    // ELF32 has a 52-byte header and a 32-byte program header.
    let base = DEFAULT_BASE as u32;
    let mut elf = [0u8; 88];
    elf[..7].copy_from_slice(b"\x7fELF\x01\x01\x01");
    elf[16..20].copy_from_slice(&[2, 0, 243, 0]); // ET_EXEC, EM_RISCV
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..28].copy_from_slice(&base.to_le_bytes());
    elf[28..32].copy_from_slice(&52u32.to_le_bytes());
    elf[40..46].copy_from_slice(&[52, 0, 32, 0, 1, 0]);
    let segment = [1, 84, base, base, 4, 4, 5, 4]; // PT_LOAD, PF_R | PF_X
    for (dst, word) in elf[52..84].chunks_exact_mut(4).zip(segment) {
        dst.copy_from_slice(&word.to_le_bytes());
    }
    elf[84..].copy_from_slice(&0x73u32.to_le_bytes()); // ECALL
    assert!(matches!(
        zkdtvm::execute(&elf, Input::new()),
        Err(ProveError::Execute(ExecutionError::Image(rv64::ImageError::Layout(
            "expected a little-endian RISC-V ELF64 executable"
        ))))
    ));
}

#[test]
fn rv64_cpu_fixtures_execute() {
    for alias_and_oracle in [false, true] {
        let mut input = Input::new();
        input.write_u32(1).write_frame(vec![1, 2, 3, 4, 5]);
        let report = zkdtvm::execute(&fixture_elf(alias_and_oracle, DEFAULT_BASE), input).unwrap();
        assert_eq!(report.exit_code, 0);
        assert!(report.public_output.is_empty());
        let counts = &report.profile.syscall_counts;
        assert_eq!(counts[SyscallCode::KECCAK_PERMUTE], 1);
        assert_eq!(counts[SyscallCode::SHA_EXTEND], 1);
        assert_eq!(counts[SyscallCode::SHA_COMPRESS], 1);
        assert_eq!(counts[SyscallCode::COMMIT], 8);
        assert_eq!(counts[SyscallCode::HINT_READ], if alias_and_oracle { 4 } else { 2 });
    }
}

#[test]
#[ignore = "complete ordinary CPU chain; release only"]
fn ordinary_cpu_small_seal() {
    let (app, key) = prepare_fixture(false);
    prove_case(&app, key, &directory(), 1, vec![1, 2, 3, 4, 5]);
}

#[test]
#[ignore = "dynamic frame lengths, zero/multiple function batches and boundary tails"]
fn ordinary_cpu_dynamic_seals() {
    let (app, key) = prepare_fixture(false);
    for (calls, frame) in [(0u32, vec![]), (1, vec![0xa5; 8]), (129, vec![0xa5; LONG_FRAME])] {
        prove_case(&app, key, &directory().join(format!("calls-{calls}")), calls, frame);
    }
}

#[test]
#[ignore = "aliasing and oracle reads through the full CPU Seal pipeline"]
fn ordinary_cpu_alias_and_oracle() {
    let (app, key) = prepare_fixture(true);
    prove_case(&app, key, &directory().join("alias-and-oracle"), 1, vec![0xa5; LONG_FRAME]);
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
