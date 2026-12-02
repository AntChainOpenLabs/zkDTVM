#![cfg(feature = "cpu")]

use zkdtvm::{execute, CpuConfig, Input, OutputHash, ProveError, Prover};

#[test]
fn invalid_elf_preserves_preparation_error() {
    let result =
        Prover::cpu(CpuConfig::default()).unwrap().prepare(b"invalid ELF", OutputHash::Sha256);
    assert!(matches!(result, Err(ProveError::Prepare(_))));
    assert!(matches!(execute(b"invalid ELF", Input::new()), Err(ProveError::Execute(_))));
}
