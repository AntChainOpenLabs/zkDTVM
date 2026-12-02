//! Actual private hint and pure Keccak computation through the native Hart owner.

use prover::pipeline::CpuApplication;
use rv32_vm::{ExecutionConfig, Image};
use std::sync::Arc;
use zkdtvm::OutputHash;
use zkdtvm_e2e::Guest;

#[path = "../../../crates/proof/prover/tests/support/keccak_oracle.rs"]
mod keccak_oracle;

#[test]
fn hint_keccak_cpu_proof_uses_tracked_witness() {
    let elf = Guest::Hash.elf().unwrap();
    let image = Arc::new(Image::from_elf_bytes(elf).unwrap());
    let app = CpuApplication::prepare(image, OutputHash::Sha256.digest(elf), 96).unwrap();
    let key = app.verifying_key();
    let input: [u8; 200] = core::array::from_fn(|i| u8::from(i % 8 == 0));
    let stdin = vec![2u32.to_le_bytes().to_vec(), input.to_vec()];
    let output = app.prove_hart(stdin, ExecutionConfig::default(), Default::default()).unwrap();
    let mut state =
        std::array::from_fn(|i| u64::from_le_bytes(input[i * 8..(i + 1) * 8].try_into().unwrap()));
    keccak_oracle::reference_keccak(&mut state);
    let expected = state.into_iter().flat_map(u64::to_le_bytes).collect::<Vec<_>>();
    assert_eq!(output.public_values, expected);
    let proof = output.proof;
    proof.verify(&key, &output.public_values).unwrap();
}
