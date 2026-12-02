#![cfg(feature = "cuda")]

use anyhow::Result;
use zkdtvm::{derive_seal_key, execute, GpuConfig, Input, OutputHash, Prover, Verifier};
use zkdtvm_e2e::Guest;

#[test]
fn cuda_proving_uses_the_cpu_derived_key() -> Result<()> {
    let devices = std::env::var("ZKDTVM_TEST_CUDA_DEVICES")
        .unwrap_or_else(|_| "0".into())
        .split(',')
        .map(str::parse)
        .collect::<Result<Vec<usize>, _>>()?;
    let elf = Guest::Minimal.elf()?;
    let hash = OutputHash::Sha256;
    let key = derive_seal_key(elf, hash)?;
    let prover = Prover::cuda(GpuConfig::new(devices))?;
    let app = prover.prepare(elf, hash)?;
    assert_eq!(app.seal_key(), key);
    let report = execute(elf, Input::new())?;
    let receipt = app.prove(Input::new())?;
    assert_eq!(receipt.cycles(), Some(report.cycles));
    let public = [55u32.to_le_bytes(), 89u32.to_le_bytes()].concat();
    Verifier::new()?.verify_seal(&key, receipt.seal_bytes(), Some(&public))?;
    Ok(())
}
