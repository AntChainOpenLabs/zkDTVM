use anyhow::Result;
use zkdtvm::{derive_seal_key, execute, GpuConfig, Input, OutputHash, Prover, Verifier};
use zkdtvm_e2e::{Guest, EXPECTED_BLAKE2B_ABC};

#[path = "support/keccak.rs"]
mod keccak;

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
    assert_eq!(report.public_output, public);
    assert_eq!(receipt.public_bytes(), public);
    let verifier = Verifier::new()?;
    verifier.verify_seal(&key, receipt.seal_bytes(), Some(&public))?;
    drop(app);

    // The hash guest reuses its SHORT destination for INIT, MID and FINAL.
    let elf = Guest::Hash.elf()?;
    let input = Input::from_frames(vec![3u32.to_le_bytes().to_vec()]);
    let key = derive_seal_key(elf, hash)?;
    let report = execute(elf, input.clone())?;
    let app = prover.prepare(elf, hash)?;
    assert_eq!(app.seal_key(), key);
    let receipt = app.prove(input)?;
    let expected = keccak::expected_pair();
    assert_eq!(report.public_output, expected);
    assert_eq!(receipt.public_bytes(), expected);
    verifier.verify_seal(&key, receipt.seal_bytes(), Some(&expected))?;
    let input = Input::from_frames(vec![4u32.to_le_bytes().to_vec()]);
    let receipt = app.prove(input)?;
    assert_eq!(receipt.public_bytes(), EXPECTED_BLAKE2B_ABC);
    verifier.verify_seal(&key, receipt.seal_bytes(), Some(&EXPECTED_BLAKE2B_ABC))?;
    Ok(())
}
