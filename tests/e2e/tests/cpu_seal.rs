use anyhow::Result;
use zkdtvm::{derive_seal_key, execute, CpuConfig, Input, OutputHash, Prover, Receipt, Verifier};
use zkdtvm_e2e::Guest;

#[test]
fn cpu_proving_and_key_only_agree_for_each_output_hash() -> Result<()> {
    let prover = Prover::cpu(CpuConfig::default())?;
    let verifier = Verifier::new()?;
    let public = [55u32.to_le_bytes(), 89u32.to_le_bytes()].concat();
    for (guest, hash) in
        [(Guest::Minimal, OutputHash::Sha256), (Guest::MinimalBlake3, OutputHash::Blake3)]
    {
        let elf = guest.elf()?;
        let key = derive_seal_key(elf, hash)?;
        let app = prover.prepare(elf, hash)?;
        assert_eq!(app.seal_key(), key);
        let report = execute(elf, Input::new())?;
        let receipt = app.prove(Input::new())?;
        assert_eq!(receipt.cycles(), Some(report.cycles));
        assert_eq!(receipt.public_bytes(), public);
        assert!(receipt.seal_bytes().len() <= 285_000);
        let persisted = Receipt::from_bytes(&receipt.to_bytes())?;
        assert_eq!(persisted.seal_bytes(), receipt.seal_bytes());
        verifier.verify_seal(&key, persisted.seal_bytes(), Some(&public))?;
    }
    Ok(())
}
