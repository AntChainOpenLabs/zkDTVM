use anyhow::Result;
use zkdtvm::{derive_seal_key, execute, CpuConfig, Input, OutputHash, Prover, Receipt, Verifier};
use zkdtvm_e2e::{Guest, EXPECTED_BLAKE2B_ABC};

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
        assert!(receipt.seal_bytes().len() <= prover::proof::TARGET_SEAL_PROOF_BYTES);
        let mut bytes = Vec::new();
        receipt.write_to(&mut bytes)?;
        assert_eq!(bytes, receipt.to_bytes());
        assert_eq!(verifier.verify_receipt_bytes(&key, &bytes)?.1, public);
        let persisted = Receipt::from_bytes(&bytes)?;
        assert_eq!(persisted.seal_bytes(), receipt.seal_bytes());
        verifier.verify_seal(&key, persisted.seal_bytes(), Some(&public))?;

        let mut changed_public = public.clone();
        changed_public[0] ^= 1;
        assert!(verifier.verify_seal(&key, persisted.seal_bytes(), Some(&changed_public)).is_err());

        let other_hash = match hash {
            OutputHash::Sha256 => OutputHash::Blake3,
            OutputHash::Blake3 => OutputHash::Sha256,
        };
        let wrong_key = derive_seal_key(elf, other_hash)?;
        assert_ne!(wrong_key, key);
        assert!(verifier.verify_seal(&wrong_key, persisted.seal_bytes(), Some(&public)).is_err());
    }
    let elf = Guest::Hash.elf()?;
    let key = derive_seal_key(elf, OutputHash::Sha256)?;
    let app = prover.prepare(elf, OutputHash::Sha256)?;
    assert_eq!(app.seal_key(), key);
    let input = Input::from_frames(vec![4u32.to_le_bytes().to_vec()]);
    let receipt = app.prove(input)?;
    assert_eq!(receipt.public_bytes(), EXPECTED_BLAKE2B_ABC);
    verifier.verify_seal(&key, receipt.seal_bytes(), Some(&EXPECTED_BLAKE2B_ABC))?;
    Ok(())
}
