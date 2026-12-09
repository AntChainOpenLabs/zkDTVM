//! Static validator-set (`BatchMode::CommonMessage`) aggregation over XMSS-128.
//!
//! In `CommonMessage` mode, each batch leaf hashes only the 32-byte validator public key
//! (`pk_seed || pk_root`, `block_len = 32`) while constraining every signature to verify
//! against the shared `common_msg_digest`. Consequently, `batch_commitment` equals the static
//! `validator_set_root` across different slots/blocks without recomputing the Merkle root per
//! message.
//!
//! Run in release mode from the workspace root:
//! ```bash
//! cargo run --release -p pq-signature --example validator_attestation
//! ```

#![allow(clippy::print_stdout)]

use std::time::Instant;

use pq_signature::{
    canonical_batch_commitment, cpu_backend, verify_pq_seal, xmss_verify, BatchEntry, BatchMode,
    Blake3Hash, PqEngine, Scheme, XmssKeypair, XmssSignedMessage,
};

fn seed16(tag: u8, id: u32) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[0] = tag;
    out[4..8].copy_from_slice(&id.to_le_bytes());
    out
}

fn hex_prefix(bytes: &[u8; 32]) -> String {
    bytes[..8].iter().map(|b| format!("{b:02x}")).collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let height: u8 = 4;
    let num_validators: u32 = 4;

    // 1. Register a static validator set and precompute its public-key Merkle root once.
    let validators: Vec<XmssKeypair> = (0..num_validators)
        .map(|i| XmssKeypair::generate::<Blake3Hash>(height, seed16(0x41, i), seed16(0x52, i)))
        .collect();

    let pk_only_entries: Vec<BatchEntry> =
        validators.iter().map(|kp| BatchEntry { pk: kp.pk, msg_digest: [0u8; 32] }).collect();
    let validator_set_root = canonical_batch_commitment(&pk_only_entries, true);
    println!(
        "Static validator_set_root ({num_validators} validators): {}...",
        hex_prefix(&validator_set_root)
    );

    let engine = PqEngine::setup(Scheme::Xmss128 { height }, None)?;
    let backend = cpu_backend();

    // 2. Attest to two distinct block roots using fresh XMSS leaf indices (`slot = 0`, `slot = 1`).
    for (slot, label) in [(0u32, "block-root-slot-100"), (1u32, "block-root-slot-101")] {
        let block_root = *blake3::hash(label.as_bytes()).as_bytes();
        let attestations: Vec<XmssSignedMessage> = validators
            .iter()
            .enumerate()
            .map(|(idx, kp)| {
                let signed =
                    kp.sign::<Blake3Hash>(slot, seed16(0x63 + slot as u8, idx as u32), block_root);
                assert!(xmss_verify::<Blake3Hash>(height, &signed));
                signed
            })
            .collect();

        let t0 = Instant::now();
        let seal = engine.prove_xmss_auto(
            &attestations,
            BatchMode::CommonMessage(block_root),
            &backend,
        )?;
        let prove_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        let (mode, stmt) = verify_pq_seal(engine.catalog(), &engine.seal_key(), &seal.bytes)?;
        let verify_ms = t1.elapsed().as_secs_f64() * 1e3;

        assert_eq!(stmt.sig_count, num_validators);
        assert_eq!(stmt.common_msg_flag, 1);
        assert_eq!(stmt.common_msg_digest, block_root);
        assert_eq!(
            stmt.batch_commitment, validator_set_root,
            "CommonMessage batch_commitment must remain equal to the static validator_set_root"
        );

        println!(
            "[slot={slot} {mode:?}] proof={} B  prove={prove_ms:.1} ms  verify={verify_ms:.2} ms  validator_root={}...  block={}...",
            seal.bytes.len(),
            hex_prefix(&stmt.batch_commitment),
            hex_prefix(&stmt.common_msg_digest),
        );
    }

    Ok(())
}
