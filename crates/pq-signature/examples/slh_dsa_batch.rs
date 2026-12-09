//! Stateless SLH-DSA-128s-style (`d = 6, h' = 11, a = 12, k = 14`, target-sum WOTS+C, BLAKE3)
//! proving example.
//!
//! Generates a keypair and signature for this zk-oriented SLH-DSA variant (not wire-interoperable
//! with NIST FIPS 205), produces a `< 300 KB` `PQ_SEAL` proof on CPU, and independently verifies
//! it via `verify_pq_seal`.
//!
//! Run in release mode from the workspace root:
//! ```bash
//! cargo run --release -p pq-signature --example slh_dsa_batch
//! ```

#![allow(clippy::print_stdout)]

use std::time::Instant;

use pq_signature::{
    canonical_batch_commitment, cpu_backend, slh_dsa_verify, verify_pq_seal, BatchEntry, BatchMode,
    Blake3Hash, PqEngine, PqSealMode, Scheme, SlhDsaKeypair, SlhDsaSignedMessage,
};

fn hex_prefix(bytes: &[u8; 32]) -> String {
    bytes[..8].iter().map(|b| format!("{b:02x}")).collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let sk_seed = [0x17u8; 16];
    let pk_seed = [0x29u8; 16];
    let r_seed = [0x3bu8; 16];
    let msg_digest = *blake3::hash(b"stateless-slh-dsa-transaction").as_bytes();

    let t_key = Instant::now();
    let kp = SlhDsaKeypair::generate::<Blake3Hash>(sk_seed, pk_seed);
    let signed = kp.sign::<Blake3Hash>(r_seed, msg_digest);
    assert!(slh_dsa_verify::<Blake3Hash>(&signed), "reference SLH-DSA verification failed");
    println!(
        "Generated and verified real SLH-DSA-128s signature in {:.1} ms",
        t_key.elapsed().as_secs_f64() * 1e3
    );

    let batch: Vec<SlhDsaSignedMessage> = vec![signed];
    let entries: Vec<BatchEntry> = batch.iter().map(SlhDsaSignedMessage::entry).collect();
    let expected_root = canonical_batch_commitment(&entries, false);

    let engine = PqEngine::setup(Scheme::SlhDsa128s, None)?;
    let backend = cpu_backend();

    let t0 = Instant::now();
    let seal = engine.prove_slh_dsa_auto(&batch, BatchMode::MultiMessage, &backend)?;
    let prove_ms = t0.elapsed().as_secs_f64() * 1e3;

    let t1 = Instant::now();
    let (mode, stmt) = verify_pq_seal(engine.catalog(), &engine.seal_key(), &seal.bytes)?;
    let verify_ms = t1.elapsed().as_secs_f64() * 1e3;

    assert_eq!(mode, PqSealMode::Direct);
    assert_eq!(stmt.sig_count, 1);
    assert_eq!(stmt.batch_commitment, expected_root);
    println!(
        "[SLH-DSA-128s {mode:?}] proof={} B  prove={prove_ms:.1} ms  verify={verify_ms:.2} ms  root={}...",
        seal.bytes.len(),
        hex_prefix(&stmt.batch_commitment),
    );

    Ok(())
}
