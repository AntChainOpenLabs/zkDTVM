//! End-to-end XMSS-128 batch aggregation and independent `whir-verify` verification.
//!
//! Demonstrates:
//! 1. Generating real XMSS-128 keypairs and target-sum WOTS+C signatures (`Blake3Hash`).
//! 2. Aggregating a small batch with `DirectSeal` (`prove_xmss_auto`).
//! 3. Aggregating across multiple leaves with recursive `LeafSealPair` (`prove_xmss_recursive`).
//! 4. Independently verifying both `< 300 KB` terminal proofs against the 32-byte `PqSealKey`.
//!
//! Run in release mode from the workspace root:
//! ```bash
//! cargo run --release -p pq-signature --example xmss_aggregation
//! ```

#![allow(clippy::print_stdout)]

use std::time::Instant;

use pq_signature::{
    canonical_batch_commitment, cpu_backend, verify_pq_seal, xmss_verify, BatchEntry, BatchMode,
    Blake3Hash, PqEngine, PqSealMode, Scheme, XmssKeypair, XmssSignedMessage,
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
    // Height 4 (16 one-time leaves per keypair) keeps keygen instant for this demo;
    // production deployments typically use `DEFAULT_XMSS_HEIGHT = 16` (65,536 leaves).
    let height: u8 = 4;
    let count: u32 = 4;

    println!("Generating {count} XMSS-128 (h={height}) keypairs and signatures...");
    let mut batch: Vec<XmssSignedMessage> = Vec::with_capacity(count as usize);
    for i in 0..count {
        let kp = XmssKeypair::generate::<Blake3Hash>(height, seed16(0x11, i), seed16(0x22, i));
        let msg = *blake3::hash(format!("tx-payload-{i}").as_bytes()).as_bytes();
        let signed = kp.sign::<Blake3Hash>(i, seed16(0x33, i), msg);
        assert!(xmss_verify::<Blake3Hash>(height, &signed), "reference XMSS verification failed");
        batch.push(signed);
    }

    let entries: Vec<BatchEntry> = batch.iter().map(XmssSignedMessage::entry).collect();
    let expected_root = canonical_batch_commitment(&entries, false);

    let t_setup = Instant::now();
    let engine = PqEngine::setup(Scheme::Xmss128 { height }, None)?;
    let backend = cpu_backend();
    println!(
        "PqEngine ready in {:.2}s (seal_key={}...)",
        t_setup.elapsed().as_secs_f64(),
        hex_prefix(engine.seal_key().as_bytes()),
    );

    // 1. DirectSeal path (automatic for small batches).
    let t0 = Instant::now();
    let direct = engine.prove_xmss_auto(&batch, BatchMode::MultiMessage, &backend)?;
    let direct_ms = t0.elapsed().as_secs_f64() * 1e3;

    let t1 = Instant::now();
    let (mode, stmt) = verify_pq_seal(engine.catalog(), &engine.seal_key(), &direct.bytes)?;
    let verify_ms = t1.elapsed().as_secs_f64() * 1e3;
    assert_eq!(mode, PqSealMode::Direct);
    assert_eq!(stmt.sig_count, count);
    assert_eq!(stmt.batch_commitment, expected_root);
    println!(
        "[DirectSeal]   sigs={}  proof={} B  prove={:.1} ms  verify={:.2} ms  root={}...",
        stmt.sig_count,
        direct.bytes.len(),
        direct_ms,
        verify_ms,
        hex_prefix(&stmt.batch_commitment),
    );

    // 2. Recursive path (`leaf_cap = 2` splits 4 signatures into 2 leaves -> `LeafSealPair`).
    let t2 = Instant::now();
    let recursive = engine.prove_xmss_recursive(&batch, BatchMode::MultiMessage, 2, &backend)?;
    let rec_ms = t2.elapsed().as_secs_f64() * 1e3;

    let t3 = Instant::now();
    let (rec_mode, rec_stmt) =
        verify_pq_seal(engine.catalog(), &engine.seal_key(), &recursive.bytes)?;
    let rec_verify_ms = t3.elapsed().as_secs_f64() * 1e3;
    assert_eq!(rec_mode, PqSealMode::LeafSealPair);
    assert_eq!(rec_stmt.sig_count, count);
    assert_eq!(rec_stmt.batch_commitment, expected_root);
    println!(
        "[LeafSealPair] sigs={}  proof={} B  prove={:.1} ms  verify={:.2} ms  root={}...",
        rec_stmt.sig_count,
        recursive.bytes.len(),
        rec_ms,
        rec_verify_ms,
        hex_prefix(&rec_stmt.batch_commitment),
    );

    Ok(())
}
