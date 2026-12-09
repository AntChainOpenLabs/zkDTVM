//! Public API integration tests exercising `pq-signature` strictly from an external consumer view.

use pq_signature::{
    canonical_batch_commitment, cpu_backend, fast_sign_synthetic, fast_sign_synthetic_slh,
    slh_dsa_verify, verify_pq_seal, xmss_verify, BatchEntry, BatchMode, Blake3Hash,
    KeccakShakeHash, PqEngine, PqHashSpec, PqSealKey, PqSealMode, Scheme, XmssKeypair,
    XmssSignedMessage, DEFAULT_XMSS_HEIGHT, MAX_XMSS_HEIGHT,
};

/// KoalaBear prime field order `p = 2^31 - 2^24 + 1`.
const KOALABEAR_ORDER: u32 = (1u32 << 31) - (1u32 << 24) + 1;

fn seed16(tag: u8, id: u32) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[0] = tag;
    out[4..8].copy_from_slice(&id.to_le_bytes());
    out
}

/// Locate the byte offset of the little-endian `u32` `sig_count` inside a bare `PQ_SEAL` header.
fn locate_sig_count_offset(bare: &[u8]) -> usize {
    // MAGIC(8) + WIRE_VERSION(2) + mode(1) + commitment(32)
    let mut off = 8 + 2 + 1 + 32;
    let allowed_len = usize::from(bare[off]);
    off += 1 + allowed_len + 8; // allowed_chips + required_mask(8)
    let prep_len = usize::from(bare[off]);
    off += 1 + 2 * prep_len + 2; // prep_chips + width_limit(2)
    off += 4 * 32; // remaining 4 mode pins
    off += 4 + 4; // statement.version(4) + statement.scheme_tag(4)
    off
}

#[test]
fn seal_key_and_scheme_tag_invariants() {
    let raw = [0x5au8; 32];
    let key = PqSealKey::from_bytes(raw);
    assert_eq!(key.as_bytes(), &raw);

    assert_ne!(
        Scheme::Xmss128 { height: 4 }.tag(Blake3Hash::HASH_ID),
        Scheme::Xmss128 { height: 16 }.tag(Blake3Hash::HASH_ID),
    );
    assert_ne!(
        Scheme::Xmss128 { height: 16 }.tag(Blake3Hash::HASH_ID),
        Scheme::SlhDsa128s.tag(Blake3Hash::HASH_ID),
    );
    assert_ne!(
        Scheme::SlhDsa128s.tag(Blake3Hash::HASH_ID),
        Scheme::SlhDsa128s.tag(KeccakShakeHash::HASH_ID),
    );
}

#[test]
fn reference_verifiers_reject_tampered_signatures() {
    let height = 4u8;
    let kp = XmssKeypair::generate::<Blake3Hash>(height, seed16(1, 0), seed16(2, 0));
    let msg = *blake3::hash(b"authentic-message").as_bytes();
    let valid = kp.sign::<Blake3Hash>(3, seed16(3, 0), msg);
    assert!(xmss_verify::<Blake3Hash>(height, &valid));

    // Invalid XMSS height rejected cleanly.
    assert!(!xmss_verify::<Blake3Hash>(0, &valid));
    assert!(!xmss_verify::<Blake3Hash>(MAX_XMSS_HEIGHT + 1, &valid));

    // Tampered message digest, WOTS signature node, and Merkle sibling node.
    let mut bad_msg = valid.clone();
    bad_msg.msg_digest[0] ^= 0x01;
    assert!(!xmss_verify::<Blake3Hash>(height, &bad_msg));

    let mut bad_wots = valid.clone();
    bad_wots.sig.wots_sig[0][0] ^= 0x80;
    assert!(!xmss_verify::<Blake3Hash>(height, &bad_wots));

    let mut bad_path = valid;
    bad_path.sig.auth_path[0][0] ^= 0x04;
    assert!(!xmss_verify::<Blake3Hash>(height, &bad_path));

    // Tampered SLH-DSA message and FORS secret value.
    let slh_valid = fast_sign_synthetic_slh::<Blake3Hash>(
        seed16(4, 0),
        seed16(5, 0),
        seed16(6, 0),
        msg,
        [0x2a; 16],
    );
    assert!(slh_dsa_verify::<Blake3Hash>(&slh_valid));

    let mut bad_slh_msg = slh_valid.clone();
    bad_slh_msg.msg_digest[31] ^= 0x01;
    assert!(!slh_dsa_verify::<Blake3Hash>(&bad_slh_msg));

    let mut bad_slh_fors = slh_valid;
    bad_slh_fors.sig.fors_sigs[0].sk[0] ^= 0x40;
    assert!(!slh_dsa_verify::<Blake3Hash>(&bad_slh_fors));
}

#[test]
fn common_message_commitment_is_message_independent_and_tampered_seals_fail() {
    let height = 4u8;
    let validators: Vec<XmssKeypair> = (0..2u32)
        .map(|i| XmssKeypair::generate::<Blake3Hash>(height, seed16(0x10, i), seed16(0x20, i)))
        .collect();
    let expected_validator_root = canonical_batch_commitment(
        &validators
            .iter()
            .map(|kp| BatchEntry { pk: kp.pk, msg_digest: [0u8; 32] })
            .collect::<Vec<_>>(),
        true,
    );

    let engine = PqEngine::setup(Scheme::Xmss128 { height }, None).expect("setup h=4");
    let backend = cpu_backend();

    let msg_a = *blake3::hash(b"block-A").as_bytes();
    let msg_b = *blake3::hash(b"block-B").as_bytes();

    let batch_a: Vec<XmssSignedMessage> = validators
        .iter()
        .enumerate()
        .map(|(i, kp)| kp.sign::<Blake3Hash>(0, seed16(0x30, i as u32), msg_a))
        .collect();
    let batch_b: Vec<XmssSignedMessage> = validators
        .iter()
        .enumerate()
        .map(|(i, kp)| kp.sign::<Blake3Hash>(1, seed16(0x31, i as u32), msg_b))
        .collect();

    let seal_a = engine
        .prove_xmss_auto(&batch_a, BatchMode::CommonMessage(msg_a), &backend)
        .expect("prove block A");
    let seal_b = engine
        .prove_xmss_auto(&batch_b, BatchMode::CommonMessage(msg_b), &backend)
        .expect("prove block B");

    let (mode_a, stmt_a) =
        verify_pq_seal(engine.catalog(), &engine.seal_key(), &seal_a.bytes).expect("verify A");
    let (mode_b, stmt_b) =
        verify_pq_seal(engine.catalog(), &engine.seal_key(), &seal_b.bytes).expect("verify B");

    assert_eq!(mode_a, PqSealMode::Direct);
    assert_eq!(mode_b, PqSealMode::Direct);
    assert_eq!(stmt_a.batch_commitment, expected_validator_root);
    assert_eq!(stmt_b.batch_commitment, expected_validator_root);
    assert_eq!(stmt_a.common_msg_digest, msg_a);
    assert_eq!(stmt_b.common_msg_digest, msg_b);
    assert_ne!(stmt_a.common_msg_digest, stmt_b.common_msg_digest);

    // Regression: adding KoalaBear::ORDER to the wire sig_count must be rejected rather than
    // silently reducing modulo p.
    let mut mod_p_sig_count = seal_a.bytes.clone();
    let sc_off = locate_sig_count_offset(&mod_p_sig_count);
    let orig = u32::from_le_bytes(mod_p_sig_count[sc_off..sc_off + 4].try_into().unwrap());
    assert_eq!(orig, 2);
    mod_p_sig_count[sc_off..sc_off + 4].copy_from_slice(&(orig + KOALABEAR_ORDER).to_le_bytes());
    assert!(verify_pq_seal(engine.catalog(), &engine.seal_key(), &mod_p_sig_count).is_err());

    // Tampered magic header must fail verification.
    let mut bad_magic = seal_a.bytes.clone();
    bad_magic[0] ^= 0xff;
    assert!(verify_pq_seal(engine.catalog(), &engine.seal_key(), &bad_magic).is_err());

    // Flipped bit inside proof payload must fail verification.
    let mut bad_body = seal_a.bytes.clone();
    let mid = bad_body.len() / 2;
    bad_body[mid] ^= 0x01;
    assert!(verify_pq_seal(engine.catalog(), &engine.seal_key(), &bad_body).is_err());

    // Truncated proof must fail verification.
    let truncated = &seal_a.bytes[..seal_a.bytes.len() - 16];
    assert!(verify_pq_seal(engine.catalog(), &engine.seal_key(), truncated).is_err());

    // Verification under a wrong PqSealKey must fail.
    let mut wrong_key_bytes = *engine.seal_key().as_bytes();
    wrong_key_bytes[0] ^= 0x01;
    let wrong_key = PqSealKey::from_bytes(wrong_key_bytes);
    assert!(verify_pq_seal(engine.catalog(), &wrong_key, &seal_a.bytes).is_err());
}

#[test]
fn api_rejects_invalid_inputs() {
    // Out-of-range XMSS heights rejected at engine setup.
    assert!(PqEngine::setup(Scheme::Xmss128 { height: 0 }, None).is_err());
    assert!(PqEngine::setup(Scheme::Xmss128 { height: MAX_XMSS_HEIGHT + 1 }, None).is_err());

    let height = DEFAULT_XMSS_HEIGHT;
    let engine = PqEngine::setup(Scheme::Xmss128 { height }, None).expect("setup xmss");
    let backend = cpu_backend();

    // Empty batch rejected.
    assert!(engine.prove_xmss_direct(&[], BatchMode::MultiMessage, &backend).is_err());
    assert!(engine.prove_xmss_recursive(&[], BatchMode::MultiMessage, 1, &backend).is_err());

    let sample = fast_sign_synthetic::<Blake3Hash>(
        height,
        7,
        seed16(0x70, 0),
        seed16(0x71, 0),
        seed16(0x72, 0),
        [0x11; 32],
        [0x5a; 16],
    );

    // Non-power-of-two leaf_cap rejected.
    assert!(engine
        .prove_xmss_recursive(std::slice::from_ref(&sample), BatchMode::MultiMessage, 3, &backend)
        .is_err());

    // Oversized leaf_cap rejected immediately before spawning prefetch threads.
    assert!(engine
        .prove_xmss_recursive(
            std::slice::from_ref(&sample),
            BatchMode::MultiMessage,
            16_384,
            &backend,
        )
        .is_err());

    // Scheme mismatch (SLH-DSA call on an XMSS engine) rejected.
    let slh_sample = fast_sign_synthetic_slh::<Blake3Hash>(
        seed16(0x80, 0),
        seed16(0x81, 0),
        seed16(0x82, 0),
        [0x22; 32],
        [0x3c; 16],
    );
    assert!(engine
        .prove_slh_dsa_direct(std::slice::from_ref(&slh_sample), BatchMode::MultiMessage, &backend)
        .is_err());
}
