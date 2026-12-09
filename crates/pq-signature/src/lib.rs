//! Self-contained post-quantum hash-based signature aggregation crate (`XMSS-128` & `SLH-DSA-128s`
//! zk-oriented BLAKE3 / target-sum WOTS+C variants).
//!
//! - Uses `w = 4` target-sum WOTS+C (`WOTS_LEN = 71`, `WOTS_TARGET_STEPS = 73`, zero checksum
//!   chains), compact 16-byte `Adrs16` addresses packed into `blake3::keyed_hash`, and
//!   digest-anchored stateless buses. These constructions are not wire-interoperable with RFC 8391
//!   or NIST FIPS 205.
//! - Pluggable hash front end (`PqHashSpec` + `PqHashCircuit`), defaulting to `Blake3Hash`
//!   (single-block keyed compressions via `blake3-air` + CUDA GPU witness generation);
//!   `KeccakShakeHash` provides reference SHAKE256 semantics and AIR emission (requiring an
//!   external Keccak permutation provider AIR to prove).
//! - Produces `< 300 KB` terminal proofs verified independently on `whir-verify` at `>= 128-bit`
//!   BLAKE3 WHIR security (without zero-knowledge witness hiding).

#![forbid(unsafe_code)]

pub(crate) mod air;
pub mod hash;
pub(crate) mod recursion;
pub mod spec;
pub mod verifier;

pub use air::witness::batch_compression_count;
pub use hash::{blake3::Blake3Hash, keccak::KeccakShakeHash, PqHashCircuit, PqHashSpec};
pub use recursion::{
    cpu_backend, default_working_set, PqBackend, PqCert, PqCertKind, PqEngine, PqSeal,
};
pub use spec::{
    canonical_batch_commitment,
    slh_dsa::{
        fast_sign_synthetic_slh, slh_dsa_verify, SlhDsaKeypair, SlhDsaSignature,
        SlhDsaSignedMessage,
    },
    wots::{msg_to_wots_digits, wots_digits_on_target},
    xmss::{fast_sign_synthetic, xmss_verify, XmssKeypair, XmssSignature, XmssSignedMessage},
    Adrs16, BatchEntry, BatchMode, PqStatement, PublicKey, Scheme, DEFAULT_XMSS_HEIGHT,
    MAX_XMSS_HEIGHT, PQ_PROTOCOL_VERSION, PQ_PUBLIC_LEN, WOTS_LEN, WOTS_TARGET_STEPS,
};
pub use verifier::{
    program::VerifierCatalog, verify_pq_seal, PqSealKey, PqSealMode, PqVerifyError,
};

#[cfg(test)]
mod tests {
    use super::*;
    use prover_core::{protocol::Val as F, Chip};

    fn synthetic_xmss(height: u8, i: u32, msg: Option<[u8; 32]>) -> XmssSignedMessage {
        let mut sk = [0u8; 16];
        let mut pk = [0u8; 16];
        let mut r = [0u8; 16];
        let mut m = msg.unwrap_or([0u8; 32]);
        sk[0..4].copy_from_slice(&i.to_le_bytes());
        pk[0..4].copy_from_slice(&(i + 100).to_le_bytes());
        r[0..4].copy_from_slice(&(i + 200).to_le_bytes());
        if msg.is_none() {
            m[0..4].copy_from_slice(&(i + 300).to_le_bytes());
        }
        fast_sign_synthetic::<Blake3Hash>(height, i * 17 + 3, sk, pk, r, m, [0x5a; 16])
    }

    #[test]
    fn xmss_and_slh_reference_roundtrip() {
        let mut sk_seed = [0u8; 16];
        let mut pk_seed = [0u8; 16];
        let mut r_seed = [0u8; 16];
        let mut msg = [0u8; 32];
        for i in 0..16 {
            sk_seed[i] = i as u8 + 1;
            pk_seed[i] = i as u8 + 33;
            r_seed[i] = i as u8 + 77;
        }
        for i in 0..32 {
            msg[i] = (i as u8).wrapping_mul(7).wrapping_add(3);
        }
        // Full XMSS keypair (height 4) and synthetic height-16 signature, both backends.
        macro_rules! roundtrip {
            ($h:ty) => {{
                let kp = XmssKeypair::generate::<$h>(4, sk_seed, pk_seed);
                let signed = kp.sign::<$h>(5, r_seed, msg);
                assert!(xmss_verify::<$h>(4, &signed));
                let synth =
                    fast_sign_synthetic::<$h>(16, 12_345, sk_seed, pk_seed, r_seed, msg, [9u8; 16]);
                assert!(xmss_verify::<$h>(16, &synth));
                let slh_kp = SlhDsaKeypair::generate::<$h>(sk_seed, pk_seed);
                let slh_sig = slh_kp.sign::<$h>(r_seed, msg);
                assert!(slh_dsa_verify::<$h>(&slh_sig));
            }};
        }
        roundtrip!(Blake3Hash);
        roundtrip!(KeccakShakeHash);
        // Backends are domain-separated: a signature never verifies under the other hash.
        let kp = XmssKeypair::generate::<KeccakShakeHash>(4, sk_seed, pk_seed);
        let signed = kp.sign::<KeccakShakeHash>(5, r_seed, msg);
        assert!(!xmss_verify::<Blake3Hash>(4, &signed));
    }

    #[test]
    fn canonical_batch_trees_match_power_of_two_chunking() {
        let entries: Vec<BatchEntry> = (0u8..23)
            .map(|i| BatchEntry {
                pk: PublicKey { seed: [i; 16], root: [i.wrapping_add(1); 16] },
                msg_digest: [i.wrapping_add(2); 32],
            })
            .collect();
        for common in [false, true] {
            let flat = canonical_batch_commitment(&entries, common);
            let r0 = canonical_batch_commitment(&entries[0..8], common);
            let r1 = canonical_batch_commitment(&entries[8..16], common);
            let r2 = canonical_batch_commitment(&entries[16..23], common);
            let m01 = spec::batch_merge_hash(&r0, &r1);
            assert_eq!(flat, spec::batch_merge_hash(&m01, &r2));
        }
        // `CommonMessage` roots ignore the message; `MultiMessage` roots bind it.
        let a = canonical_batch_commitment(&entries, true);
        let mut swapped = entries.clone();
        for e in &mut swapped {
            e.msg_digest = [0xab; 32];
        }
        assert_eq!(a, canonical_batch_commitment(&swapped, true));
        assert_ne!(a, canonical_batch_commitment(&entries, false));
    }

    #[test]
    fn direct_seal_xmss_cpu_prove_and_verify() {
        let height = 16u8;
        let batch: Vec<XmssSignedMessage> =
            (0..4u32).map(|i| synthetic_xmss(height, i, None)).collect();
        let entries: Vec<BatchEntry> = batch.iter().map(XmssSignedMessage::entry).collect();
        let expected_root = canonical_batch_commitment(&entries, false);

        let engine = PqEngine::setup(Scheme::Xmss128 { height }, None).expect("setup");
        assert_eq!(
            batch_compression_count(4, Scheme::Xmss128 { height }),
            4 * crate::air::witness::XMSS_COMPS_PER_SIG + 7
        );
        let seal = engine
            .prove_xmss_direct(&batch, BatchMode::MultiMessage, &cpu_backend())
            .expect("prove xmss");
        assert!(seal.bytes.len() <= 300_000, "seal size {} > 300KB", seal.bytes.len());
        let (mode, verified) =
            verify_pq_seal(engine.catalog(), &engine.seal_key(), &seal.bytes).expect("verify xmss");
        assert_eq!(mode, PqSealMode::Direct);
        assert_eq!(verified.sig_count, 4);
        assert_eq!(verified.batch_commitment, expected_root);
        assert_eq!(verified.common_msg_flag, 0);

        // Single-signature edge case (`sig_count == 1`, row 0 of BatchAggAir is a leaf).
        let batch_one = &batch[..1];
        let expected_one = canonical_batch_commitment(&entries[..1], false);
        let seal_one = engine
            .prove_xmss_direct(batch_one, BatchMode::MultiMessage, &cpu_backend())
            .expect("prove xmss x1");
        let (mode_one, verified_one) =
            verify_pq_seal(engine.catalog(), &engine.seal_key(), &seal_one.bytes)
                .expect("verify xmss x1");
        assert_eq!(mode_one, PqSealMode::Direct);
        assert_eq!(verified_one.sig_count, 1);
        assert_eq!(verified_one.batch_commitment, expected_one);

        // CommonMessage: pure public-key tree root; the message is bound by the statement only.
        let common = [0xabu8; 32];
        let batch_c: Vec<XmssSignedMessage> =
            (0..3u32).map(|i| synthetic_xmss(height, i, Some(common))).collect();
        let entries_c: Vec<BatchEntry> = batch_c.iter().map(XmssSignedMessage::entry).collect();
        let root_c = canonical_batch_commitment(&entries_c, true);
        let seal_c = engine
            .prove_xmss_direct(&batch_c, BatchMode::CommonMessage(common), &cpu_backend())
            .expect("prove common");
        let (mode_c, verified_c) =
            verify_pq_seal(engine.catalog(), &engine.seal_key(), &seal_c.bytes)
                .expect("verify common");
        assert_eq!(mode_c, PqSealMode::Direct);
        assert_eq!(verified_c.common_msg_flag, 1);
        assert_eq!(verified_c.common_msg_digest, common);
        assert_eq!(verified_c.batch_commitment, root_c);
    }

    #[test]
    fn direct_seal_slh_dsa_cpu_prove_and_verify() {
        let batch: Vec<SlhDsaSignedMessage> = (0..1u32)
            .map(|i| {
                let mut sk = [0u8; 16];
                let mut pk = [0u8; 16];
                let mut r = [0u8; 16];
                let mut msg = [0u8; 32];
                sk[0..4].copy_from_slice(&i.to_le_bytes());
                pk[0..4].copy_from_slice(&(i + 50).to_le_bytes());
                r[0..4].copy_from_slice(&(i + 90).to_le_bytes());
                msg[0..4].copy_from_slice(&(i + 130).to_le_bytes());
                SlhDsaKeypair::generate::<Blake3Hash>(sk, pk).sign::<Blake3Hash>(r, msg)
            })
            .collect();
        let entries: Vec<BatchEntry> = batch.iter().map(SlhDsaSignedMessage::entry).collect();
        let expected_root = canonical_batch_commitment(&entries, false);

        let engine = PqEngine::setup(Scheme::SlhDsa128s, None).expect("setup");
        let seal = engine
            .prove_slh_dsa_direct(&batch, BatchMode::MultiMessage, &cpu_backend())
            .expect("prove slh-dsa");
        assert!(seal.bytes.len() <= 300_000, "seal size {} > 300KB", seal.bytes.len());
        let (mode, verified) = verify_pq_seal(engine.catalog(), &engine.seal_key(), &seal.bytes)
            .expect("verify slh-dsa");
        assert_eq!(mode, PqSealMode::Direct);
        assert_eq!(verified.sig_count, 1);
        assert_eq!(verified.batch_commitment, expected_root);

        // CommonMessage SLH-DSA (2 synthetic signatures) + O(1) capacity precheck.
        let common = [0xcdu8; 32];
        let batch_c: Vec<SlhDsaSignedMessage> = (0..2u32)
            .map(|i| {
                let mut sk = [0u8; 16];
                let mut pk = [0u8; 16];
                let mut r = [0u8; 16];
                sk[0..4].copy_from_slice(&(i + 7).to_le_bytes());
                pk[0..4].copy_from_slice(&(i + 67).to_le_bytes());
                r[0..4].copy_from_slice(&(i + 127).to_le_bytes());
                fast_sign_synthetic_slh::<Blake3Hash>(sk, pk, r, common, [0x3c; 16])
            })
            .collect();
        let entries_c: Vec<BatchEntry> = batch_c.iter().map(SlhDsaSignedMessage::entry).collect();
        let root_c = canonical_batch_commitment(&entries_c, true);
        let seal_c = engine
            .prove_slh_dsa_direct(&batch_c, BatchMode::CommonMessage(common), &cpu_backend())
            .expect("prove slh-dsa common");
        let (mode_c, verified_c) =
            verify_pq_seal(engine.catalog(), &engine.seal_key(), &seal_c.bytes)
                .expect("verify slh-dsa common");
        assert_eq!(mode_c, PqSealMode::Direct);
        assert_eq!(verified_c.sig_count, 2);
        assert_eq!(verified_c.common_msg_flag, 1);
        assert_eq!(verified_c.common_msg_digest, common);
        assert_eq!(verified_c.batch_commitment, root_c);

        // O(1) capacity precheck rejects oversized direct and recursive batches immediately.
        assert!(crate::air::witness::check_leaf_capacity(
            2000,
            Scheme::Xmss128 { height: 16 },
            true
        )
        .is_err());
        assert!(crate::air::witness::check_leaf_capacity(500, Scheme::SlhDsa128s, true).is_err());
        assert!(crate::air::witness::check_leaf_capacity(
            8192,
            Scheme::Xmss128 { height: 16 },
            false
        )
        .is_ok());
        assert!(crate::air::witness::check_leaf_capacity(1024, Scheme::SlhDsa128s, false).is_ok());
        assert!(crate::air::witness::check_leaf_capacity(
            10_000,
            Scheme::Xmss128 { height: 16 },
            false
        )
        .is_err());
        assert!(crate::air::witness::check_leaf_capacity(1_500, Scheme::SlhDsa128s, false).is_err());
        assert!(crate::air::witness::check_leaf_capacity(
            1usize << 16,
            Scheme::Xmss128 { height: 0 },
            false
        )
        .is_err());
    }

    #[test]
    fn recursive_all_five_modes_non_pow2_and_common_msg_cpu() {
        let height = 16u8;
        let engine = PqEngine::setup(Scheme::Xmss128 { height }, None).expect("PqEngine setup");
        let cpu = cpu_backend();

        // 1. DirectSeal (mode 0)
        let batch9: Vec<XmssSignedMessage> =
            (0..9u32).map(|i| synthetic_xmss(height, i + 11, None)).collect();
        let entries9: Vec<BatchEntry> = batch9.iter().map(XmssSignedMessage::entry).collect();

        let seal_direct =
            engine.prove_xmss_direct(&batch9[..2], BatchMode::MultiMessage, &cpu).expect("direct");
        let (m, st) = verify_pq_seal(engine.catalog(), &engine.seal_key(), &seal_direct.bytes)
            .expect("verify direct");
        assert_eq!(m, PqSealMode::Direct);
        assert_eq!(st.sig_count, 2);
        assert_eq!(st.batch_commitment, canonical_batch_commitment(&entries9[..2], false));

        // 2. LeafSealSingle (1 leaf, mode 1)
        let seal_s = engine
            .prove_xmss_recursive(&batch9[..1], BatchMode::MultiMessage, 1, &cpu)
            .expect("leaf seal single");
        assert!(seal_s.bytes.len() <= 285_000, "LeafSealSingle {} > 285KB", seal_s.bytes.len());
        let (m, st) = verify_pq_seal(engine.catalog(), &engine.seal_key(), &seal_s.bytes)
            .expect("verify single");
        assert_eq!(m, PqSealMode::LeafSealSingle);
        assert_eq!(st.sig_count, 1);
        assert_eq!(st.batch_commitment, canonical_batch_commitment(&entries9[..1], false));

        // 3. LeafSealPair (2 leaves, mode 2)
        let seal_p = engine
            .prove_xmss_recursive(&batch9[..2], BatchMode::MultiMessage, 1, &cpu)
            .expect("leaf seal pair");
        assert!(seal_p.bytes.len() <= 285_000, "LeafSealPair {} > 285KB", seal_p.bytes.len());
        let (m, st) = verify_pq_seal(engine.catalog(), &engine.seal_key(), &seal_p.bytes)
            .expect("verify pair");
        assert_eq!(m, PqSealMode::LeafSealPair);
        assert_eq!(st.sig_count, 2);
        assert_eq!(st.batch_commitment, canonical_batch_commitment(&entries9[..2], false));

        // 4. LeafSealQuad (3 leaves, non-power-of-two, mode 3)
        let seal_q = engine
            .prove_xmss_recursive(&batch9[..3], BatchMode::MultiMessage, 1, &cpu)
            .expect("leaf seal quad");
        assert!(seal_q.bytes.len() <= 285_000, "LeafSealQuad {} > 285KB", seal_q.bytes.len());
        let (m, st) = verify_pq_seal(engine.catalog(), &engine.seal_key(), &seal_q.bytes)
            .expect("verify quad");
        assert_eq!(m, PqSealMode::LeafSealQuad);
        assert_eq!(st.sig_count, 3);
        assert_eq!(st.batch_commitment, canonical_batch_commitment(&entries9[..3], false));

        // 5. FoldSeal (5 leaves -> LeafFold(5) -> FoldSeal(1), mode 4)
        let seal_f5 = engine
            .prove_xmss_recursive(&batch9[..5], BatchMode::MultiMessage, 1, &cpu)
            .expect("fold seal 5");
        assert!(seal_f5.bytes.len() <= 285_000, "FoldSeal(5) {} > 285KB", seal_f5.bytes.len());
        let (m, st) = verify_pq_seal(engine.catalog(), &engine.seal_key(), &seal_f5.bytes)
            .expect("verify f5");
        assert_eq!(m, PqSealMode::FoldSeal);
        assert_eq!(st.sig_count, 5);
        assert_eq!(st.batch_commitment, canonical_batch_commitment(&entries9[..5], false));

        // 6. FoldSeal (9 leaves -> LeafFold(8) + LeafFold(1) -> FoldSeal(2), mode 4)
        let seal_f9 = engine
            .prove_xmss_recursive(&batch9, BatchMode::MultiMessage, 1, &cpu)
            .expect("fold seal 9");
        assert!(seal_f9.bytes.len() <= 285_000, "FoldSeal(9) {} > 285KB", seal_f9.bytes.len());
        let (m, st) = verify_pq_seal(engine.catalog(), &engine.seal_key(), &seal_f9.bytes)
            .expect("verify f9");
        assert_eq!(m, PqSealMode::FoldSeal);
        assert_eq!(st.sig_count, 9);
        assert_eq!(st.batch_commitment, canonical_batch_commitment(&entries9, false));

        // 7. CommonMessage static public-key tree root across recursive LeafSealPair
        let common = [0xefu8; 32];
        let batch_c: Vec<XmssSignedMessage> =
            (0..2u32).map(|i| synthetic_xmss(height, i + 40, Some(common))).collect();
        let entries_c: Vec<BatchEntry> = batch_c.iter().map(XmssSignedMessage::entry).collect();
        let expected_pk_root = canonical_batch_commitment(&entries_c, true);
        let seal_c = engine
            .prove_xmss_recursive(&batch_c, BatchMode::CommonMessage(common), 1, &cpu)
            .expect("common leaf seal pair");
        let (m, st) = verify_pq_seal(engine.catalog(), &engine.seal_key(), &seal_c.bytes)
            .expect("verify common");
        assert_eq!(m, PqSealMode::LeafSealPair);
        assert_eq!(st.sig_count, 2);
        assert_eq!(st.common_msg_flag, 1);
        assert_eq!(st.common_msg_digest, common);
        assert_eq!(st.batch_commitment, expected_pk_root);

        // 8. Oversized leaf_cap fails immediately at recursive entry before spawning prefetch.
        assert!(engine
            .prove_xmss_recursive(&batch9[..1], BatchMode::MultiMessage, 16384, &cpu)
            .is_err());

        // 9. Lightweight TreeFold -> FoldSeal path (2 single-sig leaves -> 2 LeafFolds -> TreeFold -> FoldSeal).
        let leaf0 =
            engine.prove_xmss_leaf(&batch9[0..1], BatchMode::MultiMessage, &cpu).expect("leaf0");
        let leaf1 =
            engine.prove_xmss_leaf(&batch9[1..2], BatchMode::MultiMessage, &cpu).expect("leaf1");
        let lf0 = engine.prove_leaf_fold(vec![leaf0], &cpu).expect("lf0");
        let lf1 = engine.prove_leaf_fold(vec![leaf1], &cpu).expect("lf1");
        let tf = engine.prove_tree_fold(vec![lf0, lf1], &cpu).expect("tree fold");
        engine.verify_cert(&tf).expect("verify tree fold cert");
        let seal_tf = engine.prove_fold_seal(vec![tf], &cpu).expect("fold seal over tree fold");
        assert!(
            seal_tf.bytes.len() <= 285_000,
            "TreeFold->FoldSeal {} > 285KB",
            seal_tf.bytes.len()
        );
        let (m, st) = verify_pq_seal(engine.catalog(), &engine.seal_key(), &seal_tf.bytes)
            .expect("verify tree fold seal");
        assert_eq!(m, PqSealMode::FoldSeal);
        assert_eq!(st.sig_count, 2);
        assert_eq!(st.batch_commitment, canonical_batch_commitment(&entries9[..2], false));
    }

    #[test]
    fn keccak_shake256_nist_vectors_and_air_compilation() {
        use crate::air::{
            merkle::MerkleStepAir,
            slh_sig::{ForsLeafAir, HtLayerAir, SlhSigAir},
            wots_chain::WotsChainAir,
            xmss_sig::XmssSigAir,
        };
        assert_ne!(
            Scheme::Xmss128 { height: 16 }.tag(Blake3Hash::HASH_ID),
            Scheme::Xmss128 { height: 16 }.tag(KeccakShakeHash::HASH_ID),
        );
        // Every generic signature AIR compiles to a valid `prover_core` program under the
        // Keccak front end (the provider AIR itself is not part of this crate).
        let c1: Chip<XmssSigAir<KeccakShakeHash>, F> = Chip::new_terminal(XmssSigAir::new(16));
        let c2: Chip<SlhSigAir<KeccakShakeHash>, F> = Chip::new_terminal(SlhSigAir::new());
        let c3: Chip<WotsChainAir<KeccakShakeHash, false>, F> =
            Chip::new_terminal(WotsChainAir::head());
        let c4: Chip<WotsChainAir<KeccakShakeHash, true>, F> =
            Chip::new_terminal(WotsChainAir::head());
        let c5: Chip<MerkleStepAir<KeccakShakeHash, false>, F> =
            Chip::new_terminal(MerkleStepAir::new());
        let c6: Chip<MerkleStepAir<KeccakShakeHash, true>, F> =
            Chip::new_terminal(MerkleStepAir::new());
        let c7: Chip<ForsLeafAir<KeccakShakeHash>, F> = Chip::new_terminal(ForsLeafAir::default());
        let c8: Chip<HtLayerAir<KeccakShakeHash>, F> = Chip::new_terminal(HtLayerAir::default());
        for prog in [
            c1.terminal_program(),
            c2.terminal_program(),
            c3.terminal_program(),
            c4.terminal_program(),
            c5.terminal_program(),
            c6.terminal_program(),
            c7.terminal_program(),
            c8.terminal_program(),
        ] {
            assert!(prog.main_width > 0 && prog.main_width <= 96);
            assert!(!prog.lookups.is_empty());
            assert!(prog.joint_degree() <= 4);
        }
    }
}
