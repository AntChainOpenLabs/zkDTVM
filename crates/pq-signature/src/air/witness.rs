//! Fast, preallocated, sort-free parallel witness generation for XMSS-128 and SLH-DSA-128s.
//!
//! Because `w = 4` target-sum WOTS+C executes a compile-time constant number of hashes and trace
//! rows per signature, every chip trace buffer is allocated once at exact size and written
//! directly in parallel chunks across `rayon::current_num_threads()` workers with zero sorting
//! and zero double `T_len` hashing.

use blake3_air::{blake3::CompressionInput, byte::XorByteCounts};
use core::borrow::BorrowMut;
use p3_field::AbstractField;
use p3_matrix::{
    compressed::{CompressedMatrix, PaddingRow},
    dense::RowMajorMatrix,
};
use prover_core::protocol::{hash::BlakePurpose, Val as F};
use rayon::prelude::*;

use crate::{
    air::{
        batch_agg::{BatchAggCols, BatchPublicLayout, BATCH_AGG_WIDTH},
        merkle::{
            MerkleStepSlhCols, MerkleStepXmssCols, MERKLE_STEP_SLH_WIDTH, MERKLE_STEP_XMSS_WIDTH,
        },
        multi_leaf::{write_multi_leaf_row, MULTI_LEAF_WIDTH},
        node_range::{NodeRangeCols, NODE_RANGE_WIDTH},
        pq_chip_identity,
        slh_sig::{
            ForsLeafCols, HtLayerCols, SlhForsDigestCols, SlhSigCols, SlhTreeDigestCols,
            FORS_LEAF_WIDTH, HT_LAYER_WIDTH, SLH_FORS_DIGEST_WIDTH, SLH_SIG_WIDTH,
            SLH_TREE_DIGEST_WIDTH,
        },
        wots_chain::{
            WotsChainSlhCols, WotsChainXmssCols, WOTS_CHAIN_SLH_WIDTH, WOTS_CHAIN_XMSS_WIDTH,
        },
        wots_digest::{WotsThirdCols, WOTS_THIRD_WIDTH},
        xmss_sig::{XmssSigCols, XMSS_SIG_WIDTH},
        PQ_CHIP_BATCH_AGG, PQ_CHIP_BATCH_AGG_REC, PQ_CHIP_FORS_LEAF, PQ_CHIP_HT_LAYER,
        PQ_CHIP_MERKLE_STEP, PQ_CHIP_MERKLE_STEP_XMSS, PQ_CHIP_MULTI_LEAF, PQ_CHIP_NODE_RANGE,
        PQ_CHIP_SLH_FORS_DIGEST, PQ_CHIP_SLH_SIG, PQ_CHIP_SLH_TREE_DIGEST, PQ_CHIP_SLH_WOTS_CHAIN,
        PQ_CHIP_SLH_WOTS_CHAIN_TAIL, PQ_CHIP_WOTS_CHAIN, PQ_CHIP_WOTS_CHAIN_TAIL,
        PQ_CHIP_WOTS_THIRD, PQ_CHIP_XMSS_SIG,
    },
    hash::{
        blake3::{
            compression_input_h_msg, compression_input_ht_msg, record_t_71, record_t_single,
            Blake3Hash, FLAGS_DERIVE_SINGLE, FLAGS_KEYED_SINGLE,
        },
        PqHashSpec,
    },
    spec::{
        bytes16_to_limbs, bytes32_to_limbs, bytes32_to_u32s, bytes64_to_u32s, keyed_cv,
        largest_power_of_two_less_than,
        slh_dsa::{ht_layer_addr, unpack_slh_digest, SlhDsaSignedMessage},
        wots::{msg_to_wots_digits, wots_digits_on_target},
        xmss::XmssSignedMessage,
        Adrs16, BatchEntry, BatchMode, PqStatement, Scheme, ADRS_FORS_TREE, ADRS_TREE, N,
        PQ_PROTOCOL_VERSION, SLH_A, SLH_D, SLH_HP, SLH_K, SLH_M, WOTS_LEN, WOTS_MSG_BYTES,
        WOTS_TARGET_STEPS,
    },
};

/// Materialized non-compression traces + BLAKE3 compression inputs + range XOR counts.
pub struct LeafWitness {
    pub statement: PqStatement,
    pub chip_traces: Vec<(String, CompressedMatrix<F>)>,
    pub compressions: Vec<(CompressionInput, u32)>,
    pub aux_xor: XorByteCounts,
}

/// Exact BLAKE3 compressions per default-height (`h = 16`) XMSS-128 signature (constant under WOTS+C).
#[cfg(test)]
pub const XMSS_COMPS_PER_SIG: usize =
    1 + WOTS_TARGET_STEPS + 19 + crate::spec::DEFAULT_XMSS_HEIGHT as usize;
/// Exact BLAKE3 compressions per SLH-DSA-128s signature (constant under WOTS+C).
pub const SLH_COMPS_PER_SIG: usize =
    1 + SLH_K * (1 + SLH_A) + 4 + SLH_D * (1 + WOTS_TARGET_STEPS + 19 + SLH_HP);

/// Exact BLAKE3 compression count of a batch (`n >= 1` signatures + `2n - 1` BatchAgg hashes).
pub fn batch_compression_count(sig_count: usize, scheme: Scheme) -> usize {
    if sig_count == 0 {
        return 0;
    }
    let per = match scheme {
        Scheme::Xmss128 { height } => 1 + WOTS_TARGET_STEPS + 19 + height as usize,
        Scheme::SlhDsa128s => SLH_COMPS_PER_SIG,
    };
    per * sig_count + 2 * sig_count - 1
}

/// Maximum number of `CompressionAir` rows permitted inside one proof unit, matching
/// `Blake3CompressHead`'s `MAX_LOG_HEIGHT = 20` (`1 << 20 = 1_048_576`).
pub const MAX_LEAF_COMPRESSIONS: usize = 1usize << prover_core::schema::compression::MAX_LOG_HEIGHT;

/// `O(1)` deterministic capacity precheck for a single proof unit (before allocating any witness).
pub fn check_leaf_capacity(
    sig_count: usize,
    scheme: Scheme,
    is_direct: bool,
) -> Result<(), String> {
    if sig_count == 0 {
        return Err("batch must contain at least one signature".into());
    }
    if sig_count >= (1usize << 16) {
        return Err(format!("sig_count {sig_count} exceeds u16 single-leaf limit (< 65536)"));
    }
    let comps = batch_compression_count(sig_count, scheme);
    if is_direct {
        // DirectSeal runs TerminalSuite directly on PqLeafAir; keep compression count inside 2^17
        // (~131K compressions -> XMSS <= ~1,180 / SLH <= ~160) so TerminalSuite stays < 300 KB.
        let direct_cap = 1usize << 17;
        if comps > direct_cap {
            return Err(format!(
                "DirectSeal batch of {sig_count} {} signatures requires {comps} BLAKE3 compressions > {direct_cap}; use recursive mode",
                scheme.name()
            ));
        }
    } else if comps > MAX_LEAF_COMPRESSIONS {
        return Err(format!(
            "PqLeaf batch of {sig_count} {} signatures requires {comps} BLAKE3 compressions > {MAX_LEAF_COMPRESSIONS}; split into smaller leaves",
            scheme.name()
        ));
    }
    Ok(())
}

// ================================================================================================
// Shared trace & hash helpers
// ================================================================================================

#[inline]
fn set_limbs(dst: &mut [F; 8], limbs: &[u16; 8]) {
    *dst = limbs.map(F::from_canonical_u16);
}

#[inline]
fn set_limbs16(dst: &mut [F; 16], limbs: &[u16; 16]) {
    *dst = limbs.map(F::from_canonical_u16);
}

#[inline]
fn record_u8_pair(xor: &mut XorByteCounts, a: u8, b: u8) -> u8 {
    let x = a ^ b;
    xor.record(a, b, 0);
    x
}

#[inline]
fn record_u4(xor: &mut XorByteCounts, v: u8) {
    debug_assert!(v < 16);
    xor.record(v, 0, 1);
}

#[inline]
fn record_u7(xor: &mut XorByteCounts, x: u8) -> u8 {
    xor.record(x, 0, 2);
    x & 0x7f
}

#[inline]
fn chip_name(id: u32) -> String {
    pq_chip_identity(id).name().into_owned()
}

#[inline]
fn write_node_range_row(row: &mut [F], bytes: &[u8; 16], xor: &mut XorByteCounts) {
    let cols: &mut NodeRangeCols<F> = row.borrow_mut();
    cols.active = F::one();
    for k in 0..16 {
        cols.bytes[k] = F::from_canonical_u8(bytes[k]);
    }
    for k in 0..8 {
        let x = record_u8_pair(xor, bytes[2 * k], bytes[2 * k + 1]);
        cols.xors[k] = F::from_canonical_u8(x);
    }
}

#[inline]
fn keyed_call(key: &[u8; 32], msg: &[u8], comps: &mut Vec<(CompressionInput, u32)>) -> [u8; 32] {
    let mut block = [0u8; 64];
    block[..msg.len()].copy_from_slice(msg);
    comps.push((
        CompressionInput {
            cv: bytes32_to_u32s(key),
            block: bytes64_to_u32s(&block),
            counter: 0,
            block_len: msg.len() as u8,
            flags: FLAGS_KEYED_SINGLE,
        },
        1,
    ));
    *blake3::keyed_hash(key, msg).as_bytes()
}

#[inline]
fn f_step(
    pk_seed: &[u8; N],
    adrs: &Adrs16,
    x: &[u8; N],
    comps: &mut Vec<(CompressionInput, u32)>,
) -> ([u8; N], [u8; N]) {
    let out = keyed_call(&keyed_cv(adrs, pk_seed), x, comps);
    let (mut lo, mut hi) = ([0u8; N], [0u8; N]);
    lo.copy_from_slice(&out[..N]);
    hi.copy_from_slice(&out[N..]);
    (lo, hi)
}

#[inline]
fn h_step(
    pk_seed: &[u8; N],
    adrs: &Adrs16,
    l: &[u8; N],
    r: &[u8; N],
    comps: &mut Vec<(CompressionInput, u32)>,
) -> ([u8; N], [u8; N]) {
    let mut msg = [0u8; 2 * N];
    msg[..N].copy_from_slice(l);
    msg[N..].copy_from_slice(r);
    let out = keyed_call(&keyed_cv(adrs, pk_seed), &msg, comps);
    let (mut lo, mut hi) = ([0u8; N], [0u8; N]);
    lo.copy_from_slice(&out[..N]);
    hi.copy_from_slice(&out[N..]);
    (lo, hi)
}

fn to_compressed_matrix(values: Vec<F>, width: usize, active_rows: usize) -> CompressedMatrix<F> {
    let height = active_rows.max(1).next_power_of_two();
    CompressedMatrix::new(RowMajorMatrix::new(values, width), PaddingRow::Zero { width }, height)
}

/// Split `total` rows into `(head_rows, tail_rows)` so `head` is the largest power-of-two <= total
/// (matching `WotsChain` Head + Tail split to avoid ~2x padding blowup on `71 * 2^k`).
fn split_head_tail(
    mut values: Vec<F>,
    width: usize,
) -> (CompressedMatrix<F>, Option<CompressedMatrix<F>>) {
    let total = values.len() / width;
    if total <= 1 || total.is_power_of_two() {
        return (to_compressed_matrix(values, width, total), None);
    }
    let head_rows = 1usize << (total.ilog2() as usize);
    let tail_rows = total - head_rows;
    let tail_vals = values.split_off(head_rows * width);
    (
        to_compressed_matrix(values, width, head_rows),
        Some(to_compressed_matrix(tail_vals, width, tail_rows)),
    )
}

/// Write the 3 `WotsThirdCols` rows for one WOTS+C instance; returns `(sum0, sum1)`.
fn write_wots_thirds(
    dst: &mut [F],
    pk_seed: &[u16; 8],
    ctx: &[u16; 6],
    out_pk: &[u16; 8],
    h_limbs: &[u16; 9],
) -> (u32, u32) {
    let mut sums = [0u32; 3];
    for third in 0..3 {
        let cols: &mut WotsThirdCols<F> =
            dst[third * WOTS_THIRD_WIDTH..(third + 1) * WOTS_THIRD_WIDTH].borrow_mut();
        cols.t0 = F::from_bool(third == 0);
        cols.t1 = F::from_bool(third == 1);
        cols.t2 = F::from_bool(third == 2);
        set_limbs(&mut cols.pk_seed, pk_seed);
        for k in 0..6 {
            cols.ctx[k] = F::from_canonical_u16(ctx[k]);
        }
        set_limbs(&mut cols.out_pk, out_pk);
        let mut part_sum = 0u32;
        for j in 0..3 {
            let limb = h_limbs[3 * third + j];
            cols.limbs[j] = F::from_canonical_u16(limb);
            for m in 0..8 {
                let d = ((limb >> (2 * m)) & 3) as u32;
                let idx = 8 * j + m;
                cols.digits[idx] = F::from_canonical_u32(d);
                if third < 2 || idx < 23 {
                    part_sum += 3 - d;
                }
            }
        }
        let d23 = ((h_limbs[3 * third + 2] >> 14) & 3) as u32;
        cols.d23_b0 = F::from_canonical_u32(d23 & 1);
        cols.d23_b1 = F::from_canonical_u32((d23 >> 1) & 1);
        cols.part_sum = F::from_canonical_u32(part_sum);
        sums[third] = part_sum;
    }
    debug_assert_eq!(sums[0] + sums[1] + sums[2], WOTS_TARGET_STEPS as u32);
    (sums[0], sums[1])
}

/// Build the canonical `BatchAggAir` trace (row 0 = root) and record its BLAKE3 compressions.
fn build_batch_agg_trace(
    entries: &[BatchEntry],
    common_msg: bool,
    comps: &mut Vec<(CompressionInput, u32)>,
    xor: &mut XorByteCounts,
) -> ([u8; 32], CompressedMatrix<F>) {
    let n = entries.len();
    assert!((1..=(1usize << 16)).contains(&n));
    let total_rows = 2 * n - 1;
    let mut values = vec![F::zero(); total_rows * BATCH_AGG_WIDTH];
    let leaf_key = bytes32_to_u32s(BlakePurpose::ManifestLeaf.key());
    let node_key = bytes32_to_u32s(BlakePurpose::ManifestNode.key());

    fn build_rec(
        entries: &[BatchEntry],
        common_msg: bool,
        row_idx: usize,
        next_free: &mut usize,
        values: &mut [F],
        leaf_key: &[u32; 8],
        node_key: &[u32; 8],
        comps: &mut Vec<(CompressionInput, u32)>,
        xor: &mut XorByteCounts,
    ) -> [u8; 32] {
        let n = entries.len();
        if n == 1 {
            let e = &entries[0];
            let mut block_bytes = [0u8; 64];
            block_bytes[0..16].copy_from_slice(&e.pk.seed);
            block_bytes[16..32].copy_from_slice(&e.pk.root);
            let block_len = if common_msg {
                32u8
            } else {
                block_bytes[32..64].copy_from_slice(&e.msg_digest);
                64u8
            };
            let digest = if common_msg {
                BlakePurpose::ManifestLeaf.hash(&block_bytes[..32])
            } else {
                BlakePurpose::ManifestLeaf.hash(&block_bytes)
            };
            comps.push((
                CompressionInput {
                    cv: *leaf_key,
                    block: bytes64_to_u32s(&block_bytes),
                    counter: 0,
                    block_len,
                    flags: FLAGS_DERIVE_SINGLE,
                },
                1,
            ));
            let cols: &mut BatchAggCols<F> =
                values[row_idx * BATCH_AGG_WIDTH..(row_idx + 1) * BATCH_AGG_WIDTH].borrow_mut();
            cols.active = F::one();
            cols.is_leaf = F::one();
            cols.common_leaf = F::from_bool(common_msg);
            cols.left_count = F::one();
            cols.right_count = F::zero();
            for i in 0..32 {
                let limb = u16::from_le_bytes([block_bytes[2 * i], block_bytes[2 * i + 1]]);
                cols.block[i] = F::from_canonical_u16(limb);
            }
            set_limbs16(&mut cols.digest, &bytes32_to_limbs(&digest));
            return digest;
        }

        let split = largest_power_of_two_less_than(n);
        let right_count = n - split;
        let left_row = *next_free;
        *next_free += 1;
        let right_row = *next_free;
        *next_free += 1;

        let left_digest = build_rec(
            &entries[..split],
            common_msg,
            left_row,
            next_free,
            values,
            leaf_key,
            node_key,
            comps,
            xor,
        );
        let right_digest = build_rec(
            &entries[split..],
            common_msg,
            right_row,
            next_free,
            values,
            leaf_key,
            node_key,
            comps,
            xor,
        );

        let mut block_bytes = [0u8; 64];
        block_bytes[0..32].copy_from_slice(&left_digest);
        block_bytes[32..64].copy_from_slice(&right_digest);
        let digest = BlakePurpose::ManifestNode.hash(&block_bytes);
        comps.push((
            CompressionInput {
                cv: *node_key,
                block: bytes64_to_u32s(&block_bytes),
                counter: 0,
                block_len: 64,
                flags: FLAGS_DERIVE_SINGLE,
            },
            1,
        ));

        let cols: &mut BatchAggCols<F> =
            values[row_idx * BATCH_AGG_WIDTH..(row_idx + 1) * BATCH_AGG_WIDTH].borrow_mut();
        cols.active = F::one();
        cols.is_leaf = F::zero();
        cols.common_leaf = F::zero();
        cols.left_count = F::from_canonical_usize(split);
        cols.right_count = F::from_canonical_usize(right_count);
        cols.pow2_bits[split.trailing_zeros() as usize] = F::one();

        let rc_minus_1 = (right_count - 1) as u16;
        let [rc_lo, rc_hi] = rc_minus_1.to_le_bytes();
        cols.rc_lo = F::from_canonical_u8(rc_lo);
        cols.rc_hi = F::from_canonical_u8(rc_hi);
        cols.rc_xor = F::from_canonical_u8(record_u8_pair(xor, rc_lo, rc_hi));

        let diff = (split - right_count) as u16;
        let [diff_lo, diff_hi] = diff.to_le_bytes();
        cols.diff_lo = F::from_canonical_u8(diff_lo);
        cols.diff_hi = F::from_canonical_u8(diff_hi);
        cols.diff_xor = F::from_canonical_u8(record_u8_pair(xor, diff_lo, diff_hi));

        for i in 0..32 {
            let limb = u16::from_le_bytes([block_bytes[2 * i], block_bytes[2 * i + 1]]);
            cols.block[i] = F::from_canonical_u16(limb);
        }
        set_limbs16(&mut cols.digest, &bytes32_to_limbs(&digest));
        digest
    }

    let mut next_free = 1usize;
    let root = build_rec(
        entries,
        common_msg,
        0,
        &mut next_free,
        &mut values,
        &leaf_key,
        &node_key,
        comps,
        xor,
    );
    debug_assert_eq!(next_free, total_rows);
    (root, to_compressed_matrix(values, BATCH_AGG_WIDTH, total_rows))
}

// ================================================================================================
// XMSS-128 parallel direct-write witness builder
// ================================================================================================

pub fn build_xmss_witness(
    height: u8,
    batch: &[XmssSignedMessage],
    mode: BatchMode,
    layout: BatchPublicLayout,
) -> Result<LeafWitness, String> {
    let scheme = Scheme::Xmss128 { height };
    scheme.validate().map_err(str::to_owned)?;
    check_leaf_capacity(batch.len(), scheme, layout == BatchPublicLayout::Direct)?;
    let n = batch.len();
    let h_usize = height as usize;
    let max_leaf_idx = 1u32 << height;

    // Validate common message, auth_path length, and leaf_idx range upfront.
    if let BatchMode::CommonMessage(common) = mode {
        for (i, s) in batch.iter().enumerate() {
            if s.msg_digest != common {
                return Err(format!("XMSS signature {i} msg_digest does not match CommonMessage"));
            }
        }
    }
    for (i, s) in batch.iter().enumerate() {
        if s.sig.auth_path.len() != h_usize {
            return Err(format!(
                "XMSS signature {i} auth_path len {} != height {height}",
                s.sig.auth_path.len()
            ));
        }
        if s.sig.leaf_idx >= max_leaf_idx {
            return Err(format!("XMSS signature {i} leaf_idx {} >= 2^{height}", s.sig.leaf_idx));
        }
    }

    // Exact per-signature row counts (compile-time constant!).
    let nr_per = 5 + WOTS_LEN + h_usize;
    let third_per = 3usize;
    let chain_per = WOTS_LEN;
    let merkle_per = h_usize;
    let ml_per = 19usize;
    let comp_per = 1 + WOTS_TARGET_STEPS + 19 + h_usize;

    // Preallocate flat trace buffers once.
    let mut nr_buf = vec![F::zero(); n * nr_per * NODE_RANGE_WIDTH];
    let mut sig_buf = vec![F::zero(); n * XMSS_SIG_WIDTH];
    let mut third_buf = vec![F::zero(); n * third_per * WOTS_THIRD_WIDTH];
    let mut chain_buf = vec![F::zero(); n * chain_per * WOTS_CHAIN_XMSS_WIDTH];
    let mut merkle_buf = vec![F::zero(); n * merkle_per * MERKLE_STEP_XMSS_WIDTH];
    let mut ml_buf = vec![F::zero(); n * ml_per * MULTI_LEAF_WIDTH];

    let workers = rayon::current_num_threads().max(1);
    let chunk_sigs = n.div_ceil(workers).max(1);

    // Parallel direct-write across disjoint signature chunks.
    let chunk_results: Result<Vec<(Vec<(CompressionInput, u32)>, XorByteCounts)>, String> = (
        nr_buf.par_chunks_mut(chunk_sigs * nr_per * NODE_RANGE_WIDTH),
        sig_buf.par_chunks_mut(chunk_sigs * XMSS_SIG_WIDTH),
        third_buf.par_chunks_mut(chunk_sigs * third_per * WOTS_THIRD_WIDTH),
        chain_buf.par_chunks_mut(chunk_sigs * chain_per * WOTS_CHAIN_XMSS_WIDTH),
        merkle_buf.par_chunks_mut(chunk_sigs * merkle_per * MERKLE_STEP_XMSS_WIDTH),
        ml_buf.par_chunks_mut(chunk_sigs * ml_per * MULTI_LEAF_WIDTH),
        batch.par_chunks(chunk_sigs),
    )
        .into_par_iter()
        .map(|(nr_c, sig_c, third_c, chain_c, merkle_c, ml_c, sigs)| {
            let mut comps = Vec::with_capacity(sigs.len() * comp_per);
            let mut xor = XorByteCounts::default();
            let mut ml_events = Vec::with_capacity(ml_per);

            for (local_i, signed) in sigs.iter().enumerate() {
                let mut nr_cursor = local_i * nr_per;
                let pk_seed = &signed.pk.seed;
                let pk_root = &signed.pk.root;
                let r_rand = &signed.sig.r_rand;
                let msg_digest = &signed.msg_digest;
                let leaf_idx = signed.sig.leaf_idx;
                let kp_bytes = leaf_idx.to_le_bytes();
                if kp_bytes[3] != 0 {
                    return Err(format!("XMSS leaf_idx {leaf_idx} exceeds 24-bit Adrs16 width"));
                }

                // 5 NodeRange rows for (r_rand, pk_seed, pk_root, msg_lo, msg_hi).
                let msg_lo: [u8; 16] = msg_digest[..16].try_into().unwrap();
                let msg_hi: [u8; 16] = msg_digest[16..].try_into().unwrap();
                for node in [r_rand, pk_seed, pk_root, &msg_lo, &msg_hi] {
                    write_node_range_row(
                        &mut nr_c[nr_cursor * NODE_RANGE_WIDTH..(nr_cursor + 1) * NODE_RANGE_WIDTH],
                        node,
                        &mut xor,
                    );
                    nr_cursor += 1;
                }

                // 1. H_msg.
                let h_msg_in = compression_input_h_msg(r_rand, pk_seed, pk_root, msg_digest);
                comps.push((h_msg_in, 1));
                let h_msg = Blake3Hash::eval_h_msg_full(r_rand, pk_seed, pk_root, msg_digest);
                let mut msg18 = [0u8; WOTS_MSG_BYTES];
                msg18.copy_from_slice(&h_msg[..WOTS_MSG_BYTES]);
                let digits = msg_to_wots_digits(&msg18);
                if !wots_digits_on_target(&digits) {
                    return Err(
                        "XMSS signature H_msg digits do not satisfy WOTS+C target sum".into()
                    );
                }

                let pk_seed_l = bytes16_to_limbs(pk_seed);
                let pk_root_l = bytes16_to_limbs(pk_root);
                let r_rand_l = bytes16_to_limbs(r_rand);
                let msg_l = bytes32_to_limbs(msg_digest);
                let h_msg_l = bytes32_to_limbs(&h_msg);
                let l4 = (kp_bytes[0] as u16) << 8;
                let l5 = u16::from_le_bytes([kp_bytes[1], kp_bytes[2]]);
                let ctx = [0u16, 0, 0, 0, l4, l5];

                // 2. WOTS+C chains (71 rows) -> collect tips for T_71.
                let mut tips = [[0u8; N]; WOTS_LEN];
                let mut chain_x_all = [[[0u16; 8]; 4]; WOTS_LEN];
                let mut chain_hi_all = [[[0u16; 8]; 3]; WOTS_LEN];
                for i in 0..WOTS_LEN {
                    let d = digits[i] as usize;
                    let sig_node = &signed.sig.wots_sig[i];
                    write_node_range_row(
                        &mut nr_c[nr_cursor * NODE_RANGE_WIDTH..(nr_cursor + 1) * NODE_RANGE_WIDTH],
                        sig_node,
                        &mut xor,
                    );
                    nr_cursor += 1;

                    let mut cur = *sig_node;
                    chain_x_all[i][d] = bytes16_to_limbs(&cur);
                    for step in d..3 {
                        let adrs = Adrs16::wots_hash(0, 0, leaf_idx, i as u8, step as u8);
                        let (next, hi) = f_step(pk_seed, &adrs, &cur, &mut comps);
                        chain_hi_all[i][step] = bytes16_to_limbs(&hi);
                        cur = next;
                        chain_x_all[i][step + 1] = bytes16_to_limbs(&cur);
                    }
                    tips[i] = cur;
                }

                // 3. T_71 stream (19 rows) -> out_pk (single pass, no double hashing).
                ml_events.clear();
                let out_pk_bytes = record_t_71(
                    pk_seed,
                    &Adrs16::wots_pk(0, 0, leaf_idx),
                    &tips,
                    &mut ml_events,
                    |ci| comps.push((ci, 1)),
                );
                let out_pk_l = bytes16_to_limbs(&out_pk_bytes);
                let ml_base = local_i * ml_per;
                for (r_idx, ev) in ml_events.iter().enumerate() {
                    write_multi_leaf_row(
                        &mut ml_c[(ml_base + r_idx) * MULTI_LEAF_WIDTH
                            ..(ml_base + r_idx + 1) * MULTI_LEAF_WIDTH],
                        ev,
                    );
                }

                // Write WOTS chain rows now that out_pk_l is known.
                let chain_base = local_i * chain_per;
                for i in 0..WOTS_LEN {
                    let d = digits[i] as usize;
                    let cols: &mut WotsChainXmssCols<F> = chain_c[(chain_base + i)
                        * WOTS_CHAIN_XMSS_WIDTH
                        ..(chain_base + i + 1) * WOTS_CHAIN_XMSS_WIDTH]
                        .borrow_mut();
                    cols.active = F::one();
                    cols.s0 = F::from_bool(d == 0);
                    cols.s1 = F::from_bool(d <= 1);
                    cols.s2 = F::from_bool(d <= 2);
                    set_limbs(&mut cols.pk_seed, &pk_seed_l);
                    cols.kp_ctx[0] = F::from_canonical_u16(l4);
                    cols.kp_ctx[1] = F::from_canonical_u16(l5);
                    set_limbs(&mut cols.out_pk, &out_pk_l);
                    cols.chain_idx = F::from_canonical_usize(i);
                    for slot in 0..4 {
                        set_limbs(&mut cols.x[slot], &chain_x_all[i][slot]);
                    }
                    for step in 0..3 {
                        set_limbs(&mut cols.hi[step], &chain_hi_all[i][step]);
                    }
                }

                // 4. WotsThird rows (3 rows).
                let h9: [u16; 9] = h_msg_l[..9].try_into().unwrap();
                let (sum0, sum1) = write_wots_thirds(
                    &mut third_c[local_i * third_per * WOTS_THIRD_WIDTH
                        ..(local_i + 1) * third_per * WOTS_THIRD_WIDTH],
                    &pk_seed_l,
                    &ctx,
                    &out_pk_l,
                    &h9,
                );

                // 5. XmssSig row (1 row).
                {
                    let cols: &mut XmssSigCols<F> = sig_c
                        [local_i * XMSS_SIG_WIDTH..(local_i + 1) * XMSS_SIG_WIDTH]
                        .borrow_mut();
                    cols.active = F::one();
                    set_limbs(&mut cols.r_rand, &r_rand_l);
                    set_limbs(&mut cols.pk_seed, &pk_seed_l);
                    set_limbs(&mut cols.pk_root, &pk_root_l);
                    set_limbs16(&mut cols.msg_digest, &msg_l);
                    set_limbs16(&mut cols.h_msg, &h_msg_l);
                    for k in 0..3 {
                        cols.kp[k] = F::from_canonical_u8(kp_bytes[k]);
                    }
                    cols.kp_xors[0] =
                        F::from_canonical_u8(record_u8_pair(&mut xor, kp_bytes[0], kp_bytes[1]));
                    cols.kp_xors[1] =
                        F::from_canonical_u8(record_u8_pair(&mut xor, kp_bytes[2], 0));
                    set_limbs(&mut cols.out_pk, &out_pk_l);
                    cols.sum0 = F::from_canonical_u32(sum0);
                    cols.sum1 = F::from_canonical_u32(sum1);
                }

                // 6. MerkleStep rows (`height` rows).
                let mut cur_node = out_pk_bytes;
                let mut cur_idx = leaf_idx;
                let merkle_base = local_i * merkle_per;
                for h in 0..h_usize {
                    let sibling = &signed.sig.auth_path[h];
                    write_node_range_row(
                        &mut nr_c[nr_cursor * NODE_RANGE_WIDTH..(nr_cursor + 1) * NODE_RANGE_WIDTH],
                        sibling,
                        &mut xor,
                    );
                    nr_cursor += 1;

                    let d0 = cur_idx & 1;
                    let parent_idx = cur_idx >> 1;
                    let (left_b, right_b) =
                        if d0 == 0 { (&cur_node, sibling) } else { (sibling, &cur_node) };
                    let adrs = Adrs16::tree_addr(0, 0, (h + 1) as u8, parent_idx);
                    let (next_b, hi_b) = h_step(pk_seed, &adrs, left_b, right_b, &mut comps);

                    let ib = cur_idx.to_le_bytes();
                    let pb = parent_idx.to_le_bytes();
                    let cols: &mut MerkleStepXmssCols<F> = merkle_c[(merkle_base + h)
                        * MERKLE_STEP_XMSS_WIDTH
                        ..(merkle_base + h + 1) * MERKLE_STEP_XMSS_WIDTH]
                        .borrow_mut();
                    cols.active = F::one();
                    cols.is_start = F::from_bool(h == 0);
                    cols.is_end = F::from_bool(h + 1 == h_usize);
                    set_limbs(&mut cols.pk_seed, &pk_seed_l);
                    cols.height = F::from_canonical_usize(h);
                    for k in 0..3 {
                        cols.idx_b[k] = F::from_canonical_u8(ib[k]);
                        cols.p_b[k] = F::from_canonical_u8(pb[k]);
                        cols.byte_xors[k] =
                            F::from_canonical_u8(record_u8_pair(&mut xor, ib[k], pb[k]));
                    }
                    cols.d0 = F::from_canonical_u32(d0);
                    cols.end_h = F::from_canonical_u8(height);
                    // end_idx = [0, 0, 0]
                    set_limbs(&mut cols.node, &bytes16_to_limbs(&cur_node));
                    set_limbs(&mut cols.left, &bytes16_to_limbs(left_b));
                    set_limbs(&mut cols.right, &bytes16_to_limbs(right_b));
                    set_limbs(&mut cols.next_node, &bytes16_to_limbs(&next_b));
                    set_limbs(&mut cols.out_hi, &bytes16_to_limbs(&hi_b));
                    set_limbs(&mut cols.target_root, &pk_root_l);

                    cur_node = next_b;
                    cur_idx = parent_idx;
                }
                if cur_node != *pk_root || cur_idx != 0 {
                    return Err("XMSS signature failed Merkle root verification".into());
                }
                debug_assert_eq!(nr_cursor, (local_i + 1) * nr_per);
            }
            Ok((comps, xor))
        })
        .collect();

    let chunk_results = chunk_results?;
    let total_comps = batch_compression_count(n, scheme);
    let mut compressions = Vec::with_capacity(total_comps);
    let mut aux_xor = XorByteCounts::default();
    for (c, x) in chunk_results {
        compressions.extend(c);
        aux_xor.merge(x);
    }

    // BatchAgg trace.
    let entries: Vec<BatchEntry> = batch.iter().map(XmssSignedMessage::entry).collect();
    let common_msg = matches!(mode, BatchMode::CommonMessage(_));
    let (root, batch_trace) =
        build_batch_agg_trace(&entries, common_msg, &mut compressions, &mut aux_xor);
    debug_assert_eq!(compressions.len(), total_comps);

    let (chain_head, chain_tail) = split_head_tail(chain_buf, WOTS_CHAIN_XMSS_WIDTH);
    let batch_chip_id = match layout {
        BatchPublicLayout::Direct => PQ_CHIP_BATCH_AGG,
        BatchPublicLayout::Recursive => PQ_CHIP_BATCH_AGG_REC,
    };

    let mut chip_traces = vec![
        (chip_name(PQ_CHIP_NODE_RANGE), to_compressed_matrix(nr_buf, NODE_RANGE_WIDTH, n * nr_per)),
        (chip_name(PQ_CHIP_XMSS_SIG), to_compressed_matrix(sig_buf, XMSS_SIG_WIDTH, n)),
        (
            chip_name(PQ_CHIP_WOTS_THIRD),
            to_compressed_matrix(third_buf, WOTS_THIRD_WIDTH, n * third_per),
        ),
        (chip_name(PQ_CHIP_WOTS_CHAIN), chain_head),
        (
            chip_name(PQ_CHIP_MERKLE_STEP_XMSS),
            to_compressed_matrix(merkle_buf, MERKLE_STEP_XMSS_WIDTH, n * merkle_per),
        ),
        (chip_name(PQ_CHIP_MULTI_LEAF), to_compressed_matrix(ml_buf, MULTI_LEAF_WIDTH, n * ml_per)),
        (chip_name(batch_chip_id), batch_trace),
    ];
    if let Some(tail) = chain_tail {
        chip_traces.push((chip_name(PQ_CHIP_WOTS_CHAIN_TAIL), tail));
    }

    let statement = PqStatement {
        version: PQ_PROTOCOL_VERSION,
        scheme_tag: scheme.tag(Blake3Hash::HASH_ID),
        sig_count: n as u32,
        batch_commitment: root,
        common_msg_flag: mode.flag(),
        common_msg_digest: mode.digest(),
    };

    Ok(LeafWitness { statement, chip_traces, compressions, aux_xor })
}

// ================================================================================================
// SLH-DSA-128s parallel direct-write witness builder
// ================================================================================================

pub fn build_slh_dsa_witness(
    batch: &[SlhDsaSignedMessage],
    mode: BatchMode,
    layout: BatchPublicLayout,
) -> Result<LeafWitness, String> {
    let scheme = Scheme::SlhDsa128s;
    check_leaf_capacity(batch.len(), scheme, layout == BatchPublicLayout::Direct)?;
    let n = batch.len();

    if let BatchMode::CommonMessage(common) = mode {
        for (i, s) in batch.iter().enumerate() {
            if s.msg_digest != common {
                return Err(format!(
                    "SLH-DSA signature {i} msg_digest does not match CommonMessage"
                ));
            }
        }
    }

    // Exact per-signature row counts (compile-time constant!).
    let nr_per = 5 + SLH_K + SLH_K * SLH_A + SLH_D * (WOTS_LEN + SLH_HP); // 679
    let third_per = SLH_D * 3; // 18
    let chain_per = SLH_D * WOTS_LEN; // 426
    let merkle_per = SLH_K * SLH_A + SLH_D * SLH_HP; // 234
    let ml_per = 4 + SLH_D * 19; // 118
    let fors_per = SLH_K; // 14
    let ht_per = SLH_D; // 6

    let mut nr_buf = vec![F::zero(); n * nr_per * NODE_RANGE_WIDTH];
    let mut sig_buf = vec![F::zero(); n * SLH_SIG_WIDTH];
    let mut tree_dig_buf = vec![F::zero(); n * SLH_TREE_DIGEST_WIDTH];
    let mut fors_dig_buf = vec![F::zero(); n * SLH_FORS_DIGEST_WIDTH];
    let mut fors_leaf_buf = vec![F::zero(); n * fors_per * FORS_LEAF_WIDTH];
    let mut ht_buf = vec![F::zero(); n * ht_per * HT_LAYER_WIDTH];
    let mut third_buf = vec![F::zero(); n * third_per * WOTS_THIRD_WIDTH];
    let mut chain_buf = vec![F::zero(); n * chain_per * WOTS_CHAIN_SLH_WIDTH];
    let mut merkle_buf = vec![F::zero(); n * merkle_per * MERKLE_STEP_SLH_WIDTH];
    let mut ml_buf = vec![F::zero(); n * ml_per * MULTI_LEAF_WIDTH];

    let workers = rayon::current_num_threads().max(1);
    let chunk_sigs = n.div_ceil(workers).max(1);

    let chunk_results: Result<Vec<(Vec<(CompressionInput, u32)>, XorByteCounts)>, String> = (
        nr_buf.par_chunks_mut(chunk_sigs * nr_per * NODE_RANGE_WIDTH),
        sig_buf.par_chunks_mut(chunk_sigs * SLH_SIG_WIDTH),
        tree_dig_buf.par_chunks_mut(chunk_sigs * SLH_TREE_DIGEST_WIDTH),
        fors_dig_buf.par_chunks_mut(chunk_sigs * SLH_FORS_DIGEST_WIDTH),
        fors_leaf_buf.par_chunks_mut(chunk_sigs * fors_per * FORS_LEAF_WIDTH),
        ht_buf.par_chunks_mut(chunk_sigs * ht_per * HT_LAYER_WIDTH),
        third_buf.par_chunks_mut(chunk_sigs * third_per * WOTS_THIRD_WIDTH),
        chain_buf.par_chunks_mut(chunk_sigs * chain_per * WOTS_CHAIN_SLH_WIDTH),
        merkle_buf.par_chunks_mut(chunk_sigs * merkle_per * MERKLE_STEP_SLH_WIDTH),
        ml_buf.par_chunks_mut(chunk_sigs * ml_per * MULTI_LEAF_WIDTH),
        batch.par_chunks(chunk_sigs),
    )
        .into_par_iter()
        .map(
            |(
                nr_c,
                sig_c,
                tree_dig_c,
                fors_dig_c,
                fors_leaf_c,
                ht_c,
                third_c,
                chain_c,
                merkle_c,
                ml_c,
                sigs,
            )| {
                let mut comps = Vec::with_capacity(sigs.len() * SLH_COMPS_PER_SIG);
                let mut xor = XorByteCounts::default();
                let mut ml_events = Vec::with_capacity(19);

                for (local_i, signed) in sigs.iter().enumerate() {
                    let mut nr_cursor = local_i * nr_per;
                    let mut merkle_cursor = local_i * merkle_per;
                    let mut ml_cursor = local_i * ml_per;

                    let pk_seed = &signed.pk.seed;
                    let pk_root = &signed.pk.root;
                    let r_rand = &signed.sig.r_rand;
                    let msg_digest = &signed.msg_digest;

                    let pk_seed_l = bytes16_to_limbs(pk_seed);
                    let pk_root_l = bytes16_to_limbs(pk_root);
                    let r_rand_l = bytes16_to_limbs(r_rand);
                    let msg_l = bytes32_to_limbs(msg_digest);

                    // 5 NodeRange rows for (r_rand, pk_seed, pk_root, msg_lo, msg_hi).
                    let msg_lo: [u8; 16] = msg_digest[..16].try_into().unwrap();
                    let msg_hi: [u8; 16] = msg_digest[16..].try_into().unwrap();
                    for node in [r_rand, pk_seed, pk_root, &msg_lo, &msg_hi] {
                        write_node_range_row(
                            &mut nr_c
                                [nr_cursor * NODE_RANGE_WIDTH..(nr_cursor + 1) * NODE_RANGE_WIDTH],
                            node,
                            &mut xor,
                        );
                        nr_cursor += 1;
                    }

                    // 1. H_msg.
                    comps.push((compression_input_h_msg(r_rand, pk_seed, pk_root, msg_digest), 1));
                    let h_msg = Blake3Hash::eval_h_msg_full(r_rand, pk_seed, pk_root, msg_digest);
                    let h_msg_l = bytes32_to_limbs(&h_msg);
                    let h30: [u8; SLH_M] = h_msg[..SLH_M].try_into().unwrap();
                    let parts = unpack_slh_digest(&h30);

                    let fors_adrs_base = Adrs16::fors_roots(parts.tree_idx, parts.leaf_idx as u32);
                    let fors_adrs_l = fors_adrs_base.to_limbs();
                    let fors_ctx: [u16; 5] = [
                        fors_adrs_l[1],
                        fors_adrs_l[2],
                        fors_adrs_l[3],
                        fors_adrs_l[4],
                        fors_adrs_l[5],
                    ];

                    // 2. FORS trees (14 trees x 12 Merkle levels) -> fors_roots -> T_14 -> fors_pk.
                    let mut fors_roots = [[0u8; N]; SLH_K];
                    let mut fors_leaf_nodes = [[0u8; N]; SLH_K];
                    let mut fors_out_his = [[0u8; N]; SLH_K];
                    for j in 0..SLH_K {
                        let fsig = &signed.sig.fors_sigs[j];
                        write_node_range_row(
                            &mut nr_c
                                [nr_cursor * NODE_RANGE_WIDTH..(nr_cursor + 1) * NODE_RANGE_WIDTH],
                            &fsig.sk,
                            &mut xor,
                        );
                        nr_cursor += 1;

                        let gidx0 = ((j << SLH_A) as u32) + (parts.fors_indices[j] as u32);
                        let (leaf_node, out_hi) = f_step(
                            pk_seed,
                            &Adrs16::fors_tree(parts.tree_idx, parts.leaf_idx as u32, 0, gidx0),
                            &fsig.sk,
                            &mut comps,
                        );
                        fors_leaf_nodes[j] = leaf_node;
                        fors_out_his[j] = out_hi;

                        // Climb 12 FORS Merkle levels.
                        let mut cur_node = leaf_node;
                        let mut cur_idx = gidx0;
                        let merkle_start = merkle_cursor;
                        for h in 0..SLH_A {
                            let sibling = &fsig.auth_path[h];
                            write_node_range_row(
                                &mut nr_c[nr_cursor * NODE_RANGE_WIDTH
                                    ..(nr_cursor + 1) * NODE_RANGE_WIDTH],
                                sibling,
                                &mut xor,
                            );
                            nr_cursor += 1;

                            let d0 = cur_idx & 1;
                            let parent_idx = cur_idx >> 1;
                            let (left_b, right_b) =
                                if d0 == 0 { (&cur_node, sibling) } else { (sibling, &cur_node) };
                            let adrs = Adrs16::fors_tree(
                                parts.tree_idx,
                                parts.leaf_idx as u32,
                                (h + 1) as u8,
                                parent_idx,
                            );
                            let (next_b, hi_b) =
                                h_step(pk_seed, &adrs, left_b, right_b, &mut comps);

                            let ib = cur_idx.to_le_bytes();
                            let pb = parent_idx.to_le_bytes();
                            let cols: &mut MerkleStepSlhCols<F> = merkle_c[merkle_cursor
                                * MERKLE_STEP_SLH_WIDTH
                                ..(merkle_cursor + 1) * MERKLE_STEP_SLH_WIDTH]
                                .borrow_mut();
                            cols.active = F::one();
                            cols.is_start = F::from_bool(h == 0);
                            cols.is_end = F::from_bool(h + 1 == SLH_A);
                            set_limbs(&mut cols.pk_seed, &pk_seed_l);
                            cols.ctx[0] = F::zero();
                            for c_idx in 0..5 {
                                cols.ctx[1 + c_idx] = F::from_canonical_u16(fors_ctx[c_idx]);
                            }
                            cols.adrs_type = F::from_canonical_u8(ADRS_FORS_TREE);
                            cols.height = F::from_canonical_usize(h);
                            for k in 0..3 {
                                cols.idx_b[k] = F::from_canonical_u8(ib[k]);
                                cols.p_b[k] = F::from_canonical_u8(pb[k]);
                                cols.byte_xors[k] =
                                    F::from_canonical_u8(record_u8_pair(&mut xor, ib[k], pb[k]));
                            }
                            cols.d0 = F::from_canonical_u32(d0);
                            cols.end_h = F::from_canonical_usize(SLH_A);
                            cols.end_idx[0] = F::from_canonical_usize(j);
                            set_limbs(&mut cols.node, &bytes16_to_limbs(&cur_node));
                            set_limbs(&mut cols.left, &bytes16_to_limbs(left_b));
                            set_limbs(&mut cols.right, &bytes16_to_limbs(right_b));
                            set_limbs(&mut cols.next_node, &bytes16_to_limbs(&next_b));
                            set_limbs(&mut cols.out_hi, &bytes16_to_limbs(&hi_b));

                            cur_node = next_b;
                            cur_idx = parent_idx;
                            merkle_cursor += 1;
                        }
                        fors_roots[j] = cur_node;
                        let tree_root_l = bytes16_to_limbs(&cur_node);
                        for m_row in merkle_start..merkle_cursor {
                            let cols: &mut MerkleStepSlhCols<F> = merkle_c[m_row
                                * MERKLE_STEP_SLH_WIDTH
                                ..(m_row + 1) * MERKLE_STEP_SLH_WIDTH]
                                .borrow_mut();
                            set_limbs(&mut cols.target_root, &tree_root_l);
                        }
                    }

                    // T_14 -> fors_pk (4 MultiLeaf rows).
                    ml_events.clear();
                    let fors_pk_bytes = record_t_single(
                        pk_seed,
                        &fors_adrs_base,
                        &fors_roots,
                        &mut ml_events,
                        |ci| comps.push((ci, 1)),
                    );
                    let fors_pk_l = bytes16_to_limbs(&fors_pk_bytes);
                    for ev in &ml_events {
                        write_multi_leaf_row(
                            &mut ml_c
                                [ml_cursor * MULTI_LEAF_WIDTH..(ml_cursor + 1) * MULTI_LEAF_WIDTH],
                            ev,
                        );
                        ml_cursor += 1;
                    }

                    // Write 14 ForsLeaf rows now that fors_pk_l is known.
                    let fors_base = local_i * fors_per;
                    for j in 0..SLH_K {
                        let cols: &mut ForsLeafCols<F> = fors_leaf_c[(fors_base + j)
                            * FORS_LEAF_WIDTH
                            ..(fors_base + j + 1) * FORS_LEAF_WIDTH]
                            .borrow_mut();
                        cols.active = F::one();
                        set_limbs(&mut cols.pk_seed, &pk_seed_l);
                        for k in 0..5 {
                            cols.fors_ctx[k] = F::from_canonical_u16(fors_ctx[k]);
                        }
                        set_limbs(&mut cols.fors_pk, &fors_pk_l);
                        cols.tree_num = F::from_canonical_usize(j);
                        let fi_lo = (parts.fors_indices[j] & 0xff) as u8;
                        let fi_hi = (parts.fors_indices[j] >> 8) as u8;
                        cols.fors_idx_lo = F::from_canonical_u8(fi_lo);
                        cols.fors_idx_hi = F::from_canonical_u8(fi_hi);
                        cols.idx_xor = F::from_canonical_u8(record_u8_pair(&mut xor, fi_lo, fi_hi));
                        record_u4(&mut xor, fi_hi);
                        set_limbs(&mut cols.sk_val, &bytes16_to_limbs(&signed.sig.fors_sigs[j].sk));
                        set_limbs(&mut cols.leaf_node, &bytes16_to_limbs(&fors_leaf_nodes[j]));
                        set_limbs(&mut cols.out_hi, &bytes16_to_limbs(&fors_out_his[j]));
                        set_limbs(&mut cols.tree_root, &bytes16_to_limbs(&fors_roots[j]));
                    }

                    // Write SlhSig row (1 row).
                    {
                        let cols: &mut SlhSigCols<F> = sig_c
                            [local_i * SLH_SIG_WIDTH..(local_i + 1) * SLH_SIG_WIDTH]
                            .borrow_mut();
                        cols.active = F::one();
                        set_limbs(&mut cols.r_rand, &r_rand_l);
                        set_limbs(&mut cols.pk_seed, &pk_seed_l);
                        set_limbs(&mut cols.pk_root, &pk_root_l);
                        set_limbs16(&mut cols.msg_digest, &msg_l);
                        set_limbs16(&mut cols.h_msg, &h_msg_l);
                        set_limbs(&mut cols.fors_pk, &fors_pk_l);
                    }

                    // Write SlhTreeDigest row (1 row).
                    {
                        let cols: &mut SlhTreeDigestCols<F> = tree_dig_c[local_i
                            * SLH_TREE_DIGEST_WIDTH
                            ..(local_i + 1) * SLH_TREE_DIGEST_WIDTH]
                            .borrow_mut();
                        cols.active = F::one();
                        set_limbs(&mut cols.pk_seed, &pk_seed_l);
                        set_limbs(&mut cols.pk_root, &pk_root_l);
                        set_limbs(&mut cols.fors_pk, &fors_pk_l);
                        let (b20, b21, b22, b23, b24, b25, b26, b27, b28, b29) = (
                            h30[20], h30[21], h30[22], h30[23], h30[24], h30[25], h30[26], h30[27],
                            h30[28], h30[29],
                        );
                        cols.b20 = F::from_canonical_u8(b20);
                        cols.b21 = F::from_canonical_u8(b21);
                        cols.b24 = F::from_canonical_u8(b24);
                        cols.b28 = F::from_canonical_u8(b28);
                        cols.pair_xors[0] =
                            F::from_canonical_u8(record_u8_pair(&mut xor, b20, b21));
                        cols.pair_xors[1] =
                            F::from_canonical_u8(record_u8_pair(&mut xor, b24, b28));

                        let b22_lo3 = b22 & 7;
                        let b22_hi5 = b22 >> 3;
                        for bit in 0..3 {
                            cols.b22_bits[bit] = F::from_canonical_u8((b22_lo3 >> bit) & 1);
                        }
                        let b22_hi_lo4 = b22_hi5 & 0x0f;
                        cols.b22_hi_lo4 = F::from_canonical_u8(b22_hi_lo4);
                        cols.b22_hi_top = F::from_canonical_u8(b22_hi5 >> 4);
                        record_u4(&mut xor, b22_hi_lo4);

                        let b23_lo4 = b23 & 0x0f;
                        cols.b23_lo4 = F::from_canonical_u8(b23_lo4);
                        record_u4(&mut xor, b23_lo4);
                        for bit in 0..4 {
                            cols.b23_bits[bit] = F::from_canonical_u8((b23 >> (4 + bit)) & 1);
                        }

                        cols.b25_lo1 = F::from_canonical_u8(b25 & 1);
                        let b25_hi7 = b25 >> 1;
                        cols.b25_hi7 = F::from_canonical_u8(b25_hi7);
                        record_u7(&mut xor, b25_hi7);

                        let b26_lo4 = b26 & 0x0f;
                        let b26_hi4 = b26 >> 4;
                        cols.b26_lo4 = F::from_canonical_u8(b26_lo4);
                        cols.b26_hi4 = F::from_canonical_u8(b26_hi4);
                        record_u4(&mut xor, b26_lo4);
                        record_u4(&mut xor, b26_hi4);

                        cols.b27 = F::from_canonical_u8(b27);
                        let b27_lo7 = record_u7(&mut xor, b27);
                        cols.b27_lo7 = F::from_canonical_u8(b27_lo7);

                        let leaf0_hi3 = b29 & 7;
                        let b29_hi5 = b29 >> 3;
                        for bit in 0..3 {
                            cols.leaf0_bits[bit] = F::from_canonical_u8((leaf0_hi3 >> bit) & 1);
                        }
                        let b29_lo4 = b29_hi5 & 0x0f;
                        cols.b29_lo4 = F::from_canonical_u8(b29_lo4);
                        cols.b29_top = F::from_canonical_u8(b29_hi5 >> 4);
                        record_u4(&mut xor, b29_lo4);
                    }

                    // Write SlhForsDigest row (1 row).
                    {
                        let cols: &mut SlhForsDigestCols<F> = fors_dig_c[local_i
                            * SLH_FORS_DIGEST_WIDTH
                            ..(local_i + 1) * SLH_FORS_DIGEST_WIDTH]
                            .borrow_mut();
                        cols.active = F::one();
                        set_limbs(&mut cols.pk_seed, &pk_seed_l);
                        set_limbs(&mut cols.fors_pk, &fors_pk_l);
                        for k in 0..5 {
                            cols.fors_ctx[k] = F::from_canonical_u16(fors_ctx[k]);
                        }
                        for p in 0..7 {
                            let b0 = h30[3 * p];
                            let b1 = h30[3 * p + 1];
                            let b2 = h30[3 * p + 2];
                            cols.b_even[p] = F::from_canonical_u8(b0);
                            cols.b_odd[p] = F::from_canonical_u8(b2);
                            cols.pair_xors[p] =
                                F::from_canonical_u8(record_u8_pair(&mut xor, b0, b2));
                            let lo4 = b1 & 0x0f;
                            let hi4 = b1 >> 4;
                            cols.b1_lo4[p] = F::from_canonical_u8(lo4);
                            cols.b1_hi4[p] = F::from_canonical_u8(hi4);
                            record_u4(&mut xor, lo4);
                            record_u4(&mut xor, hi4);
                        }
                        cols.b21_pad = F::from_canonical_u8(h30[21]);
                        cols.b21_xor = F::from_canonical_u8(record_u8_pair(&mut xor, h30[21], 0));
                    }

                    // 3. Hypertree (6 layers).
                    let mut cur_ht_node = fors_pk_bytes;
                    let mut rem_tree = parts.tree_idx;
                    for layer in 0..SLH_D {
                        let lsig = &signed.sig.ht_sigs[layer];
                        let (tree_l, kp_l) = ht_layer_addr(&parts, layer);
                        debug_assert_eq!(tree_l, rem_tree);

                        // Extract 5 x 11-bit chunks of `rem_tree`.
                        let r_chunks: [u16; 5] =
                            core::array::from_fn(|k| ((rem_tree >> (SLH_HP * k)) & 0x7ff) as u16);

                        let adrs_ht_msg = Adrs16::ht_msg(layer as u8, tree_l, kp_l);
                        comps.push((
                            compression_input_ht_msg(pk_seed, &adrs_ht_msg, &cur_ht_node, lsig.ctr),
                            1,
                        ));
                        let ht_msg_full = Blake3Hash::eval_ht_msg_full(
                            pk_seed,
                            &adrs_ht_msg,
                            &cur_ht_node,
                            lsig.ctr,
                        );
                        let mut msg18 = [0u8; WOTS_MSG_BYTES];
                        msg18.copy_from_slice(&ht_msg_full[..WOTS_MSG_BYTES]);
                        let digits = msg_to_wots_digits(&msg18);
                        if !wots_digits_on_target(&digits) {
                            return Err(format!(
                                "SLH-DSA layer {layer} WOTS+C digits do not satisfy target sum"
                            ));
                        }

                        let adrs_wots_pk = Adrs16::wots_pk(layer as u8, tree_l, kp_l);
                        let wots_pk_adrs_l = adrs_wots_pk.to_limbs();
                        let ctx_wots: [u16; 6] = [
                            layer as u16,
                            wots_pk_adrs_l[1],
                            wots_pk_adrs_l[2],
                            wots_pk_adrs_l[3],
                            wots_pk_adrs_l[4],
                            wots_pk_adrs_l[5],
                        ];
                        let tree_adrs_base =
                            Adrs16::tree_addr(layer as u8, tree_l, 0, 0).to_limbs();
                        let ctx_tree: [u16; 6] = [
                            layer as u16,
                            tree_adrs_base[1],
                            tree_adrs_base[2],
                            tree_adrs_base[3],
                            tree_adrs_base[4],
                            0,
                        ];

                        // WOTS chains (71 rows).
                        let mut tips = [[0u8; N]; WOTS_LEN];
                        let mut chain_x_all = [[[0u16; 8]; 4]; WOTS_LEN];
                        let mut chain_hi_all = [[[0u16; 8]; 3]; WOTS_LEN];
                        for i in 0..WOTS_LEN {
                            let d = digits[i] as usize;
                            let sig_node = &lsig.wots_sig[i];
                            write_node_range_row(
                                &mut nr_c[nr_cursor * NODE_RANGE_WIDTH
                                    ..(nr_cursor + 1) * NODE_RANGE_WIDTH],
                                sig_node,
                                &mut xor,
                            );
                            nr_cursor += 1;

                            let mut cur = *sig_node;
                            chain_x_all[i][d] = bytes16_to_limbs(&cur);
                            for step in d..3 {
                                let adrs = Adrs16::wots_hash(
                                    layer as u8,
                                    tree_l,
                                    kp_l,
                                    i as u8,
                                    step as u8,
                                );
                                let (next, hi) = f_step(pk_seed, &adrs, &cur, &mut comps);
                                chain_hi_all[i][step] = bytes16_to_limbs(&hi);
                                cur = next;
                                chain_x_all[i][step + 1] = bytes16_to_limbs(&cur);
                            }
                            tips[i] = cur;
                        }

                        // T_71 -> wots_pk (19 MultiLeaf rows).
                        ml_events.clear();
                        let wots_pk_bytes =
                            record_t_71(pk_seed, &adrs_wots_pk, &tips, &mut ml_events, |ci| {
                                comps.push((ci, 1))
                            });
                        let wots_pk_l = bytes16_to_limbs(&wots_pk_bytes);
                        for ev in &ml_events {
                            write_multi_leaf_row(
                                &mut ml_c[ml_cursor * MULTI_LEAF_WIDTH
                                    ..(ml_cursor + 1) * MULTI_LEAF_WIDTH],
                                ev,
                            );
                            ml_cursor += 1;
                        }

                        // Write 71 WotsChainSlh rows.
                        let chain_base = local_i * chain_per + layer * WOTS_LEN;
                        for i in 0..WOTS_LEN {
                            let d = digits[i] as usize;
                            let cols: &mut WotsChainSlhCols<F> = chain_c[(chain_base + i)
                                * WOTS_CHAIN_SLH_WIDTH
                                ..(chain_base + i + 1) * WOTS_CHAIN_SLH_WIDTH]
                                .borrow_mut();
                            cols.active = F::one();
                            cols.s0 = F::from_bool(d == 0);
                            cols.s1 = F::from_bool(d <= 1);
                            cols.s2 = F::from_bool(d <= 2);
                            set_limbs(&mut cols.pk_seed, &pk_seed_l);
                            for k in 0..6 {
                                cols.ctx[k] = F::from_canonical_u16(ctx_wots[k]);
                            }
                            set_limbs(&mut cols.out_pk, &wots_pk_l);
                            cols.chain_idx = F::from_canonical_usize(i);
                            for slot in 0..4 {
                                set_limbs(&mut cols.x[slot], &chain_x_all[i][slot]);
                            }
                            for step in 0..3 {
                                set_limbs(&mut cols.hi[step], &chain_hi_all[i][step]);
                            }
                        }

                        // Write 3 WotsThird rows.
                        let ht_msg_l = bytes32_to_limbs(&ht_msg_full);
                        let h9: [u16; 9] = ht_msg_l[..9].try_into().unwrap();
                        let third_row = local_i * third_per + layer * 3;
                        let (sum0, sum1) = write_wots_thirds(
                            &mut third_c
                                [third_row * WOTS_THIRD_WIDTH..(third_row + 3) * WOTS_THIRD_WIDTH],
                            &pk_seed_l,
                            &ctx_wots,
                            &wots_pk_l,
                            &h9,
                        );

                        // Climb 11 Hypertree Merkle levels.
                        let mut cur_m = wots_pk_bytes;
                        let mut cur_idx = kp_l;
                        let merkle_start = merkle_cursor;
                        for h in 0..SLH_HP {
                            let sibling = &lsig.auth_path[h];
                            write_node_range_row(
                                &mut nr_c[nr_cursor * NODE_RANGE_WIDTH
                                    ..(nr_cursor + 1) * NODE_RANGE_WIDTH],
                                sibling,
                                &mut xor,
                            );
                            nr_cursor += 1;

                            let d0 = cur_idx & 1;
                            let parent_idx = cur_idx >> 1;
                            let (left_b, right_b) =
                                if d0 == 0 { (&cur_m, sibling) } else { (sibling, &cur_m) };
                            let adrs =
                                Adrs16::tree_addr(layer as u8, tree_l, (h + 1) as u8, parent_idx);
                            let (next_b, hi_b) =
                                h_step(pk_seed, &adrs, left_b, right_b, &mut comps);

                            let ib = cur_idx.to_le_bytes();
                            let pb = parent_idx.to_le_bytes();
                            let cols: &mut MerkleStepSlhCols<F> = merkle_c[merkle_cursor
                                * MERKLE_STEP_SLH_WIDTH
                                ..(merkle_cursor + 1) * MERKLE_STEP_SLH_WIDTH]
                                .borrow_mut();
                            cols.active = F::one();
                            cols.is_start = F::from_bool(h == 0);
                            cols.is_end = F::from_bool(h + 1 == SLH_HP);
                            set_limbs(&mut cols.pk_seed, &pk_seed_l);
                            for k in 0..6 {
                                cols.ctx[k] = F::from_canonical_u16(ctx_tree[k]);
                            }
                            cols.adrs_type = F::from_canonical_u8(ADRS_TREE);
                            cols.height = F::from_canonical_usize(h);
                            for k in 0..3 {
                                cols.idx_b[k] = F::from_canonical_u8(ib[k]);
                                cols.p_b[k] = F::from_canonical_u8(pb[k]);
                                cols.byte_xors[k] =
                                    F::from_canonical_u8(record_u8_pair(&mut xor, ib[k], pb[k]));
                            }
                            cols.d0 = F::from_canonical_u32(d0);
                            cols.end_h = F::from_canonical_usize(SLH_HP);
                            // end_idx = [0, 0, 0]
                            set_limbs(&mut cols.node, &bytes16_to_limbs(&cur_m));
                            set_limbs(&mut cols.left, &bytes16_to_limbs(left_b));
                            set_limbs(&mut cols.right, &bytes16_to_limbs(right_b));
                            set_limbs(&mut cols.next_node, &bytes16_to_limbs(&next_b));
                            set_limbs(&mut cols.out_hi, &bytes16_to_limbs(&hi_b));

                            cur_m = next_b;
                            cur_idx = parent_idx;
                            merkle_cursor += 1;
                        }
                        let next_root_l = bytes16_to_limbs(&cur_m);
                        for m_row in merkle_start..merkle_cursor {
                            let cols: &mut MerkleStepSlhCols<F> = merkle_c[m_row
                                * MERKLE_STEP_SLH_WIDTH
                                ..(m_row + 1) * MERKLE_STEP_SLH_WIDTH]
                                .borrow_mut();
                            set_limbs(&mut cols.target_root, &next_root_l);
                        }

                        // Write HtLayer row.
                        {
                            let ht_row = local_i * ht_per + layer;
                            let cols: &mut HtLayerCols<F> = ht_c
                                [ht_row * HT_LAYER_WIDTH..(ht_row + 1) * HT_LAYER_WIDTH]
                                .borrow_mut();
                            cols.active = F::one();
                            cols.is_top = F::from_bool(layer + 1 == SLH_D);
                            cols.layer = F::from_canonical_usize(layer);
                            set_limbs(&mut cols.pk_seed, &pk_seed_l);
                            set_limbs(&mut cols.pk_root, &pk_root_l);
                            set_limbs(&mut cols.cur_node, &bytes16_to_limbs(&cur_ht_node));
                            set_limbs(&mut cols.wots_pk, &wots_pk_l);
                            set_limbs(&mut cols.next_root, &next_root_l);
                            set_limbs16(&mut cols.ht_msg, &ht_msg_l);
                            cols.sum0 = F::from_canonical_u32(sum0);
                            cols.sum1 = F::from_canonical_u32(sum1);

                            let r0_lo8 = (r_chunks[0] & 0xff) as u8;
                            let r0_hi3 = (r_chunks[0] >> 8) as u8;
                            let r1_lo4 = (r_chunks[1] & 0x0f) as u8;
                            let r1_b4 = ((r_chunks[1] >> 4) & 1) as u8;
                            let r1_hi6 = (r_chunks[1] >> 5) as u8;
                            let r2_b0 = (r_chunks[2] & 1) as u8;
                            let r2_b1 = ((r_chunks[2] >> 1) & 1) as u8;
                            let r2_mid8 = ((r_chunks[2] >> 2) & 0xff) as u8;
                            let r2_hi1 = (r_chunks[2] >> 10) as u8;
                            let r3_lo7 = (r_chunks[3] & 0x7f) as u8;
                            let r3_hi4 = (r_chunks[3] >> 7) as u8;
                            let r4_lo4 = (r_chunks[4] & 0x0f) as u8;
                            let r4_hi7 = (r_chunks[4] >> 4) as u8;
                            let kp_lo8 = (kp_l & 0xff) as u8;
                            let kp_hi3 = ((kp_l >> 8) & 0x07) as u8;
                            let ctr_b = lsig.ctr.to_le_bytes();

                            cols.r0_lo8 = F::from_canonical_u8(r0_lo8);
                            cols.r0_hi3 = F::from_canonical_u8(r0_hi3);
                            cols.r1_lo4 = F::from_canonical_u8(r1_lo4);
                            cols.r1_b4 = F::from_canonical_u8(r1_b4);
                            cols.r1_hi6 = F::from_canonical_u8(r1_hi6);
                            cols.r2_b0 = F::from_canonical_u8(r2_b0);
                            cols.r2_b1 = F::from_canonical_u8(r2_b1);
                            cols.r2_mid8 = F::from_canonical_u8(r2_mid8);
                            cols.r2_hi1 = F::from_canonical_u8(r2_hi1);
                            cols.r3_lo7 = F::from_canonical_u8(r3_lo7);
                            cols.r3_hi4 = F::from_canonical_u8(r3_hi4);
                            cols.r4_lo4 = F::from_canonical_u8(r4_lo4);
                            cols.r4_hi7 = F::from_canonical_u8(r4_hi7);
                            cols.kp_lo8 = F::from_canonical_u8(kp_lo8);
                            cols.kp_hi3 = F::from_canonical_u8(kp_hi3);
                            for k in 0..4 {
                                cols.ctr_b[k] = F::from_canonical_u8(ctr_b[k]);
                            }
                            cols.byte_xors[0] =
                                F::from_canonical_u8(record_u8_pair(&mut xor, r0_lo8, kp_lo8));
                            cols.byte_xors[1] =
                                F::from_canonical_u8(record_u8_pair(&mut xor, r2_mid8, ctr_b[0]));
                            cols.byte_xors[2] =
                                F::from_canonical_u8(record_u8_pair(&mut xor, ctr_b[1], ctr_b[2]));
                            cols.byte_xors[3] =
                                F::from_canonical_u8(record_u8_pair(&mut xor, ctr_b[3], 0));

                            record_u4(&mut xor, r0_hi3);
                            record_u4(&mut xor, r1_lo4);
                            record_u4(&mut xor, r3_hi4);
                            record_u4(&mut xor, r4_lo4);
                            record_u4(&mut xor, kp_hi3);
                            record_u7(&mut xor, r1_hi6);
                            record_u7(&mut xor, r3_lo7);
                            record_u7(&mut xor, r4_hi7);
                        }

                        cur_ht_node = cur_m;
                        rem_tree >>= SLH_HP;
                    }

                    if cur_ht_node != *pk_root {
                        return Err("SLH-DSA signature failed Hypertree root verification".into());
                    }
                    debug_assert_eq!(nr_cursor, (local_i + 1) * nr_per);
                    debug_assert_eq!(merkle_cursor, (local_i + 1) * merkle_per);
                    debug_assert_eq!(ml_cursor, (local_i + 1) * ml_per);
                }
                Ok((comps, xor))
            },
        )
        .collect();

    let chunk_results = chunk_results?;
    let total_comps = batch_compression_count(n, scheme);
    let mut compressions = Vec::with_capacity(total_comps);
    let mut aux_xor = XorByteCounts::default();
    for (c, x) in chunk_results {
        compressions.extend(c);
        aux_xor.merge(x);
    }

    let entries: Vec<BatchEntry> = batch.iter().map(SlhDsaSignedMessage::entry).collect();
    let common_msg = matches!(mode, BatchMode::CommonMessage(_));
    let (root, batch_trace) =
        build_batch_agg_trace(&entries, common_msg, &mut compressions, &mut aux_xor);
    debug_assert_eq!(compressions.len(), total_comps);

    let (chain_head, chain_tail) = split_head_tail(chain_buf, WOTS_CHAIN_SLH_WIDTH);
    let batch_chip_id = match layout {
        BatchPublicLayout::Direct => PQ_CHIP_BATCH_AGG,
        BatchPublicLayout::Recursive => PQ_CHIP_BATCH_AGG_REC,
    };

    let mut chip_traces = vec![
        (chip_name(PQ_CHIP_NODE_RANGE), to_compressed_matrix(nr_buf, NODE_RANGE_WIDTH, n * nr_per)),
        (chip_name(PQ_CHIP_SLH_SIG), to_compressed_matrix(sig_buf, SLH_SIG_WIDTH, n)),
        (
            chip_name(PQ_CHIP_SLH_TREE_DIGEST),
            to_compressed_matrix(tree_dig_buf, SLH_TREE_DIGEST_WIDTH, n),
        ),
        (
            chip_name(PQ_CHIP_SLH_FORS_DIGEST),
            to_compressed_matrix(fors_dig_buf, SLH_FORS_DIGEST_WIDTH, n),
        ),
        (
            chip_name(PQ_CHIP_FORS_LEAF),
            to_compressed_matrix(fors_leaf_buf, FORS_LEAF_WIDTH, n * fors_per),
        ),
        (chip_name(PQ_CHIP_HT_LAYER), to_compressed_matrix(ht_buf, HT_LAYER_WIDTH, n * ht_per)),
        (
            chip_name(PQ_CHIP_WOTS_THIRD),
            to_compressed_matrix(third_buf, WOTS_THIRD_WIDTH, n * third_per),
        ),
        (chip_name(PQ_CHIP_SLH_WOTS_CHAIN), chain_head),
        (
            chip_name(PQ_CHIP_MERKLE_STEP),
            to_compressed_matrix(merkle_buf, MERKLE_STEP_SLH_WIDTH, n * merkle_per),
        ),
        (chip_name(PQ_CHIP_MULTI_LEAF), to_compressed_matrix(ml_buf, MULTI_LEAF_WIDTH, n * ml_per)),
        (chip_name(batch_chip_id), batch_trace),
    ];
    if let Some(tail) = chain_tail {
        chip_traces.push((chip_name(PQ_CHIP_SLH_WOTS_CHAIN_TAIL), tail));
    }

    let statement = PqStatement {
        version: PQ_PROTOCOL_VERSION,
        scheme_tag: scheme.tag(Blake3Hash::HASH_ID),
        sig_count: n as u32,
        batch_commitment: root,
        common_msg_flag: mode.flag(),
        common_msg_digest: mode.digest(),
    };

    Ok(LeafWitness { statement, chip_traces, compressions, aux_xor })
}
