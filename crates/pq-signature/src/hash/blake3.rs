//! Default BLAKE3 (`keyed_hash`) hash backend for XMSS-128 & SLH-DSA-128s.
//!
//! Every primitive is built from official `blake3::keyed_hash` with the 32-byte key
//! `[adrs16 || pk_seed]` (or `[DOMAIN_HMSG || pk_seed]` for `H_msg`), so the `Adrs16` address
//! travels inside the chaining value and every `F` / `H` call is exactly one compression:
//! - `F(pk_seed, adrs16, x[16])`                -> 16 B message, 1 compression
//! - `H(pk_seed, adrs16, L[16], R[16])`          -> 32 B message, 1 compression
//! - `H_msg(r[16], pk_seed, root[16], m[32])`    -> 64 B message, 1 compression
//! - `H_ht_msg(pk_seed, adrs16, root[16], ctr[4])` -> 20 B message, 1 compression
//! - `T_14(pk_seed, adrs16, 14 x 16 B)`          -> 224 B = 1 chunk, 4 compressions
//! - `T_71(pk_seed, adrs16, 71 x 16 B)`          -> 1136 B = 2 chunks + parent, 19 compressions
//!
//! Reuses `blake3-air::blake3::CompressionAir`, `blake3-air::byte::XorByteTableAir`, and the
//! CUDA `NativeWitnessWriter` verbatim.

use p3_field::{AbstractField, PrimeField32};
use prover_core::ir::air::NativeAirBuilder;

use blake3_air::{blake3::CompressionInput, byte::XorByteBuses};

use crate::{
    hash::{PqHashCircuit, PqHashSpec, DOMAIN_HMSG_PREFIX},
    spec::{
        bytes16_to_limbs, bytes32_to_limbs, bytes32_to_u32s, bytes64_to_u32s, keyed_cv, Adrs16, N,
        SLH_M,
    },
};
use recursion::chips::transcript::blake3::BLAKE_BUSES;

/// BLAKE3 compression flag bits (BLAKE3 specification Section 2).
pub const FLAG_CHUNK_START: u8 = 1;
pub const FLAG_CHUNK_END: u8 = 2;
pub const FLAG_PARENT: u8 = 4;
pub const FLAG_ROOT: u8 = 8;
pub const FLAG_KEYED_HASH: u8 = 16;
/// `KEYED | CHUNK_START | CHUNK_END | ROOT` (single-block keyed hash).
pub const FLAGS_KEYED_SINGLE: u8 = FLAG_KEYED_HASH | FLAG_CHUNK_START | FLAG_CHUNK_END | FLAG_ROOT; // 27
/// `KEYED | CHUNK_START` (first block of a multi-block chunk).
pub const FLAGS_KEYED_FIRST: u8 = FLAG_KEYED_HASH | FLAG_CHUNK_START; // 17
/// `KEYED` (middle block of a multi-block chunk).
pub const FLAGS_KEYED_MID: u8 = FLAG_KEYED_HASH; // 16
/// `KEYED | CHUNK_END` (last block of a multi-block chunk; produces the chunk CV).
pub const FLAGS_KEYED_LAST: u8 = FLAG_KEYED_HASH | FLAG_CHUNK_END; // 18
/// `KEYED | PARENT | ROOT` (root parent of a multi-chunk `T_len`).
pub const FLAGS_KEYED_PARENT_ROOT: u8 = FLAG_KEYED_HASH | FLAG_PARENT | FLAG_ROOT; // 28
/// `DERIVE_KEY_MATERIAL | CHUNK_START | CHUNK_END | ROOT` (batch aggregation leaf / node).
pub const FLAGS_DERIVE_SINGLE: u8 = 64 | FLAG_CHUNK_START | FLAG_CHUNK_END | FLAG_ROOT; // 75

/// Reuse recursion's exact BLAKE3 XOR & compression buses so `Blake3Compress*` and `Blake3Xor`
/// share bit-for-bit identical AIR programs across every layer.
pub const fn blake3_xor_buses() -> XorByteBuses {
    BLAKE_BUSES.xor
}

pub const BLAKE3_COMPRESS_BUS_KIND: u32 = BLAKE_BUSES.xor.kind;
pub const BLAKE3_COMPRESS_SCHEMA: u32 = BLAKE_BUSES.compression;

#[inline]
pub fn prefix_limbs(prefix: &[u8; 16]) -> [u16; 8] {
    bytes16_to_limbs(prefix)
}

/// Exact `CompressionInput` for `H(pk_seed, adrs, left, right)` (32-byte single block).
pub fn compression_input_h(
    pk_seed: &[u8; N],
    adrs: &Adrs16,
    left: &[u8; N],
    right: &[u8; N],
) -> CompressionInput {
    let mut block = [0u8; 64];
    block[..N].copy_from_slice(left);
    block[N..2 * N].copy_from_slice(right);
    CompressionInput {
        cv: bytes32_to_u32s(&keyed_cv(adrs, pk_seed)),
        block: bytes64_to_u32s(&block),
        counter: 0,
        block_len: (2 * N) as u8,
        flags: FLAGS_KEYED_SINGLE,
    }
}

/// Exact `CompressionInput` for `H_ht_msg(pk_seed, adrs, child_root, ctr)` (20-byte block).
pub fn compression_input_ht_msg(
    pk_seed: &[u8; N],
    adrs: &Adrs16,
    child_root: &[u8; N],
    ctr: u32,
) -> CompressionInput {
    let mut block = [0u8; 64];
    block[..N].copy_from_slice(child_root);
    block[N..N + 4].copy_from_slice(&ctr.to_le_bytes());
    CompressionInput {
        cv: bytes32_to_u32s(&keyed_cv(adrs, pk_seed)),
        block: bytes64_to_u32s(&block),
        counter: 0,
        block_len: (N + 4) as u8,
        flags: FLAGS_KEYED_SINGLE,
    }
}

/// Exact `CompressionInput` for `H_msg(r_rand, pk_seed, pk_root, msg_digest)` (64-byte block).
pub fn compression_input_h_msg(
    r_rand: &[u8; N],
    pk_seed: &[u8; N],
    pk_root: &[u8; N],
    msg_digest: &[u8; 32],
) -> CompressionInput {
    let mut key = [0u8; 32];
    key[..16].copy_from_slice(&DOMAIN_HMSG_PREFIX);
    key[16..].copy_from_slice(pk_seed);
    let mut block = [0u8; 64];
    block[..N].copy_from_slice(r_rand);
    block[N..2 * N].copy_from_slice(pk_root);
    block[2 * N..].copy_from_slice(msg_digest);
    CompressionInput {
        cv: bytes32_to_u32s(&key),
        block: bytes64_to_u32s(&block),
        counter: 0,
        block_len: 64,
        flags: FLAGS_KEYED_SINGLE,
    }
}

/// Evaluate one raw BLAKE3 compression (identical to `blake3-air` witness computation).
pub fn compress_raw(input: &CompressionInput) -> [u32; 8] {
    use blake3_air::{blake3::SCHEDULE, G_INDICES, IV};
    let mut state = [0u32; 16];
    state[..8].copy_from_slice(&input.cv);
    state[8..12].copy_from_slice(&IV[..4]);
    state[12] = input.counter;
    state[13] = 0;
    state[14] = u32::from(input.block_len);
    state[15] = u32::from(input.flags);
    for sigma in &SCHEDULE {
        for (g, &[a, b, c, d]) in G_INDICES.iter().enumerate() {
            state[a] = state[a].wrapping_add(state[b]).wrapping_add(input.block[sigma[2 * g]]);
            state[d] = (state[d] ^ state[a]).rotate_right(16);
            state[c] = state[c].wrapping_add(state[d]);
            state[b] = (state[b] ^ state[c]).rotate_right(12);
            state[a] = state[a].wrapping_add(state[b]).wrapping_add(input.block[sigma[2 * g + 1]]);
            state[d] = (state[d] ^ state[a]).rotate_right(8);
            state[c] = state[c].wrapping_add(state[d]);
            state[b] = (state[b] ^ state[c]).rotate_right(7);
        }
    }
    core::array::from_fn(|i| state[i] ^ state[i + 8])
}

#[inline]
pub fn u32s_to_bytes32(words: &[u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for i in 0..8 {
        out[4 * i..4 * i + 4].copy_from_slice(&words[i].to_le_bytes());
    }
    out
}

#[inline]
pub fn cv_limbs(words: &[u32; 8]) -> [u16; 16] {
    bytes32_to_limbs(&u32s_to_bytes32(words))
}

/// Default BLAKE3 hash backend marker type.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Blake3Hash;

impl PqHashSpec for Blake3Hash {
    const HASH_ID: u8 = 1;
    const HASH_NAME: &'static str = "blake3-keyed";

    fn eval_f(pk_seed: &[u8; N], adrs: &Adrs16, x: &[u8; N]) -> [u8; N] {
        let hash = blake3::keyed_hash(&keyed_cv(adrs, pk_seed), x);
        let mut out = [0u8; N];
        out.copy_from_slice(&hash.as_bytes()[..N]);
        out
    }

    fn eval_h(pk_seed: &[u8; N], adrs: &Adrs16, left: &[u8; N], right: &[u8; N]) -> [u8; N] {
        let mut msg = [0u8; 2 * N];
        msg[..N].copy_from_slice(left);
        msg[N..].copy_from_slice(right);
        let hash = blake3::keyed_hash(&keyed_cv(adrs, pk_seed), &msg);
        let mut out = [0u8; N];
        out.copy_from_slice(&hash.as_bytes()[..N]);
        out
    }

    fn eval_t_len(pk_seed: &[u8; N], adrs: &Adrs16, leaves: &[[u8; N]]) -> [u8; N] {
        let mut msg = Vec::with_capacity(leaves.len() * N);
        for leaf in leaves {
            msg.extend_from_slice(leaf);
        }
        let hash = blake3::keyed_hash(&keyed_cv(adrs, pk_seed), &msg);
        let mut out = [0u8; N];
        out.copy_from_slice(&hash.as_bytes()[..N]);
        out
    }

    fn eval_h_msg(
        r_rand: &[u8; N],
        pk_seed: &[u8; N],
        pk_root: &[u8; N],
        msg_digest: &[u8; 32],
    ) -> [u8; SLH_M] {
        let full = Self::eval_h_msg_full(r_rand, pk_seed, pk_root, msg_digest);
        let mut out = [0u8; SLH_M];
        out.copy_from_slice(&full[..SLH_M]);
        out
    }

    fn eval_h_msg_full(
        r_rand: &[u8; N],
        pk_seed: &[u8; N],
        pk_root: &[u8; N],
        msg_digest: &[u8; 32],
    ) -> [u8; 32] {
        let mut key = [0u8; 32];
        key[..16].copy_from_slice(&DOMAIN_HMSG_PREFIX);
        key[16..].copy_from_slice(pk_seed);
        let mut msg = [0u8; 64];
        msg[..N].copy_from_slice(r_rand);
        msg[N..2 * N].copy_from_slice(pk_root);
        msg[2 * N..].copy_from_slice(msg_digest);
        *blake3::keyed_hash(&key, &msg).as_bytes()
    }

    fn eval_ht_msg_full(
        pk_seed: &[u8; N],
        adrs: &Adrs16,
        child_root: &[u8; N],
        ctr: u32,
    ) -> [u8; 32] {
        let mut msg = [0u8; N + 4];
        msg[..N].copy_from_slice(child_root);
        msg[N..].copy_from_slice(&ctr.to_le_bytes());
        *blake3::keyed_hash(&keyed_cv(adrs, pk_seed), &msg).as_bytes()
    }

    fn eval_prf(pk_seed: &[u8; N], sk_seed: &[u8; N], adrs: &Adrs16) -> [u8; N] {
        Self::eval_f(pk_seed, adrs, sk_seed)
    }
}

/// Emit a lookup receive on `blake3-air::CompressionAir` (`CompressionAir` sends with multiplicity).
#[allow(clippy::too_many_arguments)]
pub fn emit_blake3_compression_recv<AB: NativeAirBuilder>(
    builder: &mut AB,
    active: AB::VarMaybeExt,
    cv: &[AB::VarMaybeExt; 16],
    block: &[AB::VarMaybeExt; 32],
    counter_lo: AB::VarMaybeExt,
    counter_hi: AB::VarMaybeExt,
    block_len: AB::VarMaybeExt,
    flags: AB::VarMaybeExt,
    output: &[AB::VarMaybeExt; 16],
) {
    let mut tuple = Vec::with_capacity(69);
    tuple.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(BLAKE3_COMPRESS_SCHEMA)));
    tuple.extend(cv.iter().cloned());
    tuple.extend(block.iter().cloned());
    tuple.push(counter_lo);
    tuple.push(counter_hi);
    tuple.push(block_len);
    tuple.push(flags);
    tuple.extend(output.iter().cloned());
    let denom = builder.lookup_denominator(
        AB::VarMaybeExt::from(AB::F::from_canonical_u32(BLAKE3_COMPRESS_BUS_KIND)),
        tuple,
    );
    builder.retain_precomputed(denom);
    builder.recv(active);
}

/// Emit a 2-byte range check `(a, b) in [0..=255]^2` via `XorByteTableAir` projection 0.
pub fn emit_u8_pair_range<AB: NativeAirBuilder>(
    builder: &mut AB,
    active: AB::VarMaybeExt,
    a: AB::VarMaybeExt,
    b: AB::VarMaybeExt,
    a_xor_b: AB::VarMaybeExt,
) {
    let buses = blake3_xor_buses();
    buses.retain(builder, 0, &[a, b, a_xor_b]);
    builder.recv(active);
}

/// Emit a 4-bit nibble range check `x in [0..=15]` via `XorByteTableAir` projection 1.
pub fn emit_u4_range<AB: NativeAirBuilder>(
    builder: &mut AB,
    active: AB::VarMaybeExt,
    x: AB::VarMaybeExt,
) {
    let buses = blake3_xor_buses();
    buses.retain(builder, 1, &[x.clone(), AB::zero_maybe(), x.clone(), x]);
    builder.recv(active);
}

/// Emit a 7-bit split `x in [0..=255] -> low7 = x & 127` via projection 2 (the lookup itself
/// proves `x` is a byte; `x - low7` is then `0` or `128`).
pub fn emit_u7_split<AB: NativeAirBuilder>(
    builder: &mut AB,
    active: AB::VarMaybeExt,
    x: AB::VarMaybeExt,
    low7: AB::VarMaybeExt,
) {
    let buses = blake3_xor_buses();
    buses.retain(builder, 2, &[x.clone(), AB::zero_maybe(), x, low7]);
    builder.recv(active);
}

impl PqHashCircuit for Blake3Hash {
    const HASH_MAX_BETA_POWER: usize = 69 + 2;

    fn emit_f<AB: NativeAirBuilder>(
        builder: &mut AB,
        active: AB::VarMaybeExt,
        pk_seed: &[AB::VarMaybeExt; 8],
        adrs: &[AB::VarMaybeExt; 8],
        x: &[AB::VarMaybeExt; 8],
        out: &[AB::VarMaybeExt; 8],
        out_hi: &[AB::VarMaybeExt; 8],
    ) where
        AB::F: PrimeField32,
    {
        let cv: [AB::VarMaybeExt; 16] =
            core::array::from_fn(|i| if i < 8 { adrs[i].clone() } else { pk_seed[i - 8].clone() });
        let block: [AB::VarMaybeExt; 32] =
            core::array::from_fn(|i| if i < 8 { x[i].clone() } else { AB::zero_maybe() });
        let output: [AB::VarMaybeExt; 16] =
            core::array::from_fn(|i| if i < 8 { out[i].clone() } else { out_hi[i - 8].clone() });
        emit_blake3_compression_recv(
            builder,
            active,
            &cv,
            &block,
            AB::zero_maybe(),
            AB::zero_maybe(),
            AB::VarMaybeExt::from(AB::F::from_canonical_u8(N as u8)),
            AB::VarMaybeExt::from(AB::F::from_canonical_u8(FLAGS_KEYED_SINGLE)),
            &output,
        );
    }

    fn emit_h<AB: NativeAirBuilder>(
        builder: &mut AB,
        active: AB::VarMaybeExt,
        pk_seed: &[AB::VarMaybeExt; 8],
        adrs: &[AB::VarMaybeExt; 8],
        left: &[AB::VarMaybeExt; 8],
        right: &[AB::VarMaybeExt; 8],
        out: &[AB::VarMaybeExt; 8],
        out_hi: &[AB::VarMaybeExt; 8],
    ) where
        AB::F: PrimeField32,
    {
        let cv: [AB::VarMaybeExt; 16] =
            core::array::from_fn(|i| if i < 8 { adrs[i].clone() } else { pk_seed[i - 8].clone() });
        let block: [AB::VarMaybeExt; 32] = core::array::from_fn(|i| {
            if i < 8 {
                left[i].clone()
            } else if i < 16 {
                right[i - 8].clone()
            } else {
                AB::zero_maybe()
            }
        });
        let output: [AB::VarMaybeExt; 16] =
            core::array::from_fn(|i| if i < 8 { out[i].clone() } else { out_hi[i - 8].clone() });
        emit_blake3_compression_recv(
            builder,
            active,
            &cv,
            &block,
            AB::zero_maybe(),
            AB::zero_maybe(),
            AB::VarMaybeExt::from(AB::F::from_canonical_u8((2 * N) as u8)),
            AB::VarMaybeExt::from(AB::F::from_canonical_u8(FLAGS_KEYED_SINGLE)),
            &output,
        );
    }

    fn emit_h_msg<AB: NativeAirBuilder>(
        builder: &mut AB,
        active: AB::VarMaybeExt,
        r_rand: &[AB::VarMaybeExt; 8],
        pk_seed: &[AB::VarMaybeExt; 8],
        pk_root: &[AB::VarMaybeExt; 8],
        msg_digest: &[AB::VarMaybeExt; 16],
        out: &[AB::VarMaybeExt; 16],
    ) where
        AB::F: PrimeField32,
    {
        let pfx = prefix_limbs(&DOMAIN_HMSG_PREFIX);
        let cv: [AB::VarMaybeExt; 16] = core::array::from_fn(|i| {
            if i < 8 {
                AB::VarMaybeExt::from(AB::F::from_canonical_u16(pfx[i]))
            } else {
                pk_seed[i - 8].clone()
            }
        });
        let block: [AB::VarMaybeExt; 32] = core::array::from_fn(|i| {
            if i < 8 {
                r_rand[i].clone()
            } else if i < 16 {
                pk_root[i - 8].clone()
            } else {
                msg_digest[i - 16].clone()
            }
        });
        emit_blake3_compression_recv(
            builder,
            active,
            &cv,
            &block,
            AB::zero_maybe(),
            AB::zero_maybe(),
            AB::VarMaybeExt::from(AB::F::from_canonical_u8(64)),
            AB::VarMaybeExt::from(AB::F::from_canonical_u8(FLAGS_KEYED_SINGLE)),
            out,
        );
    }

    fn emit_ht_msg<AB: NativeAirBuilder>(
        builder: &mut AB,
        active: AB::VarMaybeExt,
        pk_seed: &[AB::VarMaybeExt; 8],
        adrs: &[AB::VarMaybeExt; 8],
        child_root: &[AB::VarMaybeExt; 8],
        ctr_lo: AB::VarMaybeExt,
        ctr_hi: AB::VarMaybeExt,
        out: &[AB::VarMaybeExt; 16],
    ) where
        AB::F: PrimeField32,
    {
        let cv: [AB::VarMaybeExt; 16] =
            core::array::from_fn(|i| if i < 8 { adrs[i].clone() } else { pk_seed[i - 8].clone() });
        let block: [AB::VarMaybeExt; 32] = core::array::from_fn(|i| match i {
            0..=7 => child_root[i].clone(),
            8 => ctr_lo.clone(),
            9 => ctr_hi.clone(),
            _ => AB::zero_maybe(),
        });
        emit_blake3_compression_recv(
            builder,
            active,
            &cv,
            &block,
            AB::zero_maybe(),
            AB::zero_maybe(),
            AB::VarMaybeExt::from(AB::F::from_canonical_u8((N + 4) as u8)),
            AB::VarMaybeExt::from(AB::F::from_canonical_u8(FLAGS_KEYED_SINGLE)),
            out,
        );
    }
}

// ================================================================================================
// `T_len` stream recording (single chunk `T_14`, two-chunk `T_71` with a root parent)
// ================================================================================================

/// One witnessed row of `Blake3MultiLeafAir`.
#[derive(Clone, Debug)]
pub struct MultiLeafRowEvent {
    /// First block of a chunk (CV input is the keyed CV `[adrs16 || pk_seed]`).
    pub is_first: bool,
    /// Last block of a chunk (`emit_chunk_cv` for two-chunk, `is_single_last` for single-chunk).
    pub is_last: bool,
    /// Root parent row merging the two chunk CVs (`FLAGS_KEYED_PARENT_ROOT`).
    pub is_parent: bool,
    /// Chunk selector (`false` = chunk 0 / counter 0, `true` = chunk 1 / counter 1).
    pub chunk1: bool,
    /// `T_71` (two chunks + parent) versus `T_14` (single chunk).
    pub two_chunk: bool,
    pub pk_seed: [u16; 8],
    pub out_pk: [u16; 8],
    /// End leaf index of this chunk (`14` for `T_14`, `64` for chunk 0 of `T_71`, `71` for chunk 1 / parent).
    pub leaf_count: u32,
    pub leaf_idx: u32,
    pub slot_active: [u8; 4],
    pub cv_in: [u16; 16],
    pub cv_out: [u16; 16],
    pub block: [u16; 32],
}

fn block_event(
    is_first: bool,
    is_last: bool,
    chunk1: bool,
    two_chunk: bool,
    key_bytes: &[u8; 32],
    out_pk: [u16; 8],
    chunk_end_leaf: usize,
    leaf_idx: usize,
    leaves: &[[u8; N]],
    cv_words: [u32; 8],
    mut on_compress: impl FnMut(CompressionInput),
) -> (MultiLeafRowEvent, [u32; 8]) {
    let take = (chunk_end_leaf - leaf_idx).min(4);
    let mut block_bytes = [0u8; 64];
    let mut slot_active = [0u8; 4];
    for j in 0..take {
        block_bytes[16 * j..16 * (j + 1)].copy_from_slice(&leaves[leaf_idx + j]);
        slot_active[j] = 1;
    }
    let block_len = (take * N) as u8;
    let flags = match (is_first, is_last, two_chunk) {
        (true, true, false) => FLAGS_KEYED_SINGLE,
        (true, true, true) => FLAGS_KEYED_FIRST | FLAG_CHUNK_END,
        (true, false, _) => FLAGS_KEYED_FIRST,
        (false, true, false) => FLAGS_KEYED_LAST | FLAG_ROOT,
        (false, true, true) => FLAGS_KEYED_LAST,
        (false, false, _) => FLAGS_KEYED_MID,
    };
    let counter = if chunk1 { 1 } else { 0 };
    let input = CompressionInput {
        cv: cv_words,
        block: bytes64_to_u32s(&block_bytes),
        counter,
        block_len,
        flags,
    };
    on_compress(input);
    let cv_out_words = compress_raw(&input);
    let block: [u16; 32] =
        core::array::from_fn(|i| u16::from_le_bytes([block_bytes[2 * i], block_bytes[2 * i + 1]]));
    let ev = MultiLeafRowEvent {
        is_first,
        is_last,
        is_parent: false,
        chunk1,
        two_chunk,
        pk_seed: bytes16_to_limbs(key_bytes[16..].try_into().unwrap()),
        out_pk,
        leaf_count: chunk_end_leaf as u32,
        leaf_idx: leaf_idx as u32,
        slot_active,
        cv_in: cv_limbs(&cv_words),
        cv_out: cv_limbs(&cv_out_words),
        block,
    };
    (ev, cv_out_words)
}

/// Record the rows and compressions of a `T_len` stream (`3..=64` leaves, single chunk).
pub fn record_t_single(
    pk_seed: &[u8; N],
    adrs: &Adrs16,
    leaves: &[[u8; N]],
    rows: &mut Vec<MultiLeafRowEvent>,
    mut on_compress: impl FnMut(CompressionInput),
) -> [u8; N] {
    assert!((3..=64).contains(&leaves.len()), "single-chunk T_len requires 3..=64 leaves");
    let key = keyed_cv(adrs, pk_seed);
    let start = rows.len();
    let mut cv = bytes32_to_u32s(&key);
    let mut leaf_idx = 0usize;
    while leaf_idx < leaves.len() {
        let is_first = leaf_idx == 0;
        let is_last = leaf_idx + 4 >= leaves.len();
        let (ev, next) = block_event(
            is_first,
            is_last,
            false,
            false,
            &key,
            [0u16; 8],
            leaves.len(),
            leaf_idx,
            leaves,
            cv,
            &mut on_compress,
        );
        cv = next;
        rows.push(ev);
        leaf_idx += 4;
    }
    let final_full = u32s_to_bytes32(&cv);
    let mut final_bytes = [0u8; N];
    final_bytes.copy_from_slice(&final_full[..N]);
    let out_pk = bytes16_to_limbs(&final_bytes);
    for ev in &mut rows[start..] {
        ev.out_pk = out_pk;
    }
    final_bytes
}

/// Record the rows and compressions of the 2-chunk `T_71` stream (16 + 2 chunk blocks + parent).
pub fn record_t_71(
    pk_seed: &[u8; N],
    adrs: &Adrs16,
    leaves: &[[u8; N]],
    rows: &mut Vec<MultiLeafRowEvent>,
    mut on_compress: impl FnMut(CompressionInput),
) -> [u8; N] {
    assert_eq!(leaves.len(), 71, "T_71 requires exactly 71 leaves");
    let key = keyed_cv(adrs, pk_seed);
    let start = rows.len();
    // Chunk 0: leaves 0..64 (16 full blocks).
    let mut cv0 = bytes32_to_u32s(&key);
    for block_idx in 0..16 {
        let (ev, next) = block_event(
            block_idx == 0,
            block_idx == 15,
            false,
            true,
            &key,
            [0u16; 8],
            64,
            4 * block_idx,
            leaves,
            cv0,
            &mut on_compress,
        );
        cv0 = next;
        rows.push(ev);
    }
    // Chunk 1: leaves 64..71 (64 B + 48 B).
    let mut cv1 = bytes32_to_u32s(&key);
    let (ev, next) = block_event(
        true,
        false,
        true,
        true,
        &key,
        [0u16; 8],
        71,
        64,
        leaves,
        cv1,
        &mut on_compress,
    );
    cv1 = next;
    rows.push(ev);
    let (ev, next) = block_event(
        false,
        true,
        true,
        true,
        &key,
        [0u16; 8],
        71,
        68,
        leaves,
        cv1,
        &mut on_compress,
    );
    cv1 = next;
    rows.push(ev);
    // Root parent: block = cv0 || cv1, flags KEYED | PARENT | ROOT.
    let mut parent_block_bytes = [0u8; 64];
    parent_block_bytes[..32].copy_from_slice(&u32s_to_bytes32(&cv0));
    parent_block_bytes[32..].copy_from_slice(&u32s_to_bytes32(&cv1));
    let parent_input = CompressionInput {
        cv: bytes32_to_u32s(&key),
        block: bytes64_to_u32s(&parent_block_bytes),
        counter: 0,
        block_len: 64,
        flags: FLAGS_KEYED_PARENT_ROOT,
    };
    on_compress(parent_input);
    let parent_out = compress_raw(&parent_input);
    let final_full = u32s_to_bytes32(&parent_out);
    let mut final_bytes = [0u8; N];
    final_bytes.copy_from_slice(&final_full[..N]);
    let out_pk = bytes16_to_limbs(&final_bytes);
    let parent_block: [u16; 32] = core::array::from_fn(|i| {
        u16::from_le_bytes([parent_block_bytes[2 * i], parent_block_bytes[2 * i + 1]])
    });
    rows.push(MultiLeafRowEvent {
        is_first: false,
        is_last: false,
        is_parent: true,
        chunk1: false,
        two_chunk: true,
        pk_seed: bytes16_to_limbs(key[16..].try_into().unwrap()),
        out_pk,
        leaf_count: 71,
        leaf_idx: 0,
        slot_active: [0, 0, 0, 0],
        cv_in: cv_limbs(&bytes32_to_u32s(&key)),
        cv_out: cv_limbs(&parent_out),
        block: parent_block,
    });
    for ev in &mut rows[start..] {
        ev.out_pk = out_pk;
    }
    final_bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t_71_two_chunk_stream_matches_keyed_hash() {
        let pk_seed = [7u8; N];
        let adrs = Adrs16::wots_pk(2, 0x1234, 77);
        let leaves: Vec<[u8; N]> = (0..71)
            .map(|i| {
                let mut leaf = [0u8; N];
                leaf[..4].copy_from_slice(&(i as u32).to_le_bytes());
                leaf[4] = 0xab;
                leaf
            })
            .collect();
        let mut rows = Vec::new();
        let mut compressions = 0usize;
        let out = record_t_71(&pk_seed, &adrs, &leaves, &mut rows, |_| compressions += 1);
        assert_eq!(compressions, 19);
        assert_eq!(rows.len(), 19);
        assert_eq!(rows.iter().filter(|r| r.is_parent).count(), 1);
        assert_eq!(out, Blake3Hash::eval_t_len(&pk_seed, &adrs, &leaves));
    }

    #[test]
    fn t_14_single_chunk_stream_matches_keyed_hash() {
        let pk_seed = [9u8; N];
        let adrs = Adrs16::fors_roots(0x5555, 3);
        let leaves: Vec<[u8; N]> = (0..14)
            .map(|i| {
                let mut leaf = [0u8; N];
                leaf[..4].copy_from_slice(&(i as u32).to_le_bytes());
                leaf
            })
            .collect();
        let mut rows = Vec::new();
        let mut compressions = 0usize;
        let out = record_t_single(&pk_seed, &adrs, &leaves, &mut rows, |_| compressions += 1);
        assert_eq!(compressions, 4);
        assert_eq!(rows.len(), 4);
        assert_eq!(out, Blake3Hash::eval_t_len(&pk_seed, &adrs, &leaves));
    }

    #[test]
    fn primitives_match_official_keyed_hash() {
        let pk_seed = [1u8; N];
        let adrs = Adrs16::wots_hash(0, 0, 5, 3, 1);
        let x = [2u8; N];
        let f = Blake3Hash::eval_f(&pk_seed, &adrs, &x);
        let mut msg = Vec::new();
        msg.extend_from_slice(&x);
        assert_eq!(f, blake3::keyed_hash(&keyed_cv(&adrs, &pk_seed), &msg).as_bytes()[..N]);
        let h = Blake3Hash::eval_h(&pk_seed, &adrs, &x, &[3u8; N]);
        let mut msg = Vec::new();
        msg.extend_from_slice(&x);
        msg.extend_from_slice(&[3u8; N]);
        assert_eq!(h, blake3::keyed_hash(&keyed_cv(&adrs, &pk_seed), &msg).as_bytes()[..N]);
        let hm = Blake3Hash::eval_h_msg(&pk_seed, &pk_seed, &pk_seed, &[4u8; 32]);
        let mut key = [0u8; 32];
        key[..16].copy_from_slice(&DOMAIN_HMSG_PREFIX);
        key[16..].copy_from_slice(&pk_seed);
        let mut msg = [0u8; 64];
        msg[..16].copy_from_slice(&pk_seed);
        msg[16..32].copy_from_slice(&pk_seed);
        msg[32..].copy_from_slice(&[4u8; 32]);
        assert_eq!(hm, blake3::keyed_hash(&key, &msg).as_bytes()[..SLH_M]);
        // The witness-side raw compression equals the official single-block compression.
        let comp = compression_input_h(&pk_seed, &adrs, &x, &[3u8; N]);
        let mut out16 = [0u8; 32];
        out16[..N].copy_from_slice(&h);
        out16.copy_from_slice(&u32s_to_bytes32(&compress_raw(&comp)));
        assert_eq!(u32s_to_bytes32(&compress_raw(&comp))[..N], h);
    }
}
