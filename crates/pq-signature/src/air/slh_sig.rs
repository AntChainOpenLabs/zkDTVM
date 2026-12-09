//! Compact SLH-DSA-128s AIR chips (`d = 6, h' = 11, a = 12, k = 14, w = 4` WOTS+C),
//! every chip strictly `<= 96` columns with zero free IDs and degree <= 1 lookups:
//!
//! 1. `SlhSigAir<H>`       (65 cols,  1 row/sig): `H_msg`, `NodeRange`, `BATCH_ENTRY`, dispatches
//!    `SCHEMA_SLH_TREE_DIGEST` and `SCHEMA_SLH_FORS_DIGEST`.
//! 2. `SlhTreeDigestAir`   (52 cols,  1 row/sig): unpacks `h_msg[10..15]` into 5 x 11-bit
//!    Hypertree chunks, 11-bit `leaf0`, and `fors_ctx[5]`; starts `T_14` and layer-0 `HT_LAYER`.
//! 3. `SlhForsDigestAir`   (59 cols,  1 row/sig): unpacks `h_msg[0..11]` into 14 x 12-bit FORS
//!    indices and dispatches `SCHEMA_FORS_TASK`.
//! 4. `ForsLeafAir<H>`     (58 cols, 14 rows/sig): `F(sk)` + `MERKLE_VERIFY(a=12)` + `MULTI_LEAF`.
//! 5. `HtLayerAir<H>`      (84 cols,  6 rows/sig): shifts `r[0..5]` right by 11 bits per layer,
//!    rebuilds `Adrs16` limbs inline, runs `H_ht_msg`, `WotsThird`, `T_71`, and `MERKLE_VERIFY(h'=11)`.

use core::{borrow::Borrow, marker::PhantomData};
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field, PrimeField32};
use protocol::chip::ChipIdentity;
use prover_core::ir::air::{AirSchema, NativeAir, NativeAirBuilder};

use crate::{
    air::{
        multi_leaf::FORS_LEAF_COUNT, node_range::emit_node_range, pq_chip_identity, PQ_BUS_KIND,
        PQ_CHIP_FORS_LEAF, PQ_CHIP_HT_LAYER, PQ_CHIP_SLH_FORS_DIGEST, PQ_CHIP_SLH_SIG,
        PQ_CHIP_SLH_TREE_DIGEST, SCHEMA_BATCH_ENTRY, SCHEMA_FORS_TASK, SCHEMA_HT_LAYER,
        SCHEMA_MERKLE_VERIFY, SCHEMA_MULTI_LEAF, SCHEMA_MULTI_LEAF_START,
        SCHEMA_MULTI_LEAF_SUMMARY, SCHEMA_SLH_FORS_CTX, SCHEMA_SLH_FORS_DIGEST,
        SCHEMA_SLH_TREE_DIGEST, SCHEMA_WOTS_THIRD,
    },
    hash::{
        blake3::{emit_u4_range, emit_u7_split, emit_u8_pair_range},
        PqHashCircuit,
    },
    spec::{
        ADRS_DOMAIN, ADRS_FORS_ROOTS, ADRS_FORS_TREE, ADRS_HT_MSG, ADRS_TREE, ADRS_WOTS_PK,
        DIGEST_LIMBS, NODE_LIMBS, SLH_A, SLH_D, SLH_HP, WOTS_TARGET_STEPS,
    },
};

// ================================================================================================
// 1. SlhSigAir<H> (65 columns, 1 row/sig)
// ================================================================================================

#[repr(C)]
#[derive(AlignedBorrow, Clone, Debug)]
pub struct SlhSigCols<T> {
    pub active: T,
    pub r_rand: [T; NODE_LIMBS],
    pub pk_seed: [T; NODE_LIMBS],
    pub pk_root: [T; NODE_LIMBS],
    pub msg_digest: [T; DIGEST_LIMBS],
    pub h_msg: [T; DIGEST_LIMBS],
    pub fors_pk: [T; NODE_LIMBS],
}

pub const SLH_SIG_WIDTH: usize = core::mem::size_of::<SlhSigCols<u8>>();
const _: () = assert!(SLH_SIG_WIDTH == 65 && SLH_SIG_WIDTH <= 96);

#[derive(Clone, Copy, Debug, Default)]
pub struct SlhSigAir<H: PqHashCircuit> {
    _hash: PhantomData<H>,
}

impl<H: PqHashCircuit> SlhSigAir<H> {
    pub const fn new() -> Self {
        Self { _hash: PhantomData }
    }
}

impl<F: Field, H: PqHashCircuit> BaseAir<F> for SlhSigAir<H> {
    fn width(&self) -> usize {
        SLH_SIG_WIDTH
    }
}

impl<F: Field, H: PqHashCircuit> AirSchema<F> for SlhSigAir<H> {
    fn identity(&self) -> ChipIdentity {
        pq_chip_identity(PQ_CHIP_SLH_SIG)
    }
    fn max_trace_log_height(&self) -> usize {
        16
    }
}

impl<AB: NativeAirBuilder, H: PqHashCircuit> NativeAir<AB> for SlhSigAir<H>
where
    AB::F: PrimeField32,
{
    fn width(&self) -> usize {
        SLH_SIG_WIDTH
    }
    fn num_public_values(&self) -> usize {
        0
    }
    fn required_max_beta_power(&self) -> usize {
        H::HASH_MAX_BETA_POWER.max(36)
    }

    fn build(&self, b: &mut AB) {
        let local: &SlhSigCols<AB::VarMaybeExt> = b.main().borrow();
        let c = local.clone();
        let one = AB::one_maybe();
        let kind = AB::VarMaybeExt::from(AB::F::from_canonical_u32(PQ_BUS_KIND));

        b.assert_zero(c.active.clone() * (c.active.clone() - one));

        // Authenticate all 5 witness-provided 16-byte inputs via NodeRangeAir.
        emit_node_range(b, c.active.clone(), &c.r_rand);
        emit_node_range(b, c.active.clone(), &c.pk_seed);
        emit_node_range(b, c.active.clone(), &c.pk_root);
        let msg_lo: [AB::VarMaybeExt; 8] = core::array::from_fn(|i| c.msg_digest[i].clone());
        let msg_hi: [AB::VarMaybeExt; 8] = core::array::from_fn(|i| c.msg_digest[8 + i].clone());
        emit_node_range(b, c.active.clone(), &msg_lo);
        emit_node_range(b, c.active.clone(), &msg_hi);

        // 1. H_msg(r_rand, pk_seed, pk_root, msg_digest) -> h_msg.
        H::emit_h_msg(
            b,
            c.active.clone(),
            &c.r_rand,
            &c.pk_seed,
            &c.pk_root,
            &c.msg_digest,
            &c.h_msg,
        );

        // 2. Dispatch h_msg[10..15] to SlhTreeDigestAir.
        {
            let mut t = Vec::with_capacity(30);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_SLH_TREE_DIGEST)));
            t.extend(c.pk_seed.iter().cloned());
            t.extend(c.pk_root.iter().cloned());
            t.extend(c.fors_pk.iter().cloned());
            for k in 10..15 {
                t.push(c.h_msg[k].clone());
            }
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.send(c.active.clone());
        }

        // 3. Dispatch h_msg[0..11] to SlhForsDigestAir.
        {
            let mut t = Vec::with_capacity(28);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_SLH_FORS_DIGEST)));
            t.extend(c.pk_seed.iter().cloned());
            t.extend(c.fors_pk.iter().cloned());
            for k in 0..11 {
                t.push(c.h_msg[k].clone());
            }
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.send(c.active.clone());
        }

        // 4. Verified batch entry `(pk_seed, pk_root, msg_digest)`.
        {
            let mut t = Vec::with_capacity(33);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_BATCH_ENTRY)));
            t.extend(c.pk_seed.iter().cloned());
            t.extend(c.pk_root.iter().cloned());
            t.extend(c.msg_digest.iter().cloned());
            let d = b.lookup_denominator(kind, t);
            b.retain_precomputed(d);
            b.send(c.active);
        }
    }
}

// ================================================================================================
// 2. SlhTreeDigestAir (52 columns, 1 row/sig)
// ================================================================================================

#[repr(C)]
#[derive(AlignedBorrow, Clone, Debug)]
pub struct SlhTreeDigestCols<T> {
    pub active: T,
    pub pk_seed: [T; NODE_LIMBS],
    pub pk_root: [T; NODE_LIMBS],
    pub fors_pk: [T; NODE_LIMBS],
    /// Unsplit bytes `b20, b21, b24, b28` + 2 XOR witnesses for `(b20, b21)` and `(b24, b28)`.
    pub b20: T,
    pub b21: T,
    pub b24: T,
    pub b28: T,
    pub pair_xors: [T; 2],
    /// `b22 = (b22_bits[0] + 2*b22_bits[1] + 4*b22_bits[2]) + 8*(b22_hi_lo4 + 16*b22_hi_top)`.
    pub b22_bits: [T; 3],
    pub b22_hi_lo4: T,
    pub b22_hi_top: T,
    /// `b23 = (b23_lo4 + 16*b23_bits[0] + 32*b23_bits[1]) + 64*(b23_bits[2] + 2*b23_bits[3])`.
    pub b23_lo4: T,
    pub b23_bits: [T; 4],
    /// `b25 = b25_lo1 + 2 * b25_hi7`.
    pub b25_lo1: T,
    pub b25_hi7: T,
    /// `b26 = b26_lo4 + 16 * b26_hi4`.
    pub b26_lo4: T,
    pub b26_hi4: T,
    /// `b27` (byte) and `b27_lo7 = b27 & 0x7f`.
    pub b27: T,
    pub b27_lo7: T,
    /// `b29 = (leaf0_bits[0] + 2*leaf0_bits[1] + 4*leaf0_bits[2]) + 8*(b29_lo4 + 16*b29_top)`.
    pub leaf0_bits: [T; 3],
    pub b29_lo4: T,
    pub b29_top: T,
}

pub const SLH_TREE_DIGEST_WIDTH: usize = core::mem::size_of::<SlhTreeDigestCols<u8>>();
const _: () = assert!(SLH_TREE_DIGEST_WIDTH == 52 && SLH_TREE_DIGEST_WIDTH <= 96);

#[derive(Clone, Copy, Debug, Default)]
pub struct SlhTreeDigestAir;

impl<F: Field> BaseAir<F> for SlhTreeDigestAir {
    fn width(&self) -> usize {
        SLH_TREE_DIGEST_WIDTH
    }
}

impl<F: Field> AirSchema<F> for SlhTreeDigestAir {
    fn identity(&self) -> ChipIdentity {
        pq_chip_identity(PQ_CHIP_SLH_TREE_DIGEST)
    }
    fn max_trace_log_height(&self) -> usize {
        16
    }
}

impl<AB: NativeAirBuilder> NativeAir<AB> for SlhTreeDigestAir
where
    AB::F: PrimeField32,
{
    fn width(&self) -> usize {
        SLH_TREE_DIGEST_WIDTH
    }
    fn num_public_values(&self) -> usize {
        0
    }
    fn required_max_beta_power(&self) -> usize {
        36
    }

    fn build(&self, b: &mut AB) {
        let local: &SlhTreeDigestCols<AB::VarMaybeExt> = b.main().borrow();
        let c = local.clone();
        let one = AB::one_maybe();
        let zero = AB::zero_maybe();
        let kind = AB::VarMaybeExt::from(AB::F::from_canonical_u32(PQ_BUS_KIND));
        let inactive = one.clone() - c.active.clone();

        b.assert_zero(c.active.clone() * (c.active.clone() - one.clone()));
        for bit in [
            &c.b22_bits[0],
            &c.b22_bits[1],
            &c.b22_bits[2],
            &c.b22_hi_top,
            &c.b23_bits[0],
            &c.b23_bits[1],
            &c.b23_bits[2],
            &c.b23_bits[3],
            &c.b25_lo1,
            &c.leaf0_bits[0],
            &c.leaf0_bits[1],
            &c.leaf0_bits[2],
            &c.b29_top,
        ] {
            b.assert_zero(bit.clone() * (bit.clone() - one.clone()));
            b.assert_zero(inactive.clone() * bit.clone());
        }

        // Byte / nibble / 7-bit range checks proving every reconstructed byte lies in [0..=255].
        emit_u8_pair_range(
            b,
            c.active.clone(),
            c.b20.clone(),
            c.b21.clone(),
            c.pair_xors[0].clone(),
        );
        emit_u8_pair_range(
            b,
            c.active.clone(),
            c.b24.clone(),
            c.b28.clone(),
            c.pair_xors[1].clone(),
        );
        emit_u4_range(b, c.active.clone(), c.b22_hi_lo4.clone());
        emit_u4_range(b, c.active.clone(), c.b23_lo4.clone());
        emit_u4_range(b, c.active.clone(), c.b26_lo4.clone());
        emit_u4_range(b, c.active.clone(), c.b26_hi4.clone());
        emit_u4_range(b, c.active.clone(), c.b29_lo4.clone());
        emit_u7_split(b, c.active.clone(), c.b25_hi7.clone(), c.b25_hi7.clone());
        emit_u7_split(b, c.active.clone(), c.b27.clone(), c.b27_lo7.clone());

        // Affine byte & chunk expressions.
        let b22_lo3 = c.b22_bits[0].clone()
            + c.b22_bits[1].clone() * AB::F::from_canonical_u32(2)
            + c.b22_bits[2].clone() * AB::F::from_canonical_u32(4);
        let b22_hi5 = c.b22_hi_lo4.clone() + c.b22_hi_top.clone() * AB::F::from_canonical_u32(16);
        let b22 = b22_lo3.clone() + b22_hi5.clone() * AB::F::from_canonical_u32(8);

        let b23_lo6 = c.b23_lo4.clone()
            + c.b23_bits[0].clone() * AB::F::from_canonical_u32(16)
            + c.b23_bits[1].clone() * AB::F::from_canonical_u32(32);
        let b23_hi2 = c.b23_bits[2].clone() + c.b23_bits[3].clone() * AB::F::from_canonical_u32(2);
        let b23 = b23_lo6.clone() + b23_hi2.clone() * AB::F::from_canonical_u32(64);

        let b25 = c.b25_lo1.clone() + c.b25_hi7.clone() * AB::F::from_canonical_u32(2);
        let b26 = c.b26_lo4.clone() + c.b26_hi4.clone() * AB::F::from_canonical_u32(16);

        let leaf0_hi3 = c.leaf0_bits[0].clone()
            + c.leaf0_bits[1].clone() * AB::F::from_canonical_u32(2)
            + c.leaf0_bits[2].clone() * AB::F::from_canonical_u32(4);
        let b29_hi5 = c.b29_lo4.clone() + c.b29_top.clone() * AB::F::from_canonical_u32(16);
        let b29 = leaf0_hi3.clone() + b29_hi5 * AB::F::from_canonical_u32(8);

        let h10 = c.b20.clone() + c.b21.clone() * AB::F::from_canonical_u32(256);
        let h11 = b22.clone() + b23.clone() * AB::F::from_canonical_u32(256);
        let h12 = c.b24.clone() + b25.clone() * AB::F::from_canonical_u32(256);
        let h13 = b26.clone() + c.b27.clone() * AB::F::from_canonical_u32(256);
        let h14 = c.b28.clone() + b29 * AB::F::from_canonical_u32(256);

        // 1. Receive SCHEMA_SLH_TREE_DIGEST from SlhSigAir.
        {
            let mut t = Vec::with_capacity(30);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_SLH_TREE_DIGEST)));
            t.extend(c.pk_seed.iter().cloned());
            t.extend(c.pk_root.iter().cloned());
            t.extend(c.fors_pk.iter().cloned());
            t.push(h10.clone());
            t.push(h11);
            t.push(h12);
            t.push(h13);
            t.push(h14);
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.recv(c.active.clone());
        }

        // FORS address context: [tree_l1, tree_l2, tree_l3, l4, l5].
        let tree_l1 = c.b21.clone() + b22 * AB::F::from_canonical_u32(256);
        let tree_l2 = b23 + c.b24.clone() * AB::F::from_canonical_u32(256);
        let tree_l3 = b25 + b26 * AB::F::from_canonical_u32(256);
        let l4 = c.b27_lo7.clone() + c.b28.clone() * AB::F::from_canonical_u32(256);
        let l5 = leaf0_hi3.clone();

        // 2. Send SCHEMA_SLH_FORS_CTX to SlhForsDigestAir.
        {
            let mut t = Vec::with_capacity(23);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_SLH_FORS_CTX)));
            t.extend(c.pk_seed.iter().cloned());
            t.extend(c.fors_pk.iter().cloned());
            t.push(h10);
            t.push(tree_l1.clone());
            t.push(tree_l2.clone());
            t.push(tree_l3.clone());
            t.push(l4.clone());
            t.push(l5.clone());
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.send(c.active.clone());
        }

        // 3. Start single-chunk T_14 stream for fors_pk in Blake3MultiLeafAir.
        {
            let mut t = Vec::with_capacity(29);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_MULTI_LEAF_START)));
            t.extend(c.pk_seed.iter().cloned());
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(
                (ADRS_DOMAIN | ADRS_FORS_ROOTS) as u32,
            )));
            t.push(tree_l1);
            t.push(tree_l2);
            t.push(tree_l3);
            t.push(l4);
            t.push(l5);
            t.push(zero.clone());
            t.push(zero.clone());
            t.extend(c.fors_pk.iter().cloned());
            t.push(zero.clone()); // chunk1 = 0
            t.push(zero.clone()); // two_chunk = 0
            t.push(zero.clone()); // start_leaf = 0
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_usize(FORS_LEAF_COUNT)));
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.send(c.active.clone());
        }

        // 4. Dispatch layer-0 Hypertree task with 5 x 11-bit chunks and 11-bit leaf0.
        let c0 = c.b21 + b22_lo3 * AB::F::from_canonical_u32(256);
        let c1 = b22_hi5 + b23_lo6 * AB::F::from_canonical_u32(32);
        let c2 = b23_hi2
            + c.b24 * AB::F::from_canonical_u32(4)
            + c.b25_lo1 * AB::F::from_canonical_u32(1024);
        let c3 = c.b25_hi7 + c.b26_lo4 * AB::F::from_canonical_u32(128);
        let c4 = c.b26_hi4 + c.b27_lo7 * AB::F::from_canonical_u32(16);
        let leaf0 = c.b28 + leaf0_hi3 * AB::F::from_canonical_u32(256);
        {
            let mut t = Vec::with_capacity(32);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_HT_LAYER)));
            t.extend(c.pk_seed.iter().cloned());
            t.extend(c.pk_root.iter().cloned());
            t.push(zero); // layer = 0
            t.push(c0);
            t.push(c1);
            t.push(c2);
            t.push(c3);
            t.push(c4);
            t.push(leaf0);
            t.extend(c.fors_pk.iter().cloned());
            let d = b.lookup_denominator(kind, t);
            b.retain_precomputed(d);
            b.send(c.active);
        }
    }
}

// ================================================================================================
// 3. SlhForsDigestAir (59 columns, 1 row/sig)
// ================================================================================================

#[repr(C)]
#[derive(AlignedBorrow, Clone, Debug)]
pub struct SlhForsDigestCols<T> {
    pub active: T,
    pub pk_seed: [T; NODE_LIMBS],
    pub fors_pk: [T; NODE_LIMBS],
    pub fors_ctx: [T; 5],
    /// Bytes `digest[3*p]` (`p = 0..7`).
    pub b_even: [T; 7],
    /// Bytes `digest[3*p + 2]` (`p = 0..7`).
    pub b_odd: [T; 7],
    pub pair_xors: [T; 7],
    /// Low and high nibbles of `digest[3*p + 1]` (`p = 0..7`).
    pub b1_lo4: [T; 7],
    pub b1_hi4: [T; 7],
    /// Byte 21 (`h_msg[10] >> 8`) range-checked so `h_msg[10]` matches `SlhSigAir` & `SlhTreeDigestAir`.
    pub b21_pad: T,
    pub b21_xor: T,
}

pub const SLH_FORS_DIGEST_WIDTH: usize = core::mem::size_of::<SlhForsDigestCols<u8>>();
const _: () = assert!(SLH_FORS_DIGEST_WIDTH == 59 && SLH_FORS_DIGEST_WIDTH <= 96);

#[derive(Clone, Copy, Debug, Default)]
pub struct SlhForsDigestAir;

impl<F: Field> BaseAir<F> for SlhForsDigestAir {
    fn width(&self) -> usize {
        SLH_FORS_DIGEST_WIDTH
    }
}

impl<F: Field> AirSchema<F> for SlhForsDigestAir {
    fn identity(&self) -> ChipIdentity {
        pq_chip_identity(PQ_CHIP_SLH_FORS_DIGEST)
    }
    fn max_trace_log_height(&self) -> usize {
        16
    }
}

impl<AB: NativeAirBuilder> NativeAir<AB> for SlhForsDigestAir
where
    AB::F: PrimeField32,
{
    fn width(&self) -> usize {
        SLH_FORS_DIGEST_WIDTH
    }
    fn num_public_values(&self) -> usize {
        0
    }
    fn required_max_beta_power(&self) -> usize {
        32
    }

    fn build(&self, b: &mut AB) {
        let local: &SlhForsDigestCols<AB::VarMaybeExt> = b.main().borrow();
        let c = local.clone();
        let one = AB::one_maybe();
        let zero = AB::zero_maybe();
        let kind = AB::VarMaybeExt::from(AB::F::from_canonical_u32(PQ_BUS_KIND));

        b.assert_zero(c.active.clone() * (c.active.clone() - one));
        for p in 0..7 {
            emit_u8_pair_range(
                b,
                c.active.clone(),
                c.b_even[p].clone(),
                c.b_odd[p].clone(),
                c.pair_xors[p].clone(),
            );
            emit_u4_range(b, c.active.clone(), c.b1_lo4[p].clone());
            emit_u4_range(b, c.active.clone(), c.b1_hi4[p].clone());
        }
        emit_u8_pair_range(b, c.active.clone(), c.b21_pad.clone(), zero, c.b21_xor.clone());

        // Reconstruct bytes 0..22 and limbs h_msg[0..11].
        let mut bytes22: Vec<AB::VarMaybeExt> = Vec::with_capacity(22);
        for p in 0..7 {
            bytes22.push(c.b_even[p].clone());
            bytes22.push(c.b1_lo4[p].clone() + c.b1_hi4[p].clone() * AB::F::from_canonical_u32(16));
            bytes22.push(c.b_odd[p].clone());
        }
        bytes22.push(c.b21_pad.clone());
        let h_limbs: [AB::VarMaybeExt; 11] = core::array::from_fn(|k| {
            bytes22[2 * k].clone() + bytes22[2 * k + 1].clone() * AB::F::from_canonical_u32(256)
        });

        // 1. Receive SCHEMA_SLH_FORS_DIGEST from SlhSigAir.
        {
            let mut t = Vec::with_capacity(28);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_SLH_FORS_DIGEST)));
            t.extend(c.pk_seed.iter().cloned());
            t.extend(c.fors_pk.iter().cloned());
            t.extend(h_limbs.iter().cloned());
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.recv(c.active.clone());
        }

        // 2. Receive SCHEMA_SLH_FORS_CTX from SlhTreeDigestAir.
        {
            let mut t = Vec::with_capacity(23);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_SLH_FORS_CTX)));
            t.extend(c.pk_seed.iter().cloned());
            t.extend(c.fors_pk.iter().cloned());
            t.push(h_limbs[10].clone());
            t.extend(c.fors_ctx.iter().cloned());
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.recv(c.active.clone());
        }

        // 3. Dispatch 14 x SCHEMA_FORS_TASK to ForsLeafAir.
        for p in 0..7 {
            let idx0 = c.b_even[p].clone() * AB::F::from_canonical_u32(16) + c.b1_hi4[p].clone();
            let idx1 = c.b1_lo4[p].clone() * AB::F::from_canonical_u32(256) + c.b_odd[p].clone();
            for (tree_num, fors_idx) in [(2 * p, idx0), (2 * p + 1, idx1)] {
                let mut t = Vec::with_capacity(24);
                t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_FORS_TASK)));
                t.extend(c.pk_seed.iter().cloned());
                t.extend(c.fors_ctx.iter().cloned());
                t.extend(c.fors_pk.iter().cloned());
                t.push(AB::VarMaybeExt::from(AB::F::from_canonical_usize(tree_num)));
                t.push(fors_idx);
                let d = b.lookup_denominator(kind.clone(), t);
                b.retain_precomputed(d);
                b.send(c.active.clone());
            }
        }
    }
}

// ================================================================================================
// 4. ForsLeafAir<H> (58 columns, 14 rows/sig)
// ================================================================================================

#[repr(C)]
#[derive(AlignedBorrow, Clone, Debug)]
pub struct ForsLeafCols<T> {
    pub active: T,
    pub pk_seed: [T; NODE_LIMBS],
    pub fors_ctx: [T; 5],
    pub fors_pk: [T; NODE_LIMBS],
    pub tree_num: T,
    pub fors_idx_lo: T,
    pub fors_idx_hi: T,
    pub idx_xor: T,
    pub sk_val: [T; NODE_LIMBS],
    pub leaf_node: [T; NODE_LIMBS],
    pub out_hi: [T; NODE_LIMBS],
    pub tree_root: [T; NODE_LIMBS],
}

pub const FORS_LEAF_WIDTH: usize = core::mem::size_of::<ForsLeafCols<u8>>();
const _: () = assert!(FORS_LEAF_WIDTH == 58 && FORS_LEAF_WIDTH <= 96);

#[derive(Clone, Copy, Debug, Default)]
pub struct ForsLeafAir<H: PqHashCircuit> {
    _hash: PhantomData<H>,
}

impl<F: Field, H: PqHashCircuit> BaseAir<F> for ForsLeafAir<H> {
    fn width(&self) -> usize {
        FORS_LEAF_WIDTH
    }
}

impl<F: Field, H: PqHashCircuit> AirSchema<F> for ForsLeafAir<H> {
    fn identity(&self) -> ChipIdentity {
        pq_chip_identity(PQ_CHIP_FORS_LEAF)
    }
    fn max_trace_log_height(&self) -> usize {
        19
    }
}

impl<AB: NativeAirBuilder, H: PqHashCircuit> NativeAir<AB> for ForsLeafAir<H>
where
    AB::F: PrimeField32,
{
    fn width(&self) -> usize {
        FORS_LEAF_WIDTH
    }
    fn num_public_values(&self) -> usize {
        0
    }
    fn required_max_beta_power(&self) -> usize {
        H::HASH_MAX_BETA_POWER.max(42)
    }

    fn build(&self, b: &mut AB) {
        let local: &ForsLeafCols<AB::VarMaybeExt> = b.main().borrow();
        let c = local.clone();
        let one = AB::one_maybe();
        let zero = AB::zero_maybe();
        let kind = AB::VarMaybeExt::from(AB::F::from_canonical_u32(PQ_BUS_KIND));

        b.assert_zero(c.active.clone() * (c.active.clone() - one));
        emit_u8_pair_range(
            b,
            c.active.clone(),
            c.fors_idx_lo.clone(),
            c.fors_idx_hi.clone(),
            c.idx_xor.clone(),
        );
        emit_u4_range(b, c.active.clone(), c.fors_idx_hi.clone());
        emit_node_range(b, c.active.clone(), &c.sk_val);

        let fors_idx =
            c.fors_idx_lo.clone() + c.fors_idx_hi.clone() * AB::F::from_canonical_u32(256);

        // 1. Receive SCHEMA_FORS_TASK from SlhForsDigestAir.
        {
            let mut t = Vec::with_capacity(24);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_FORS_TASK)));
            t.extend(c.pk_seed.iter().cloned());
            t.extend(c.fors_ctx.iter().cloned());
            t.extend(c.fors_pk.iter().cloned());
            t.push(c.tree_num.clone());
            t.push(fors_idx);
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.recv(c.active.clone());
        }

        // 2. Hash FORS secret key `sk_val` -> `leaf_node` at `(height = 0, gidx)`.
        let gidx_b0 = c.fors_idx_lo;
        let gidx_b1 = c.fors_idx_hi + c.tree_num.clone() * AB::F::from_canonical_u32(16);
        let adrs_leaf: [AB::VarMaybeExt; 8] = [
            AB::VarMaybeExt::from(AB::F::from_canonical_u32((ADRS_DOMAIN | ADRS_FORS_TREE) as u32)),
            c.fors_ctx[0].clone(),
            c.fors_ctx[1].clone(),
            c.fors_ctx[2].clone(),
            c.fors_ctx[3].clone(),
            c.fors_ctx[4].clone(),
            gidx_b0.clone() * AB::F::from_canonical_u32(256),
            gidx_b1.clone(),
        ];
        H::emit_f(b, c.active.clone(), &c.pk_seed, &adrs_leaf, &c.sk_val, &c.leaf_node, &c.out_hi);

        // 3. Verify FORS authentication path (height 0 -> SLH_A = 12, end_idx = tree_num).
        {
            let mut t = Vec::with_capacity(39);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_MERKLE_VERIFY)));
            t.extend(c.pk_seed.iter().cloned());
            t.push(zero.clone()); // layer = 0
            t.extend(c.fors_ctx.iter().cloned());
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(ADRS_FORS_TREE as u32)));
            t.push(zero.clone()); // start_h = 0
            t.push(gidx_b0);
            t.push(gidx_b1);
            t.push(zero.clone());
            t.extend(c.leaf_node.iter().cloned());
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_usize(SLH_A)));
            t.push(c.tree_num.clone());
            t.push(zero.clone());
            t.push(zero);
            t.extend(c.tree_root.iter().cloned());
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.send(c.active.clone());
        }

        // 4. Send `tree_root` as slot `tree_num` of the `T_14` stream for `fors_pk`.
        {
            let mut t = Vec::with_capacity(26);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_MULTI_LEAF)));
            t.extend(c.pk_seed.iter().cloned());
            t.extend(c.fors_pk.iter().cloned());
            t.push(c.tree_num);
            t.extend(c.tree_root.iter().cloned());
            let d = b.lookup_denominator(kind, t);
            b.retain_precomputed(d);
            b.send(c.active);
        }
    }
}

// ================================================================================================
// 5. HtLayerAir<H> (84 columns, 6 rows/sig)
// ================================================================================================

#[repr(C)]
#[derive(AlignedBorrow, Clone, Debug)]
pub struct HtLayerCols<T> {
    pub active: T,
    pub is_top: T,
    pub layer: T,
    pub pk_seed: [T; NODE_LIMBS],
    pub pk_root: [T; NODE_LIMBS],
    pub cur_node: [T; NODE_LIMBS],
    pub wots_pk: [T; NODE_LIMBS],
    pub next_root: [T; NODE_LIMBS],
    pub ht_msg: [T; DIGEST_LIMBS],
    pub sum0: T,
    pub sum1: T,
    // 5 x 11-bit remaining tree chunks `r[0..5]` stored directly as bit-splits for Adrs16:
    pub r0_lo8: T,
    pub r0_hi3: T,
    pub r1_lo4: T,
    pub r1_b4: T,
    pub r1_hi6: T,
    pub r2_b0: T,
    pub r2_b1: T,
    pub r2_mid8: T,
    pub r2_hi1: T,
    pub r3_lo7: T,
    pub r3_hi4: T,
    pub r4_lo4: T,
    pub r4_hi7: T,
    // Current 11-bit leaf index `kp`:
    pub kp_lo8: T,
    pub kp_hi3: T,
    // 4-byte layer grinding counter `ctr`:
    pub ctr_b: [T; 4],
    // XOR witnesses for `(r0_lo8, kp_lo8)`, `(r2_mid8, ctr_b[0])`, `(ctr_b[1], ctr_b[2])`, `(ctr_b[3], 0)`:
    pub byte_xors: [T; 4],
}

pub const HT_LAYER_WIDTH: usize = core::mem::size_of::<HtLayerCols<u8>>();
const _: () = assert!(HT_LAYER_WIDTH == 84 && HT_LAYER_WIDTH <= 96);

#[derive(Clone, Copy, Debug, Default)]
pub struct HtLayerAir<H: PqHashCircuit> {
    _hash: PhantomData<H>,
}

impl<F: Field, H: PqHashCircuit> BaseAir<F> for HtLayerAir<H> {
    fn width(&self) -> usize {
        HT_LAYER_WIDTH
    }
}

impl<F: Field, H: PqHashCircuit> AirSchema<F> for HtLayerAir<H> {
    fn identity(&self) -> ChipIdentity {
        pq_chip_identity(PQ_CHIP_HT_LAYER)
    }
    fn max_trace_log_height(&self) -> usize {
        18
    }
}

impl<AB: NativeAirBuilder, H: PqHashCircuit> NativeAir<AB> for HtLayerAir<H>
where
    AB::F: PrimeField32,
{
    fn width(&self) -> usize {
        HT_LAYER_WIDTH
    }
    fn num_public_values(&self) -> usize {
        0
    }
    fn required_max_beta_power(&self) -> usize {
        H::HASH_MAX_BETA_POWER.max(42)
    }

    fn build(&self, b: &mut AB) {
        let local: &HtLayerCols<AB::VarMaybeExt> = b.main().borrow();
        let c = local.clone();
        let one = AB::one_maybe();
        let zero = AB::zero_maybe();
        let kind = AB::VarMaybeExt::from(AB::F::from_canonical_u32(PQ_BUS_KIND));
        let inactive = one.clone() - c.active.clone();

        b.assert_zero(c.active.clone() * (c.active.clone() - one.clone()));
        for bit in [&c.is_top, &c.r1_b4, &c.r2_b0, &c.r2_b1, &c.r2_hi1] {
            b.assert_zero(bit.clone() * (bit.clone() - one.clone()));
            b.assert_zero(inactive.clone() * bit.clone());
        }

        // Byte / nibble / 7-bit range checks guaranteeing canonical splits.
        emit_u8_pair_range(
            b,
            c.active.clone(),
            c.r0_lo8.clone(),
            c.kp_lo8.clone(),
            c.byte_xors[0].clone(),
        );
        emit_u8_pair_range(
            b,
            c.active.clone(),
            c.r2_mid8.clone(),
            c.ctr_b[0].clone(),
            c.byte_xors[1].clone(),
        );
        emit_u8_pair_range(
            b,
            c.active.clone(),
            c.ctr_b[1].clone(),
            c.ctr_b[2].clone(),
            c.byte_xors[2].clone(),
        );
        emit_u8_pair_range(
            b,
            c.active.clone(),
            c.ctr_b[3].clone(),
            zero.clone(),
            c.byte_xors[3].clone(),
        );

        emit_u4_range(b, c.active.clone(), c.r0_hi3.clone());
        emit_u4_range(b, c.active.clone(), c.r1_lo4.clone());
        emit_u4_range(b, c.active.clone(), c.r3_hi4.clone());
        emit_u4_range(b, c.active.clone(), c.r4_lo4.clone());
        emit_u4_range(b, c.active.clone(), c.kp_hi3.clone());

        emit_u7_split(b, c.active.clone(), c.r1_hi6.clone(), c.r1_hi6.clone());
        emit_u7_split(b, c.active.clone(), c.r3_lo7.clone(), c.r3_lo7.clone());
        emit_u7_split(b, c.active.clone(), c.r4_hi7.clone(), c.r4_hi7.clone());

        // Affine reconstructions of `r[0..5]`, `cur_leaf`, `tree_l1..3`, `tb6`, `l4/l5`, `ctr`.
        let r0 = c.r0_lo8.clone() + c.r0_hi3.clone() * AB::F::from_canonical_u32(256);
        let r1_lo5 = c.r1_lo4.clone() + c.r1_b4.clone() * AB::F::from_canonical_u32(16);
        let r1 = r1_lo5.clone() + c.r1_hi6.clone() * AB::F::from_canonical_u32(32);
        let r2_lo2 = c.r2_b0.clone() + c.r2_b1.clone() * AB::F::from_canonical_u32(2);
        let r2 = r2_lo2.clone()
            + c.r2_mid8.clone() * AB::F::from_canonical_u32(4)
            + c.r2_hi1.clone() * AB::F::from_canonical_u32(1024);
        let r3 = c.r3_lo7.clone() + c.r3_hi4.clone() * AB::F::from_canonical_u32(128);
        let r4 = c.r4_lo4.clone() + c.r4_hi7.clone() * AB::F::from_canonical_u32(16);
        let cur_leaf = c.kp_lo8.clone() + c.kp_hi3.clone() * AB::F::from_canonical_u32(256);

        let tree_l1 = r0.clone() + r1_lo5 * AB::F::from_canonical_u32(2048);
        let tree_l2 = c.r1_hi6
            + r2_lo2 * AB::F::from_canonical_u32(64)
            + c.r2_mid8 * AB::F::from_canonical_u32(256);
        let tree_l3 = c.r2_hi1
            + c.r3_lo7 * AB::F::from_canonical_u32(2)
            + c.r3_hi4 * AB::F::from_canonical_u32(256)
            + c.r4_lo4 * AB::F::from_canonical_u32(4096);
        let tb6 = c.r4_hi7;

        let l4_wots = tb6.clone() + c.kp_lo8.clone() * AB::F::from_canonical_u32(256);
        let l5_wots = c.kp_hi3.clone();
        let ctr_lo = c.ctr_b[0].clone() + c.ctr_b[1].clone() * AB::F::from_canonical_u32(256);
        let ctr_hi = c.ctr_b[2].clone() + c.ctr_b[3].clone() * AB::F::from_canonical_u32(256);

        // 1. Receive SCHEMA_HT_LAYER for this layer.
        {
            let mut t = Vec::with_capacity(32);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_HT_LAYER)));
            t.extend(c.pk_seed.iter().cloned());
            t.extend(c.pk_root.iter().cloned());
            t.push(c.layer.clone());
            t.push(r0.clone());
            t.push(r1.clone());
            t.push(r2.clone());
            t.push(r3.clone());
            t.push(r4.clone());
            t.push(cur_leaf);
            t.extend(c.cur_node.iter().cloned());
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.recv(c.active.clone());
        }

        // 2. H_ht_msg(pk_seed, Adrs16::ht_msg(layer, tree_l, kp), cur_node, ctr) -> ht_msg.
        let adrs_ht_msg: [AB::VarMaybeExt; 8] = [
            AB::VarMaybeExt::from(AB::F::from_canonical_u32((ADRS_DOMAIN | ADRS_HT_MSG) as u32))
                + c.layer.clone() * AB::F::from_canonical_u32(256),
            tree_l1.clone(),
            tree_l2.clone(),
            tree_l3.clone(),
            l4_wots.clone(),
            l5_wots.clone(),
            zero.clone(),
            zero.clone(),
        ];
        H::emit_ht_msg(
            b,
            c.active.clone(),
            &c.pk_seed,
            &adrs_ht_msg,
            &c.cur_node,
            ctr_lo,
            ctr_hi,
            &c.ht_msg,
        );

        // 3. Dispatch 3 x SCHEMA_WOTS_THIRD summing to WOTS_TARGET_STEPS = 73.
        let sum2 = c.active.clone() * AB::F::from_canonical_usize(WOTS_TARGET_STEPS)
            - c.sum0.clone()
            - c.sum1.clone();
        for (third_id, part_sum) in [c.sum0, c.sum1, sum2].into_iter().enumerate() {
            let mut t = Vec::with_capacity(28);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_WOTS_THIRD)));
            t.extend(c.pk_seed.iter().cloned());
            t.push(c.layer.clone());
            t.push(tree_l1.clone());
            t.push(tree_l2.clone());
            t.push(tree_l3.clone());
            t.push(l4_wots.clone());
            t.push(l5_wots.clone());
            t.extend(c.wots_pk.iter().cloned());
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_usize(third_id)));
            t.push(c.ht_msg[3 * third_id].clone());
            t.push(c.ht_msg[3 * third_id + 1].clone());
            t.push(c.ht_msg[3 * third_id + 2].clone());
            t.push(part_sum);
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.send(c.active.clone());
        }

        // 4. Anchor T_71 stream for `wots_pk`.
        {
            let mut t = Vec::with_capacity(25);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_MULTI_LEAF_SUMMARY)));
            t.extend(c.pk_seed.iter().cloned());
            t.push(
                AB::VarMaybeExt::from(AB::F::from_canonical_u32(
                    (ADRS_DOMAIN | ADRS_WOTS_PK) as u32,
                )) + c.layer.clone() * AB::F::from_canonical_u32(256),
            );
            t.push(tree_l1.clone());
            t.push(tree_l2.clone());
            t.push(tree_l3.clone());
            t.push(l4_wots);
            t.push(l5_wots);
            t.push(zero.clone());
            t.push(zero.clone());
            t.extend(c.wots_pk.iter().cloned());
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.send(c.active.clone());
        }

        // 5. Verify subtree Merkle path (`ADRS_TREE` has `kp = 0`, so `l4 = tb6, l5 = 0`).
        {
            let mut t = Vec::with_capacity(39);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_MERKLE_VERIFY)));
            t.extend(c.pk_seed.iter().cloned());
            t.push(c.layer.clone());
            t.push(tree_l1);
            t.push(tree_l2);
            t.push(tree_l3);
            t.push(tb6);
            t.push(zero.clone()); // l5 = 0 for ADRS_TREE
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(ADRS_TREE as u32)));
            t.push(zero.clone()); // start_h = 0
            t.push(c.kp_lo8);
            t.push(c.kp_hi3);
            t.push(zero.clone());
            t.extend(c.wots_pk.iter().cloned());
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_usize(SLH_HP)));
            t.push(zero.clone());
            t.push(zero.clone());
            t.push(zero.clone());
            t.extend(c.next_root.iter().cloned());
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.send(c.active.clone());
        }

        // 6. Top layer (`layer == 5`) checks `r[0..5] == 0` and `next_root == pk_root`;
        //    lower layers shift `[r1, r2, r3, r4, 0]` and pass `next_leaf = r0`.
        b.when(c.is_top.clone()).assert_eq(c.layer.clone(), AB::F::from_canonical_usize(SLH_D - 1));
        b.when(c.is_top.clone()).assert_zero(r0.clone());
        b.when(c.is_top.clone()).assert_zero(r1.clone());
        b.when(c.is_top.clone()).assert_zero(r2.clone());
        b.when(c.is_top.clone()).assert_zero(r3.clone());
        b.when(c.is_top.clone()).assert_zero(r4.clone());
        for i in 0..NODE_LIMBS {
            b.when(c.is_top.clone()).assert_eq(c.next_root[i].clone(), c.pk_root[i].clone());
        }

        {
            let mut t = Vec::with_capacity(32);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_HT_LAYER)));
            t.extend(c.pk_seed.iter().cloned());
            t.extend(c.pk_root.iter().cloned());
            t.push(c.layer + one);
            t.push(r1);
            t.push(r2);
            t.push(r3);
            t.push(r4);
            t.push(zero);
            t.push(r0);
            t.extend(c.next_root.iter().cloned());
            let d = b.lookup_denominator(kind, t);
            b.retain_precomputed(d);
            b.send(c.active - c.is_top);
        }
    }
}
