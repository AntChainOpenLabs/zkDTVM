//! `XmssSigAir<H>` (1 row per XMSS-128 signature, 72 columns, `<= 96`): verifies `H_msg`,
//! dispatches three `SCHEMA_WOTS_THIRD` tuples summing to `WOTS_TARGET_STEPS = 73`, anchors the
//! `T_71` stream by `out_pk`, dispatches `SCHEMA_MERKLE_VERIFY`, and emits `SCHEMA_BATCH_ENTRY`.
//!
//! `CommonMessage` binding is owned exclusively by `BatchAggAir` via `SCHEMA_BATCH_ENTRY`, so
//! `XmssSigAir` carries zero public values and a single chip identity across Direct and Recursive.

use core::{borrow::Borrow, marker::PhantomData};
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field, PrimeField32};
use protocol::chip::ChipIdentity;
use prover_core::ir::air::{AirSchema, NativeAir, NativeAirBuilder};

use crate::{
    air::{
        node_range::emit_node_range, pq_chip_identity, PQ_BUS_KIND, PQ_CHIP_XMSS_SIG,
        SCHEMA_BATCH_ENTRY, SCHEMA_MERKLE_VERIFY, SCHEMA_MULTI_LEAF_SUMMARY, SCHEMA_WOTS_THIRD,
    },
    hash::{blake3::emit_u8_pair_range, PqHashCircuit},
    spec::{ADRS_DOMAIN, ADRS_TREE, ADRS_WOTS_PK, DIGEST_LIMBS, NODE_LIMBS, WOTS_TARGET_STEPS},
};

#[repr(C)]
#[derive(AlignedBorrow, Clone, Debug)]
pub struct XmssSigCols<T> {
    pub active: T,
    pub r_rand: [T; NODE_LIMBS],
    pub pk_seed: [T; NODE_LIMBS],
    pub pk_root: [T; NODE_LIMBS],
    pub msg_digest: [T; DIGEST_LIMBS],
    /// Full 32-byte `H_msg` output; limbs `0..9` are split into three thirds.
    pub h_msg: [T; DIGEST_LIMBS],
    /// Little-endian bytes of `leaf_idx` (24-bit key-pair address).
    pub kp: [T; 3],
    pub kp_xors: [T; 2],
    /// Recovered WOTS+C public key (`T_71` of the chain tips) and Merkle leaf.
    pub out_pk: [T; NODE_LIMBS],
    /// Partial WOTS+C step sums of thirds 0 and 1 (`sum2 = 73 * active - sum0 - sum1`).
    pub sum0: T,
    pub sum1: T,
}

pub const XMSS_SIG_WIDTH: usize = core::mem::size_of::<XmssSigCols<u8>>();
const _: () = assert!(XMSS_SIG_WIDTH == 72 && XMSS_SIG_WIDTH <= 96);

#[derive(Clone, Copy, Debug)]
pub struct XmssSigAir<H: PqHashCircuit> {
    pub height: u8,
    _hash: PhantomData<H>,
}

impl<H: PqHashCircuit> XmssSigAir<H> {
    pub const fn new(height: u8) -> Self {
        Self { height, _hash: PhantomData }
    }
}

impl<F: Field, H: PqHashCircuit> BaseAir<F> for XmssSigAir<H> {
    fn width(&self) -> usize {
        XMSS_SIG_WIDTH
    }
}

impl<F: Field, H: PqHashCircuit> AirSchema<F> for XmssSigAir<H> {
    fn identity(&self) -> ChipIdentity {
        pq_chip_identity(PQ_CHIP_XMSS_SIG)
    }
    fn max_trace_log_height(&self) -> usize {
        16
    }
}

impl<AB: NativeAirBuilder, H: PqHashCircuit> NativeAir<AB> for XmssSigAir<H>
where
    AB::F: PrimeField32,
{
    fn width(&self) -> usize {
        XMSS_SIG_WIDTH
    }
    fn num_public_values(&self) -> usize {
        0
    }
    fn required_max_beta_power(&self) -> usize {
        H::HASH_MAX_BETA_POWER.max(42)
    }

    fn build(&self, b: &mut AB) {
        let local: &XmssSigCols<AB::VarMaybeExt> = b.main().borrow();
        let c = local.clone();
        let one = AB::one_maybe();
        let zero = AB::zero_maybe();
        let kind = AB::VarMaybeExt::from(AB::F::from_canonical_u32(PQ_BUS_KIND));

        b.assert_zero(c.active.clone() * (c.active.clone() - one));
        emit_u8_pair_range(
            b,
            c.active.clone(),
            c.kp[0].clone(),
            c.kp[1].clone(),
            c.kp_xors[0].clone(),
        );
        emit_u8_pair_range(
            b,
            c.active.clone(),
            c.kp[2].clone(),
            zero.clone(),
            c.kp_xors[1].clone(),
        );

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

        // WOTS+C address context (`layer = 0, tree = 0`): limbs 4..5 carry `kp`.
        let l4 = c.kp[0].clone() * AB::F::from_canonical_u32(256);
        let l5 = c.kp[1].clone() + c.kp[2].clone() * AB::F::from_canonical_u32(256);

        // 2. Dispatch three WOTS+C digest thirds whose step sums total WOTS_TARGET_STEPS = 73.
        let sum2 = c.active.clone() * AB::F::from_canonical_usize(WOTS_TARGET_STEPS)
            - c.sum0.clone()
            - c.sum1.clone();
        let part_sums = [c.sum0.clone(), c.sum1.clone(), sum2];
        for (third_id, part_sum) in part_sums.into_iter().enumerate() {
            let mut t = Vec::with_capacity(28);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_WOTS_THIRD)));
            t.extend(c.pk_seed.iter().cloned());
            for _ in 0..4 {
                t.push(zero.clone());
            }
            t.push(l4.clone());
            t.push(l5.clone());
            t.extend(c.out_pk.iter().cloned());
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_usize(third_id)));
            t.push(c.h_msg[3 * third_id].clone());
            t.push(c.h_msg[3 * third_id + 1].clone());
            t.push(c.h_msg[3 * third_id + 2].clone());
            t.push(part_sum);
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.send(c.active.clone());
        }

        // 3. Anchor T_71 stream by (pk_seed, Adrs16::wots_pk(0, 0, kp), out_pk).
        {
            let mut t = Vec::with_capacity(25);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_MULTI_LEAF_SUMMARY)));
            t.extend(c.pk_seed.iter().cloned());
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(
                (ADRS_DOMAIN | ADRS_WOTS_PK) as u32,
            )));
            for _ in 1..4 {
                t.push(zero.clone());
            }
            t.push(l4);
            t.push(l5);
            t.push(zero.clone());
            t.push(zero.clone());
            t.extend(c.out_pk.iter().cloned());
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.send(c.active.clone());
        }

        // 4. Merkle verification request: `out_pk` at height 0 must climb to `pk_root` at `self.height`.
        {
            let mut t = Vec::with_capacity(39);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_MERKLE_VERIFY)));
            t.extend(c.pk_seed.iter().cloned());
            for _ in 0..6 {
                t.push(zero.clone()); // ctx = [0; 6] for XMSS ADRS_TREE
            }
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(ADRS_TREE as u32)));
            t.push(zero.clone()); // start_h = 0
            t.extend(c.kp.iter().cloned());
            t.extend(c.out_pk.iter().cloned());
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u8(self.height)));
            t.push(zero.clone());
            t.push(zero.clone());
            t.push(zero);
            t.extend(c.pk_root.iter().cloned());
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.send(c.active.clone());
        }

        // 5. Verified batch entry `(pk_seed, pk_root, msg_digest)`.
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
