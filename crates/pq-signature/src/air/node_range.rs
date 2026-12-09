//! `NodeRangeAir` (25 columns, 1 leaf group): authenticates every witness-provided 16-byte node
//! as canonical `8 x u16` limbs (`< 65536`), which is the input-limb contract of
//! `blake3-air::CompressionAir` (and of every bit-absorbing backend such as Keccak).
//!
//! Each row receives one `SCHEMA_NODE_U16(limbs[8])` tuple whose limbs are affine in the row
//! (`limbs[k] = bytes[2k] + 256 * bytes[2k + 1]`), and range-checks the 16 bytes with 8
//! `XorByteTableAir` projection-0 lookups. Senders (`pk_seed`, `pk_root`, `r_rand`, `msg_digest`,
//! `sig_node`, `sibling`, `sk_val`) pay one 9-field lookup each; the byte columns live only here.

use core::borrow::Borrow;
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field, PrimeField32};
use protocol::chip::ChipIdentity;
use prover_core::ir::air::{AirSchema, NativeAir, NativeAirBuilder};

use crate::{
    air::{pq_chip_identity, PQ_BUS_KIND, PQ_CHIP_NODE_RANGE, SCHEMA_NODE_U16},
    hash::blake3::emit_u8_pair_range,
};

#[repr(C)]
#[derive(AlignedBorrow, Clone, Debug)]
pub struct NodeRangeCols<T> {
    pub active: T,
    pub bytes: [T; 16],
    pub xors: [T; 8],
}

pub const NODE_RANGE_WIDTH: usize = core::mem::size_of::<NodeRangeCols<u8>>();
const _: () = assert!(NODE_RANGE_WIDTH == 25);

#[derive(Clone, Copy, Debug, Default)]
pub struct NodeRangeAir;

impl<F: Field> BaseAir<F> for NodeRangeAir {
    fn width(&self) -> usize {
        NODE_RANGE_WIDTH
    }
}

impl<F: Field> AirSchema<F> for NodeRangeAir {
    fn identity(&self) -> ChipIdentity {
        pq_chip_identity(PQ_CHIP_NODE_RANGE)
    }
    fn max_trace_log_height(&self) -> usize {
        22
    }
}

impl<AB: NativeAirBuilder> NativeAir<AB> for NodeRangeAir
where
    AB::F: PrimeField32,
{
    fn width(&self) -> usize {
        NODE_RANGE_WIDTH
    }
    fn num_public_values(&self) -> usize {
        0
    }
    fn required_max_beta_power(&self) -> usize {
        12
    }

    fn build(&self, b: &mut AB) {
        let local: &NodeRangeCols<AB::VarMaybeExt> = b.main().borrow();
        let c = local.clone();
        let one = AB::one_maybe();
        let kind = AB::VarMaybeExt::from(AB::F::from_canonical_u32(PQ_BUS_KIND));

        b.assert_zero(c.active.clone() * (c.active.clone() - one.clone()));
        for k in 0..8 {
            emit_u8_pair_range(
                b,
                c.active.clone(),
                c.bytes[2 * k].clone(),
                c.bytes[2 * k + 1].clone(),
                c.xors[k].clone(),
            );
        }
        // Receive the node limbs; the affine byte reconstruction binds the sender's limbs.
        let mut tuple = Vec::with_capacity(9);
        tuple.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_NODE_U16)));
        for k in 0..8 {
            tuple.push(
                c.bytes[2 * k].clone()
                    + c.bytes[2 * k + 1].clone() * AB::F::from_canonical_u32(256),
            );
        }
        let d = b.lookup_denominator(kind, tuple);
        b.retain_precomputed(d);
        b.recv(c.active);
    }
}

/// Emit a `SCHEMA_NODE_U16(limbs[8])` send for one witness-provided node.
pub fn emit_node_range<AB: NativeAirBuilder>(
    b: &mut AB,
    active: AB::VarMaybeExt,
    limbs: &[AB::VarMaybeExt; 8],
) {
    let mut tuple = Vec::with_capacity(9);
    tuple.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_NODE_U16)));
    tuple.extend(limbs.iter().cloned());
    let d =
        b.lookup_denominator(AB::VarMaybeExt::from(AB::F::from_canonical_u32(PQ_BUS_KIND)), tuple);
    b.retain_precomputed(d);
    b.send(active);
}
