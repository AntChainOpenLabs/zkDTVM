//! Merkle routing, byte certification and complete BLAKE compression requests.
use crate::{
    chips::{
        interaction_full_air::RecursionNativeAirBus,
        interaction_registry::{
            BLAKE_MERKLE_ENDPOINT_SCHEMA, BLAKE_MERKLE_INPUT_CHAIN_SCHEMA,
            BLAKE_MERKLE_RESET_SCHEMA, MERKLE_INJECT_LEVEL_SCHEMA, MERKLE_LEAF_ROUTE_SCHEMA,
            MERKLE_ROOT_SHAPE_SCHEMA,
        },
        transcript::{
            blake3::BLAKE_BUSES,
            merkle_path::{
                bus::{MerkleCommitmentRootBus, MerkleDigestChainBus, MerkleLeafBlockBus},
                columns::*,
                trace::MerklePathTraceGenerator,
            },
        },
        RecursionAirRows,
    },
    dsl::system::RecursionRecord,
    seal::config::F,
};
use ::protocol::chip::{ChipIdentity, StaticChip};
use blake3_air::{
    blake3::chunk,
    canonical::{eval_canonical_bytes, precompute_canonical_bytes},
};
use core::borrow::Borrow;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field};
use p3_matrix::Matrix;
use prover_core::{
    engine::trace::CompressedMatrix,
    ir::air::{AirSchema, NativeAir, NativeAirBuilder, RowColumn},
};

#[derive(Debug, Clone, Copy, Default)]
pub struct MerklePathAir;
impl BaseAir<F> for MerklePathAir {
    fn width(&self) -> usize {
        NUM_MERKLE_PATH_COLS
    }
}
fn c<AB: NativeAirBuilder>(v: usize) -> AB::VarMaybeExt {
    AB::VarMaybeExt::from(AB::F::from_canonical_usize(v))
}
impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for MerklePathAir {
    fn width(&self) -> usize {
        NUM_MERKLE_PATH_COLS
    }
    fn required_max_beta_power(&self) -> usize {
        69
    }
    fn build(&self, b: &mut AB) {
        {
            let q: &MerklePathCols<AB::VarMaybeExt> = b.main().borrow();
            let q = q.clone();
            let node = q.active.clone() - q.leaf.clone();
            for field in &q.fields {
                precompute_canonical_bytes(b, &field.bytes, BLAKE_BUSES.xor);
                // A Node sibling is a raw digest, including high bytes >= 128, so constrain its fourth byte.
                let high = field.bytes[3].clone();
                BLAKE_BUSES.xor.retain(b, 0, &[high.clone(), AB::zero_maybe(), high]);
            }
            for field in [&q.offset, &q.end, &q.length] {
                precompute_canonical_bytes(b, &field.bytes, BLAKE_BUSES.xor);
            }
            for byte in &q.index_bytes[..2] {
                BLAKE_BUSES.xor.retain(b, 0, &[byte.clone(), AB::zero_maybe(), byte.clone()]);
            }
            let high = q.index_bytes[2].clone();
            BLAKE_BUSES.xor.retain(b, 2, &[high.clone(), AB::zero_maybe(), high.clone(), high]);
            chunk::precompute(b, &q.position, BLAKE_BUSES.xor);
            let input = q.input();
            let scope = q.scope();
            let mut payload = q.before_h.to_vec();
            payload.extend(input.clone());
            payload.extend(q.position.counter_limbs());
            let used = q.mask.iter().cloned().sum::<AB::VarMaybeExt>() * F::from_canonical_u8(4)
                + node.clone() * F::from_canonical_u8(64);
            payload.extend([used, q.position.flags(q.active.clone())]);
            payload.extend(q.output.clone());
            let context = core::iter::once(scope[1].clone()).chain(q.before_h.clone()).collect();
            for (schema, payload) in
                [(BLAKE_BUSES.compression, payload), (BLAKE_BUSES.context, context)]
            {
                let d = BLAKE_BUSES.denominator(b, schema, payload);
                b.retain_precomputed(d);
            }
            for (schema, cv) in
                [(BLAKE_MERKLE_INPUT_CHAIN_SCHEMA, true), (BLAKE_MERKLE_RESET_SCHEMA, false)]
            {
                for after in [false, true] {
                    let mut payload: Vec<_> = scope
                        .iter()
                        .cloned()
                        .chain([
                            q.length.value(),
                            if after { q.end.value() } else { q.offset.value() },
                            q.absorb_cnt(),
                        ])
                        .collect();
                    if cv {
                        payload.extend(if after { q.output.clone() } else { q.before_h.clone() });
                    }
                    let d = BLAKE_BUSES.denominator(b, schema.interaction_idx.0 as u32, payload);
                    b.retain_precomputed(d);
                }
            }
            let endpoint: Vec<_> = scope
                .iter()
                .cloned()
                .chain([q.length.value(), q.root.clone(), q.root_cnt(), q.absorb_cnt()])
                .collect();
            for (schema, payload) in [
                (
                    BLAKE_BUSES.cv,
                    scope
                        .iter()
                        .cloned()
                        .chain([q.position.chunk(), AB::one_maybe()])
                        .chain(q.output.clone())
                        .collect(),
                ),
                (
                    BLAKE_BUSES.completion,
                    scope
                        .iter()
                        .cloned()
                        .chain([q.length.value(), q.position.chunk() + AB::one_maybe()])
                        .collect(),
                ),
                (
                    BLAKE_BUSES.result,
                    scope
                        .iter()
                        .cloned()
                        .chain([q.length.value()])
                        .chain(q.output.clone())
                        .collect(),
                ),
                (BLAKE_MERKLE_ENDPOINT_SCHEMA.interaction_idx.0 as u32, endpoint.clone()),
                (BLAKE_MERKLE_ENDPOINT_SCHEMA.interaction_idx.0 as u32, endpoint),
            ] {
                let d = BLAKE_BUSES.denominator(b, schema, payload);
                b.retain_precomputed(d);
            }
            let digest = MerkleDigestChainBus::new();
            let left = core::array::from_fn(|i| input[i].clone());
            let right = core::array::from_fn(|i| input[16 + i].clone());
            for (level, injects, is_leaf, idx, value) in [
                (q.level.clone(), q.injects.clone(), q.is_level_zero.clone(), q.left_idx(), left),
                (
                    q.level.clone(),
                    q.injects.clone(),
                    q.is_level_zero.clone() + q.inject.clone(),
                    q.left_idx() + AB::one_maybe() - q.inject.clone(),
                    right,
                ),
                (
                    q.level.clone() + node,
                    q.injects.clone() + q.inject.clone(),
                    q.leaf.clone() + q.result.clone(),
                    q.idx(),
                    q.output.clone(),
                ),
            ] {
                let d = digest.denominator(
                    b,
                    q.proof_idx.clone(),
                    q.commit_id.clone(),
                    level,
                    injects,
                    is_leaf,
                    value,
                    idx,
                );
                b.retain_precomputed(d);
            }
            let d = MerkleCommitmentRootBus::new().denominator(
                b,
                q.proof_idx.clone(),
                q.commit_id.clone(),
                q.output.clone(),
            );
            b.retain_precomputed(d);
            for half in 0..2 {
                let d = MerkleLeafBlockBus::new().denominator(
                    b,
                    q.proof_idx.clone(),
                    q.commit_id.clone(),
                    q.unit_key.clone(),
                    q.idx(),
                    q.block_idx() * F::from_canonical_u8(2) + c::<AB>(half),
                    core::array::from_fn(|i| q.mask[8 * half + i].clone()),
                    core::array::from_fn(|i| q.fields[8 * half + i].value()),
                );
                b.retain_precomputed(d);
            }
            let bus = |s, p| {
                RecursionNativeAirBus::new(s).denominator_for_proof(b, q.proof_idx.clone(), p)
            };
            let root_shape = bus(
                MERKLE_ROOT_SHAPE_SCHEMA,
                vec![
                    q.commit_id.clone(),
                    q.level.clone() + c::<AB>(1),
                    q.injects.clone() + q.inject.clone(),
                ],
            );
            let leaf_route = bus(
                MERKLE_LEAF_ROUTE_SCHEMA,
                vec![
                    q.commit_id.clone(),
                    q.unit_key.clone(),
                    q.idx(),
                    q.level.clone(),
                    q.length.value() * F::from_canonical_u8(4).inverse(),
                    q.injects.clone(),
                ],
            );
            let injection =
                bus(MERKLE_INJECT_LEVEL_SCHEMA, vec![q.commit_id.clone(), q.level.clone()]);
            b.retain_precomputed(root_shape);
            b.retain_precomputed(leaf_route);
            b.retain_precomputed(injection);
        }
        {
            let matrix = b.project_columns((0..NUM_MERKLE_PATH_COLS).map(RowColumn::Main));
            let row = matrix.row_slice(0);
            let q: &MerklePathCols<AB::VarMaybeExt> = row.as_ref().borrow();
            let node = q.active.clone() - q.leaf.clone();
            for _ in 0..16 {
                for _ in 0..3 {
                    b.recv(AB::one_maybe());
                }
                b.recv(q.leaf.clone());
                b.recv(node.clone());
            }
            for _ in 0..15 + chunk::POSITION_LOOKUPS {
                b.recv(AB::one_maybe());
            }
            b.recv(q.active.clone());
            b.recv(q.position.chunk_start.clone());
            b.recv(q.active.clone() - q.position.chunk_start.clone());
            b.send(q.active.clone() - q.position.chunk_end.clone());
            b.recv(q.position.chunk_start.clone() - q.position.first.clone());
            b.send(q.position.chunk_end.clone() - q.position.last.clone());
            b.send(q.position.publish_cv.clone());
            b.send(q.position.completion.clone());
            b.recv(q.result.clone());
            b.send(q.position.completion.clone());
            b.recv(q.result.clone());
            b.recv(q.left_cnt());
            b.recv(q.right_cnt());
            b.send(q.position.short_root.clone() + q.result.clone() - q.root.clone());
            b.recv(q.root_cnt());
            b.recv(q.absorb_low_cnt.clone());
            b.recv(q.absorb_high_cnt.clone());
            b.send(q.root_cnt());
            b.send(q.last.clone());
            b.send(q.inject.clone());
        }
        {
            let matrix = b.project_columns((0..NUM_MERKLE_PATH_COLS).map(RowColumn::Main));
            let row = matrix.row_slice(0);
            let q: &MerklePathCols<AB::VarMaybeExt> = row.as_ref().borrow();
            let one = AB::one_maybe();
            let node = q.active.clone() - q.leaf.clone();
            for flag in [&q.active, &q.result, &q.leaf, &q.inject, &q.root, &q.last] {
                b.assert_zero(flag.clone() * (flag.clone() - one.clone()));
            }
            b.assert_zero(node.clone() * (node.clone() - one.clone()));
            b.assert_zero(q.active.clone() * q.result.clone());
            b.assert_eq(q.last.clone(), q.position.last.clone() * q.leaf.clone());
            for flag in [&q.inject, &q.root] {
                b.assert_zero(flag.clone() * (one.clone() - node.clone()));
            }
            b.assert_zero(q.last.clone() * (one.clone() - q.leaf.clone()));
            b.assert_zero(node.clone() * q.block_idx());
            b.assert_eq(q.mask[0].clone(), q.leaf.clone());
            for i in 0..16 {
                let mask = q.mask[i].clone();
                b.assert_zero(mask.clone() * (mask.clone() - one.clone()));
                if i > 0 {
                    b.assert_zero(mask.clone() * (one.clone() - q.mask[i - 1].clone()));
                }
                // Every leaf byte is range certified. A sum of four bytes can
                // vanish only when each byte in the unused word vanishes.
                b.assert_zero(
                    (q.leaf.clone() - mask)
                        * q.fields[i].bytes.iter().cloned().sum::<AB::VarMaybeExt>(),
                );
            }
            b.assert_zero((q.leaf.clone() - q.last.clone()) * (one.clone() - q.mask[15].clone()));
            for field in &q.fields {
                let low_sum =
                    field.bytes[0].clone() + field.bytes[1].clone() + field.bytes[2].clone();
                // Only leaves encode canonical field elements. For nodes the same
                // storage certifies four arbitrary bytes; degree remains three.
                b.assert_zero(
                    low_sum
                        * ((field.bytes[3].clone() - c::<AB>(127)) * field.high_inverse.clone()
                            - q.leaf.clone()),
                );
            }
            for field in [&q.offset, &q.end, &q.length] {
                eval_canonical_bytes(b, &field.bytes, field.high_inverse.clone());
            }
            let used = q.mask.iter().cloned().sum::<AB::VarMaybeExt>() * F::from_canonical_u8(4)
                + node.clone() * F::from_canonical_u8(64);
            chunk::eval(
                b,
                &q.position,
                q.active.clone(),
                &q.offset,
                &q.end,
                &q.length,
                used,
                q.active.clone(),
            );
            b.assert_zero(node.clone() * (q.length.value() - c::<AB>(64)));
            b.assert_zero(q.result.clone() * q.block_idx());
            b.assert_zero(q.result.clone() * q.end.value());
            for field in &q.fields {
                for byte in &field.bytes {
                    b.assert_zero(q.result.clone() * byte.clone());
                }
            }
            let path = node.clone() - q.inject.clone();
            // A path edge doubles a 23-bit parent. Injection keeps the existing
            // 24-bit index. Both therefore retain the original left-edge bound.
            b.assert_zero(path.clone() * (q.left_idx() - q.idx() * F::from_canonical_u8(2)));
            b.assert_zero(path * q.index_high_bit.clone());
            b.assert_zero(q.inject.clone() * (q.left_idx() - q.idx()));
            b.assert_zero(q.index_high_bit.clone() * (q.index_high_bit.clone() - one.clone()));
            b.assert_zero(q.absorb_cnt() * (one.clone() - q.leaf.clone() - q.result.clone()));
            b.assert_eq(q.absorb_low_cnt.clone(), q.absorb_cnt() * q.leaf.clone());
            b.assert_eq(q.absorb_high_cnt.clone(), q.absorb_low_cnt.clone() * q.mask[8].clone());
            b.assert_zero(q.root_cnt() * (one.clone() - q.root.clone()));
            for count in [q.left_cnt(), q.right_cnt()] {
                b.assert_zero(count.clone() * (one.clone() - node.clone()));
            }
            for bit in q.edge_count_bits.iter().flatten() {
                b.assert_zero(bit.clone() * (bit.clone() - one.clone()));
            }
            b.assert_zero(q.root.clone() * q.idx());
            let live = q.active.clone() + q.result.clone();
            b.assert_zero(q.is_level_zero.clone() * (q.is_level_zero.clone() - one.clone()));
            b.assert_zero(q.level.clone() * q.is_level_zero.clone());
            b.assert_eq(
                q.level.clone() * q.level_inv.clone(),
                live.clone() - q.is_level_zero.clone(),
            );
            b.assert_zero(q.inject.clone() * q.is_level_zero.clone());
            let max =
                c::<AB>(crate::chips::transcript::merkle_path::bounds::max_query_multiplicity());
            for count in &q.demand_counts {
                crate::chips::primitives::bus::RangeCheckerBus::check_byte(
                    b,
                    count.clone(),
                    live.clone(),
                );
                crate::chips::primitives::bus::RangeCheckerBus::check_byte(
                    b,
                    max.clone() - count.clone(),
                    live.clone(),
                );
            }
            crate::chips::primitives::bus::RangeCheckerBus::check_byte(
                b,
                q.level.clone(),
                live.clone(),
            );
            crate::chips::primitives::bus::RangeCheckerBus::check_byte(
                b,
                q.level.clone() * c::<AB>(4),
                live,
            );
            // Every disconnected component needs a real input/root demand.
            b.assert_eq(
                (q.absorb_cnt() + q.root_cnt()) * q.demand_inverse.clone(),
                q.leaf.clone() + q.root.clone() + q.result.clone(),
            );
        }
    }
}
impl AirSchema<F> for MerklePathAir {
    fn identity(&self) -> ChipIdentity {
        ChipIdentity::Static(StaticChip::Blake3MerklePath)
    }
    fn max_trace_log_height(&self) -> usize {
        crate::chips::transcript::merkle_path::bounds::weighted_max_log_height()
    }
}

impl RecursionAirRows for MerklePathAir {
    fn num_rows(&self, r: &RecursionRecord) -> Option<usize> {
        Some(MerklePathTraceGenerator::trace_height(r))
    }

    fn generate_trace(&self, r: &RecursionRecord) -> CompressedMatrix<F> {
        MerklePathTraceGenerator::generate_trace_compressed(r)
    }

    fn included(&self, _: &RecursionRecord) -> bool {
        true
    }
}
