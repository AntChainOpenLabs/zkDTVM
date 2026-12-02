//! Two eight-variable equality tables, bound to the Compact batch transcript.
use crate::{
    chips::{
        interaction_full_air::RecursionNativeAirBus,
        interaction_registry::{
            CORE_BATCH_EQ_CHALLENGE_SCHEMA, CORE_BATCH_EQ_LEAF_SCHEMA, CORE_BATCH_EQ_NODE_SCHEMA,
            CORE_BATCH_EQ_OFFSET_SCHEMA,
        },
        transcript::bus::TranscriptEventBus,
        RecursionAirRows,
    },
    dsl::system::RecursionRecord,
    seal::config::{EF, F},
};
use ::protocol::chip::{ChipIdentity, StaticChip};
use core::borrow::{Borrow, BorrowMut};
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractExtensionField, AbstractField};
use p3_matrix::Matrix;
use pcs::whir::paired::{COMPACT_BATCH_EQ_HALF_BITS as BITS, COMPACT_BATCH_EQ_HALF_SIZE as LEAVES};
use prover_core::{
    engine::trace::CompressedMatrix,
    ir::air::{AirSchema, NativeAir, NativeAirBuilder, RowColumn},
};

const NODES: usize = 2 * LEAVES - 1;
pub(crate) const ROWS_PER_PROOF: usize = 2 * NODES;
pub(crate) const CHALLENGE_READS: usize = 2 * BITS;

#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
struct Cols<T> {
    active: T,
    root: T,
    leaf: T,
    proof: T,
    half: T,
    heap: T,
    depth: [T; 4],
    transcript_start: T,
    uses: T,
    challenge_owner: T,
    challenge_demand: T,
    value: [T; 5],
    challenge: [T; 5],
    right: [T; 5],
}

const WIDTH: usize = Cols::<u8>::width();

fn f(n: usize) -> F {
    F::from_canonical_usize(n)
}
fn c<AB: NativeAirBuilder<F = F>>(n: usize) -> AB::VarMaybeExt {
    AB::VarMaybeExt::from(f(n))
}

fn depth<AB: NativeAirBuilder<F = F>>(q: &Cols<AB::VarMaybeExt>) -> AB::VarMaybeExt {
    q.depth.iter().enumerate().fold(AB::zero_maybe(), |n, (i, bit)| n + bit.clone() * f(1 << i))
}

#[derive(Clone, Copy, Debug)]
pub struct CoreBatchEqAir;

impl BaseAir<F> for CoreBatchEqAir {
    fn width(&self) -> usize {
        WIDTH
    }
}

impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for CoreBatchEqAir {
    fn width(&self) -> usize {
        WIDTH
    }
    fn required_max_beta_power(&self) -> usize {
        CORE_BATCH_EQ_NODE_SCHEMA.required_max_beta_power_floor()
    }
    fn build(&self, b: &mut AB) {
        {
            let row = b.main();
            let q: &Cols<AB::VarMaybeExt> = row.borrow();
            let bus = |schema, payload| {
                RecursionNativeAirBus::new(schema).denominator_for_proof(
                    b,
                    q.proof.clone(),
                    payload,
                )
            };
            let depth = depth::<AB>(q);
            let next_depth = depth.clone() + AB::one_maybe();
            let mut denominators =
                vec![bus(CORE_BATCH_EQ_OFFSET_SCHEMA, vec![q.transcript_start.clone()])];
            let node = |heap, depth, value: Vec<AB::VarMaybeExt>| {
                let mut payload = vec![q.half.clone(), heap, depth];
                payload.extend(value);
                bus(CORE_BATCH_EQ_NODE_SCHEMA, payload)
            };
            denominators.push(node(q.heap.clone(), depth.clone(), q.value.to_vec()));
            denominators.push(node(
                q.heap.clone() * f(2),
                next_depth.clone(),
                q.value.iter().zip(&q.right).map(|(v, r)| v.clone() - r.clone()).collect(),
            ));
            denominators.push(node(
                q.heap.clone() * f(2) + AB::one_maybe(),
                next_depth,
                q.right.to_vec(),
            ));
            let mut leaf = vec![q.half.clone(), q.heap.clone() - c::<AB>(LEAVES)];
            leaf.extend(q.value.iter().cloned());
            denominators.push(bus(CORE_BATCH_EQ_LEAF_SCHEMA, leaf));
            let mut challenge = vec![q.half.clone(), depth.clone()];
            challenge.extend(q.challenge.iter().cloned());
            denominators.push(bus(CORE_BATCH_EQ_CHALLENGE_SCHEMA, challenge.clone()));
            denominators.push(bus(CORE_BATCH_EQ_CHALLENGE_SCHEMA, challenge));
            let index = q.transcript_start.clone() + (q.half.clone() * f(BITS) + depth) * f(5);
            for i in 0..5 {
                denominators.push(TranscriptEventBus::new().event(
                    b,
                    q.proof.clone(),
                    index.clone() + c::<AB>(i),
                    AB::one_maybe(),
                    AB::zero_maybe(),
                    q.challenge[i].clone(),
                ));
            }
            for value in denominators {
                b.retain_precomputed(value);
            }
        }
        {
            let rows = b.project_columns((0..WIDTH).map(RowColumn::Main));
            let row = rows.row_slice(0);
            let q: &Cols<AB::VarMaybeExt> = row.as_ref().borrow();
            let internal = q.active.clone() - q.leaf.clone();
            b.recv(q.challenge_owner.clone());
            b.recv(q.active.clone() - q.root.clone());
            b.send(internal.clone());
            b.send(internal.clone());
            b.send(q.uses.clone());
            b.recv(internal);
            b.send(q.challenge_demand.clone());
            for _ in 0..5 {
                b.recv(q.challenge_owner.clone());
            }
        }
        {
            let rows = b.project_columns((0..WIDTH).map(RowColumn::Main));
            let row = rows.row_slice(0);
            let q: &Cols<AB::VarMaybeExt> = row.as_ref().borrow();
            let one = AB::one_maybe();
            for flag in [&q.active, &q.root, &q.leaf, &q.half, &q.challenge_owner]
                .into_iter()
                .chain(&q.depth)
            {
                b.assert_zero(flag.clone() * (one.clone() - flag.clone()));
            }
            let depth = depth::<AB>(q);
            b.assert_zero(q.root.clone() * (one.clone() - q.active.clone() + q.leaf.clone()));
            b.assert_zero(q.leaf.clone() * (one.clone() - q.active.clone()));
            b.assert_zero(q.root.clone() * (q.heap.clone() - one.clone()));
            b.assert_zero(q.root.clone() * depth.clone());
            b.assert_zero(q.leaf.clone() * (depth - c::<AB>(BITS)));
            b.assert_zero((one.clone() - q.leaf.clone()) * q.uses.clone());
            let internal = q.active.clone() - q.leaf.clone();
            b.assert_zero(q.challenge_owner.clone() * (one.clone() - internal.clone()));
            b.assert_zero((one - q.challenge_owner.clone()) * q.challenge_demand.clone());
            for (i, limb) in q.value.iter().enumerate() {
                b.assert_zero((limb.clone() - c::<AB>(usize::from(i == 0))) * q.root.clone());
            }
            let value = AB::pack_ext_limbs(&q.value);
            b.assert_zero_ext(
                (AB::pack_ext_limbs(&q.right) - value * AB::pack_ext_limbs(&q.challenge))
                    * internal,
            );
        }
    }
}

impl AirSchema<F> for CoreBatchEqAir {
    fn identity(&self) -> ChipIdentity {
        ChipIdentity::Static(StaticChip::WhirBatchEq)
    }
}

impl RecursionAirRows for CoreBatchEqAir {
    fn included(&self, record: &RecursionRecord) -> bool {
        record.proof_records.iter().any(|proof| proof.whir.compact.is_some())
    }

    fn num_rows(&self, record: &RecursionRecord) -> Option<usize> {
        Some(
            (ROWS_PER_PROOF
                * record.proof_records.iter().filter(|p| p.whir.compact.is_some()).count())
            .next_power_of_two(),
        )
    }

    fn generate_trace(&self, record: &RecursionRecord) -> CompressedMatrix<F> {
        let mut trace = Vec::new();
        for proof in &record.proof_records {
            let Some(core) = &proof.whir.compact else {
                continue;
            };
            let mut requests = [[0; LEAVES]; 2];
            for block in &core.preparation.blocks {
                requests[0][block.global_block_idx / LEAVES] += 1;
                requests[1][block.global_block_idx % LEAVES] += 1;
            }
            for (half, requests) in requests.iter().enumerate() {
                let mut weights = [EF::zero(); 2 * LEAVES];
                weights[1] = EF::one();
                for node in 1..=NODES {
                    let depth = node.ilog2() as usize;
                    let leaf = depth == BITS;
                    let first = trace.len();
                    trace.resize(first + WIDTH, F::zero());
                    let q: &mut Cols<F> = trace[first..].borrow_mut();
                    q.active = F::one();
                    q.root = F::from_bool(node == 1);
                    q.leaf = F::from_bool(leaf);
                    q.proof = f(proof.proof_idx);
                    q.half = f(half);
                    q.heap = f(node);
                    q.depth = core::array::from_fn(|i| f((depth >> i) & 1));
                    q.value.copy_from_slice(weights[node].as_base_slice());
                    if leaf {
                        q.uses = f(requests[node - LEAVES]);
                    } else {
                        // One row reads the sample. The level's other nodes
                        // consume its value through the private challenge bus.
                        if node.is_power_of_two() {
                            q.challenge_owner = F::one();
                            q.challenge_demand = f(1 << depth);
                            q.transcript_start =
                                f(core.claims_tidx + core.preparation.events.batch_offset);
                        }
                        let challenge = core.preparation.batch_point[half * BITS + depth];
                        let right = weights[node] * challenge;
                        q.challenge.copy_from_slice(challenge.as_base_slice());
                        q.right.copy_from_slice(right.as_base_slice());
                        weights[2 * node] = weights[node] - right;
                        weights[2 * node + 1] = right;
                    }
                }
            }
        }
        crate::chips::whir::common::compressed_values(trace, WIDTH, self.num_rows(record).unwrap())
    }
}
