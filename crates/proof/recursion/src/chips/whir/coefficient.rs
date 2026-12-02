//! One weighted physical column per publisher row. Height-unit offsets come
//! from the layout/block owner; duplicate queries do not duplicate coefficients.
use crate::{
    chips::{
        interaction_full_air::RecursionNativeAirBus,
        interaction_registry::{
            CORE_BLOCK_WEIGHT_SCHEMA, CORE_COEFFICIENT_SCHEMA, CORE_TAIL_WEIGHT_SCHEMA,
        },
        RecursionAirRows,
    },
    dsl::system::RecursionRecord,
    seal::config::{EF, F},
};
use ::protocol::chip::{ChipIdentity, StaticChip};
use core::borrow::{Borrow, BorrowMut};
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractExtensionField, AbstractField, Field};
use p3_matrix::Matrix;
use prover_core::{
    engine::trace::CompressedMatrix,
    ir::air::{AirSchema, NativeAir, NativeAirBuilder, RowColumn},
};

#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct CoreCoefficientCols<T> {
    pub active: T,
    pub proof: T,
    pub batch: T,
    pub height: T,
    pub source_height: T,
    pub block: T,
    pub base_column: T,
    pub tail_bits: [T; 4],
    pub tails: [T; 4],
    pub gamma: [T; 5],
    pub eta: [T; 5],
    pub weight: [T; 5],
    pub demand_inverse: T,
    pub demand: T,
}
impl<T: AbstractField> CoreCoefficientCols<T> {
    fn integer(bits: &[T]) -> T {
        bits.iter()
            .enumerate()
            .fold(T::zero(), |s, (i, bit)| s + bit.clone() * T::from_canonical_usize(1 << i))
    }
    fn tail_index(&self) -> T {
        Self::integer(&self.tail_bits)
    }
    fn tail_flags(&self) -> [T; 5] {
        let implicit = self.active.clone() - self.tails.iter().cloned().sum::<T>();
        [
            implicit,
            self.tails[0].clone(),
            self.tails[1].clone(),
            self.tails[2].clone(),
            self.tails[3].clone(),
        ]
    }

    fn demand(&self) -> T {
        self.demand.clone()
    }
}
const WIDTH: usize = CoreCoefficientCols::<u8>::width();
const _: () = assert!(WIDTH == 32);
fn f(i: usize) -> F {
    F::from_canonical_usize(i)
}
fn denominators<AB: NativeAirBuilder<F = F>>(
    b: &AB,
    q: &CoreCoefficientCols<AB::VarMaybeExt>,
) -> Vec<AB::VarExt> {
    let bus = |schema, payload| {
        RecursionNativeAirBus::new(schema).denominator_for_proof(b, q.proof.clone(), payload)
    };
    let tail = (0..5).fold(AB::zero_maybe(), |v, i| v + q.tail_flags()[i].clone() * f(i));
    let mut block = vec![
        q.batch.clone(),
        q.height.clone(),
        q.source_height.clone(),
        q.block.clone(),
        q.base_column.clone(),
        tail,
    ];
    block.extend(q.gamma.iter().cloned());
    let mut eta = vec![q.source_height.clone(), q.tail_index()];
    eta.extend(q.eta.iter().cloned());
    let mut coefficient =
        vec![q.batch.clone(), q.height.clone(), q.base_column.clone() + q.tail_index()];
    coefficient.extend(q.weight.iter().cloned());
    vec![
        bus(CORE_BLOCK_WEIGHT_SCHEMA, block),
        bus(CORE_TAIL_WEIGHT_SCHEMA, eta),
        bus(CORE_COEFFICIENT_SCHEMA, coefficient),
    ]
}
#[derive(Clone, Copy, Debug, Default)]
pub struct CoreCoefficientAir;
impl BaseAir<F> for CoreCoefficientAir {
    fn width(&self) -> usize {
        WIDTH
    }
}
impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for CoreCoefficientAir {
    fn width(&self) -> usize {
        WIDTH
    }
    fn required_max_beta_power(&self) -> usize {
        13
    }
    fn build(&self, b: &mut AB) {
        {
            let q: &CoreCoefficientCols<AB::VarMaybeExt> = b.main().borrow();
            for d in denominators(b, q) {
                b.retain_precomputed(d);
            }
        }
        {
            let reserved = b.project_columns((0..WIDTH).map(RowColumn::Main));
            let row = reserved.row_slice(0);
            let q: &CoreCoefficientCols<AB::VarMaybeExt> = row.as_ref().borrow();
            b.recv(q.active.clone());
            b.recv(q.active.clone());
            b.send(q.demand());
        }
        {
            let reserved = b.project_columns((0..WIDTH).map(RowColumn::Main));
            let row = reserved.row_slice(0);
            let q: &CoreCoefficientCols<AB::VarMaybeExt> = row.as_ref().borrow();
            let one = AB::one_maybe();
            let boolean =
                |b: &mut AB, v: AB::VarMaybeExt| b.assert_zero(v.clone() * (v - one.clone()));
            boolean(b, q.active.clone());
            let mut active = AB::zero_maybe();
            let tails = q.tail_flags();
            for flag in &tails {
                boolean(b, flag.clone());
                active = active + flag.clone();
            }
            b.assert_eq(active, q.active.clone());
            for i in 0..4 {
                boolean(b, q.tail_bits[i].clone());
                let forbidden = tails[..=i].iter().cloned().fold(AB::zero_maybe(), |a, h| a + h);
                b.assert_zero(forbidden * q.tail_bits[i].clone());
            }
            b.assert_zero_ext(
                (AB::pack_ext_limbs(&q.weight)
                    - AB::pack_ext_limbs(&q.gamma) * AB::pack_ext_limbs(&q.eta))
                    * q.active.clone(),
            );
            let max = f(prover_core::protocol::COMPACT_NUM_QUERIES);
            let slack = q.active.clone() * max - q.demand();
            for value in [q.demand(), slack] {
                crate::chips::primitives::bus::RangeCheckerBus::check_byte(
                    b,
                    value,
                    q.active.clone(),
                );
            }
            b.assert_eq(q.demand() * q.demand_inverse.clone(), q.active.clone());
        }
    }
}
impl CoreCoefficientAir {
    fn populated_rows(&self, r: &RecursionRecord) -> usize {
        r.proof_records
            .iter()
            .filter_map(|p| p.whir.compact.as_ref())
            .map(|c| {
                c.preparation.coefficients.values().flatten().map(|(_, q)| q.len()).sum::<usize>()
            })
            .sum::<usize>()
    }
}
impl AirSchema<F> for CoreCoefficientAir {
    fn identity(&self) -> ChipIdentity {
        ChipIdentity::Static(StaticChip::WhirCoefficient)
    }
}

impl RecursionAirRows for CoreCoefficientAir {
    fn included(&self, r: &RecursionRecord) -> bool {
        r.proof_records.iter().any(|p| p.whir.compact.is_some())
    }

    fn num_rows(&self, r: &RecursionRecord) -> Option<usize> {
        Some(self.populated_rows(r).max(2).next_power_of_two())
    }

    fn generate_trace(&self, r: &RecursionRecord) -> CompressedMatrix<F> {
        let populated = self.populated_rows(r);
        let rows = populated.max(2).next_power_of_two();
        let mut values = vec![F::zero(); populated * WIDTH];
        let mut destinations = values.chunks_exact_mut(WIDTH);
        for proof in &r.proof_records {
            let Some(core) = &proof.whir.compact else {
                continue;
            };
            let point = &core.original_point;
            let blocks = core
                .preparation
                .blocks
                .iter()
                .map(|b| ((b.batch_idx, b.matrix_idx, b.block_idx), b))
                .collect::<std::collections::BTreeMap<_, _>>();
            let mut demands = std::collections::BTreeMap::<(usize, usize), usize>::new();
            for row in &core.pool_rows {
                *demands.entry((row.batch, row.matrix)).or_default() += 1;
            }
            for (slot, layout) in core.inventory.layouts.iter().enumerate() {
                let batch = core.inventory.slot(slot);
                let mut offsets = std::collections::BTreeMap::<usize, usize>::new();
                for (matrix, pool) in layout.pools().iter().enumerate() {
                    let h = pool.original_log_height;
                    let n = pool.physical_log_height;
                    let t = pool.tail_log_height;
                    let len = 1 << t;
                    let offset = *offsets.entry(n).or_default();
                    *offsets.entry(n).or_default() += pool.blocks * len;
                    let demand = demands[&(batch, matrix)];
                    let eta = (0..len)
                        .map(|u| {
                            (0..t)
                                .map(|i| {
                                    let z = point
                                        .get(pool.prefix_log_height + i)
                                        .copied()
                                        .unwrap_or(EF::zero());
                                    if (u >> (t - 1 - i)) & 1 == 1 {
                                        z
                                    } else {
                                        EF::one() - z
                                    }
                                })
                                .product::<EF>()
                        })
                        .collect::<Vec<_>>();
                    let coefficients = &core.preparation.coefficients[&n]
                        .iter()
                        .find(|((b, m), _)| *b == batch && *m == matrix)
                        .unwrap()
                        .1;
                    for (column, &weight) in coefficients.iter().enumerate() {
                        let block = column >> t;
                        let u = column & (len - 1);
                        let b = blocks[&(batch, matrix, block)];
                        let q: &mut CoreCoefficientCols<F> =
                            destinations.next().unwrap().borrow_mut();
                        q.active = F::one();
                        q.proof = f(proof.proof_idx);
                        q.batch = f(batch);
                        q.height = f(n);
                        q.source_height = f(h);
                        q.block = f(block);
                        q.base_column = f(offset + block * len);

                        q.tail_bits = core::array::from_fn(|i| f((u >> i) & 1));
                        if t != 0 {
                            q.tails[t - 1] = F::one();
                        }
                        q.gamma.copy_from_slice(
                            (if b.active { b.gamma } else { EF::zero() }).as_base_slice(),
                        );
                        q.eta.copy_from_slice(eta[u].as_base_slice());
                        q.weight.copy_from_slice(weight.as_base_slice());

                        q.demand_inverse = f(demand).inverse();
                        q.demand = f(demand);
                    }
                }
            }
        }
        crate::chips::whir::common::compressed_values(values, WIDTH, rows.next_power_of_two())
    }
}

pub(crate) fn record_ranges(
    proof: &crate::dsl::system::RecursionProofRecord,
    ranges: &mut crate::dsl::system::RecursionRangePool,
) {
    let Some(core) = &proof.whir.compact else { return };
    let mut demands = std::collections::BTreeMap::<_, u8>::new();
    for row in &core.pool_rows {
        *demands.entry((row.batch, row.matrix)).or_default() += 1;
    }
    let max = prover_core::protocol::COMPACT_NUM_QUERIES as u8;
    for block in core.preparation.coefficients.values().flatten() {
        let (&(batch, matrix), coefficients) = (&block.0, &block.1);
        let demand = demands[&(batch, matrix)];
        let columns = coefficients.len() as u32;
        ranges.record_byte_count(demand, columns);
        ranges.record_byte_count(max - demand, columns);
    }
}
