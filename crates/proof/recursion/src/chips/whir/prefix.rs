//! Trusted compact geometry selects one eight-lane row or four chunks and a combine.
//! Canonical cursors bind each claim step; partial buses bind chunks without row ordering.
use crate::{
    chips::{
        interaction_full_air::RecursionNativeAirBus, interaction_registry::*, RecursionAirRows,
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
fn f(n: usize) -> F {
    F::from_canonical_usize(n)
}
fn c<AB: NativeAirBuilder>(n: usize) -> AB::VarMaybeExt {
    AB::VarMaybeExt::from(AB::F::from_canonical_usize(n))
}
fn boolean<AB: NativeAirBuilder>(b: &mut AB, v: AB::VarMaybeExt) {
    b.assert_zero(v.clone() * (v - AB::one_maybe()));
}
fn unpack<AB: NativeAirBuilder>(bits: &[AB::VarMaybeExt]) -> AB::VarMaybeExt {
    bits.iter()
        .enumerate()
        .fold(AB::zero_maybe(), |s, (i, v)| s + v.clone() * AB::F::from_canonical_usize(1 << i))
}
fn range<AB: NativeAirBuilder>(b: &mut AB, v: AB::VarMaybeExt, bits: &[AB::VarMaybeExt]) {
    for bit in bits {
        boolean(b, bit.clone());
    }
    b.assert_eq(v, unpack::<AB>(bits));
}
fn bits<const N: usize>(n: usize) -> [F; N] {
    core::array::from_fn(|i| f((n >> i) & 1))
}
#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct CorePrefixCols<T> {
    pub active: T,
    pub proof: T,
    pub batch: T,
    pub matrix: T,
    pub source_height: T,
    pub height: T,
    pub tail: T,
    pub tails: [T; pcs::whir::paired::MAX_TAIL_BITS + 1],
    pub weight: [T; 5],
    pub column: T,
    pub width: T,
    pub blocks: T,
    pub offset: T,
    pub pool_active: T,
    pub block: T,
    pub block_bits: [T; 17],
    pub block_slack: [T; 17],
    pub last: T,
    pub slack_inverse: T,
    pub masks: [T; 8],
    pub base: T,
    pub gamma: [T; 5],
    pub batch_half_index: [T; 2],
    pub batch_half_eq: [[T; 5]; 2],
    pub contribution: [T; 5],
    pub rho: [[T; 5]; 3],
    pub values: [[T; 5]; 8],
    pub nodes: [[T; 5]; 7],
}
const WIDTH: usize = CorePrefixCols::<u8>::width();
const HALF: usize = pcs::whir::paired::COMPACT_BATCH_EQ_HALF_SIZE;
#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct ChunkCols<T> {
    pub combine: T,
    pub ordinal_bits: [T; 2],
    pub tail_demand: T,
}
fn partial_context<AB: NativeAirBuilder>(
    q: &CorePrefixCols<AB::VarMaybeExt>,
) -> Vec<AB::VarMaybeExt> {
    vec![
        q.batch.clone(),
        q.matrix.clone(),
        q.source_height.clone(),
        q.height.clone(),
        q.tail.clone(),
        q.width.clone(),
        q.blocks.clone(),
        q.offset.clone(),
        q.pool_active.clone(),
        q.base.clone(),
        q.block.clone(),
        q.column.clone(),
    ]
}
fn tail_len<AB: NativeAirBuilder>(q: &CorePrefixCols<AB::VarMaybeExt>) -> AB::VarMaybeExt {
    q.tails
        .iter()
        .enumerate()
        .fold(AB::zero_maybe(), |s, (i, v)| s + v.clone() * AB::F::from_canonical_usize(1 << i))
}
fn denominators<AB: NativeAirBuilder<F = F>>(
    b: &AB,
    q: &CorePrefixCols<AB::VarMaybeExt>,
    geometry: pcs::whir::paired::CompactGeometry,
    chunk: Option<&ChunkCols<AB::VarMaybeExt>>,
) -> Vec<AB::VarExt> {
    let bus = |s, p| RecursionNativeAirBus::new(s).denominator_for_proof(b, q.proof.clone(), p);
    let mut out = vec![
        bus(
            CORE_POOL_INFO_SCHEMA,
            vec![
                q.batch.clone(),
                q.matrix.clone(),
                q.source_height.clone(),
                q.height.clone(),
                q.tail.clone(),
                q.width.clone(),
                q.blocks.clone(),
                q.offset.clone(),
                q.pool_active.clone(),
            ],
        ),
        bus(CORE_GLOBAL_BLOCK_BASE_SCHEMA, vec![q.batch.clone(), q.matrix.clone(), q.base.clone()]),
    ];
    for i in 0..8 {
        let ordinal = chunk.map_or_else(AB::zero_maybe, |s| unpack::<AB>(&s.ordinal_bits));
        let mut p = vec![
            q.batch.clone(),
            q.matrix.clone(),
            q.block.clone() * f(geometry.lanes()) + ordinal * f(8) + c::<AB>(i),
        ];
        p.extend(q.values[i].iter().cloned());
        out.push(bus(CORE_ORIGINAL_COLUMN_SCHEMA, p));
    }
    for step in 0..2 {
        out.push(bus(
            CORE_BLOCK_CURSOR_SCHEMA,
            vec![q.batch.clone(), q.matrix.clone(), q.block.clone() + c::<AB>(step)],
        ));
    }
    for i in 0..3 {
        let selector =
            chunk.map_or_else(|| c::<AB>(i), |s| c::<AB>(i + 2) - s.combine.clone() * f(3));
        let mut p = vec![selector];
        p.extend(q.rho[i].iter().cloned());
        out.push(bus(CORE_SELECTOR_SCHEMA, p));
    }
    for half in 0..2 {
        let mut payload = vec![c::<AB>(half), q.batch_half_index[half].clone()];
        payload.extend(q.batch_half_eq[half].iter().cloned());
        out.push(bus(CORE_BATCH_EQ_LEAF_SCHEMA, payload));
    }
    let mut weight = vec![
        q.batch.clone(),
        q.height.clone(),
        q.source_height.clone(),
        q.block.clone(),
        q.column.clone(),
        q.tail.clone(),
    ];
    weight.extend(q.weight.iter().cloned());
    out.push(bus(CORE_BLOCK_WEIGHT_SCHEMA, weight));
    if let Some(chunk) = chunk {
        for i in 0..4 {
            let mut p = partial_context::<AB>(q);
            p.push(c::<AB>(i));
            p.extend(q.values[i].iter().cloned());
            out.push(bus(CORE_PREFIX_PARTIAL_SCHEMA, p));
        }
        let mut p = partial_context::<AB>(q);
        p.push(unpack::<AB>(&chunk.ordinal_bits));
        p.extend(q.nodes[6].iter().cloned());
        out.push(bus(CORE_PREFIX_PARTIAL_SCHEMA, p));
    }
    out.push(bus(CORE_PREFIX_SUM_SCHEMA, Vec::new()));
    out
}
#[derive(Clone, Copy, Debug, Default)]
pub struct CorePrefixAir(pub pcs::whir::paired::CompactGeometry, pub Option<usize>);
impl CorePrefixAir {
    fn main_width(&self) -> usize {
        WIDTH + if self.0.prefix_bits() == 5 { ChunkCols::<u8>::width() } else { 0 }
    }
}
impl BaseAir<F> for CorePrefixAir {
    fn width(&self) -> usize {
        self.main_width()
    }
}
impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for CorePrefixAir {
    fn width(&self) -> usize {
        self.main_width()
    }
    fn required_max_beta_power(&self) -> usize {
        if self.0.prefix_bits() == 5 {
            20
        } else {
            13
        }
    }
    fn build(&self, b: &mut AB) {
        {
            let main = b.main();
            let q: &CorePrefixCols<AB::VarMaybeExt> = main[..WIDTH].borrow();
            let chunk = (self.0.prefix_bits() == 5).then(|| main[WIDTH..].borrow());
            for d in denominators(b, q, self.0, chunk) {
                b.retain_precomputed(d);
            }
        }
        {
            let r = b.project_columns((0..self.main_width()).map(RowColumn::Main));
            let row = r.row_slice(0);
            let q: &CorePrefixCols<AB::VarMaybeExt> = row.as_ref()[..WIDTH].borrow();
            let control: Option<&ChunkCols<AB::VarMaybeExt>> =
                (self.0.prefix_bits() == 5).then(|| row.as_ref()[WIDTH..].borrow());
            let combine = control.map_or_else(|| q.active.clone(), |s| s.combine.clone());
            let chunk = if control.is_some() {
                q.active.clone() - combine.clone()
            } else {
                q.active.clone()
            };
            b.recv(combine.clone());
            b.recv(combine.clone());
            for m in &q.masks {
                b.recv(m.clone());
            }
            b.recv(combine.clone());
            b.send(combine.clone());
            b.recv(chunk.clone());
            b.recv(q.active.clone());
            b.recv(q.active.clone());
            b.recv(combine.clone());
            b.recv(combine.clone());
            b.send(control.map_or_else(|| tail_len::<AB>(q), |s| s.tail_demand.clone()));
            if control.is_some() {
                for _ in 0..4 {
                    b.recv(combine.clone());
                }
                b.send(chunk);
            }
            // Cursor edges still prove exact block coverage for each source.
            b.local_lookup_ext(AB::pack_ext_limbs(&q.contribution), true);
        }
        {
            let r = b.project_columns((0..self.main_width()).map(RowColumn::Main));
            let row = r.row_slice(0);
            let q: &CorePrefixCols<AB::VarMaybeExt> = row.as_ref()[..WIDTH].borrow();
            let control: Option<&ChunkCols<AB::VarMaybeExt>> =
                (self.0.prefix_bits() == 5).then(|| row.as_ref()[WIDTH..].borrow());
            let combine = control.map_or_else(|| q.active.clone(), |s| s.combine.clone());
            let chunk = if control.is_some() {
                q.active.clone() - combine.clone()
            } else {
                q.active.clone()
            };
            boolean(b, q.active.clone());
            if let Some(proof) = self.1 {
                b.assert_zero(q.active.clone() * (q.proof.clone() - c::<AB>(proof)));
            }
            if let Some(s) = control {
                boolean(b, s.combine.clone());
                b.assert_zero(s.combine.clone() * (AB::one_maybe() - q.active.clone()));
                for bit in &s.ordinal_bits {
                    boolean(b, bit.clone());
                }
                b.assert_zero(s.combine.clone() * unpack::<AB>(&s.ordinal_bits));
                b.assert_eq(s.tail_demand.clone(), s.combine.clone() * tail_len::<AB>(q));
                b.assert_zero_ext(AB::pack_ext_limbs(&q.rho[0]) * s.combine.clone());
                for value in q.values[4..].iter().flatten() {
                    b.assert_zero(s.combine.clone() * value.clone());
                }
            }
            boolean(b, q.pool_active.clone());
            boolean(b, q.last.clone());
            for t in &q.tails {
                boolean(b, t.clone());
            }
            b.assert_eq(
                q.tails.iter().cloned().fold(AB::zero_maybe(), |s, v| s + v),
                q.active.clone(),
            );
            b.assert_eq(
                q.tail.clone(),
                q.tails.iter().enumerate().fold(AB::zero_maybe(), |s, (i, v)| s + v.clone() * f(i)),
            );
            b.assert_eq(q.column.clone(), q.offset.clone() + q.block.clone() * tail_len::<AB>(q));
            for i in 0..5 {
                b.assert_eq(q.weight[i].clone(), q.gamma[i].clone() * q.pool_active.clone());
            }
            range(b, q.block.clone(), &q.block_bits);
            for bit in &q.block_slack {
                boolean(b, bit.clone());
            }
            let slack = unpack::<AB>(&q.block_slack);
            b.assert_zero(
                q.active.clone()
                    * (q.block.clone() + c::<AB>(1) + slack.clone() - q.blocks.clone()),
            );
            b.assert_zero(q.last.clone() * slack.clone());
            b.assert_zero(q.last.clone() * (AB::one_maybe() - q.active.clone()));
            b.assert_eq(slack * q.slack_inverse.clone(), q.active.clone() - q.last.clone());
            let mut count = AB::zero_maybe();
            for i in 0..8 {
                boolean(b, q.masks[i].clone());
                count = count + q.masks[i].clone();
                if control.is_some() {
                    b.assert_zero(q.masks[i].clone() * (AB::one_maybe() - chunk.clone()));
                } else if i == 0 {
                    b.assert_eq(q.masks[0].clone(), q.active.clone());
                } else {
                    b.assert_zero(q.masks[i].clone() * (AB::one_maybe() - q.masks[i - 1].clone()));
                }
                for v in &q.values[i] {
                    b.assert_zero(
                        ((if control.is_some() { chunk.clone() } else { AB::one_maybe() })
                            - q.masks[i].clone() * q.pool_active.clone())
                            * v.clone(),
                    );
                }
            }
            if control.is_none() {
                b.assert_zero(
                    q.last.clone() * (q.block.clone() * f(8) + count.clone() - q.width.clone()),
                );
                b.assert_zero((q.active.clone() - q.last.clone()) * (count - c::<AB>(8)));
            }
            for node in 0..7 {
                let (left, right, rho) = if node < 4 {
                    (
                        AB::pack_ext_limbs(&q.values[2 * node]),
                        AB::pack_ext_limbs(&q.values[2 * node + 1]),
                        2,
                    )
                } else if node < 6 {
                    (
                        AB::pack_ext_limbs(&q.nodes[2 * (node - 4)]),
                        AB::pack_ext_limbs(&q.nodes[2 * (node - 4) + 1]),
                        1,
                    )
                } else {
                    (AB::pack_ext_limbs(&q.nodes[4]), AB::pack_ext_limbs(&q.nodes[5]), 0)
                };
                b.assert_zero_ext(
                    (AB::pack_ext_limbs(&q.nodes[node])
                        - left.clone()
                        - AB::pack_ext_limbs(&q.rho[rho]) * (right - left))
                        * q.active.clone(),
                );
            }
            b.assert_zero(
                combine.clone()
                    * (q.base.clone() + q.block.clone()
                        - q.batch_half_index[0].clone() * f(HALF)
                        - q.batch_half_index[1].clone()),
            );
            let gamma = AB::pack_ext_limbs(&q.gamma);
            b.assert_zero_ext(
                gamma.clone()
                    - AB::pack_ext_limbs(&q.batch_half_eq[0])
                        * AB::pack_ext_limbs(&q.batch_half_eq[1]),
            );
            b.assert_zero_ext(
                AB::pack_ext_limbs(&q.contribution)
                    - gamma * AB::pack_ext_limbs(&q.nodes[6]) * combine,
            );
        }
    }
}
impl CorePrefixAir {
    fn populated_rows(&self, r: &RecursionRecord) -> usize {
        r.proof_records
            .iter()
            .filter(|p| self.1.is_none_or(|proof| proof == p.proof_idx))
            .filter_map(|p| p.whir.compact.as_ref())
            .map(|c| c.preparation.blocks.len())
            .sum::<usize>()
            * if self.0.prefix_bits() == 5 { 5 } else { 1 }
    }
}
impl AirSchema<F> for CorePrefixAir {
    fn identity(&self) -> ChipIdentity {
        if self.0 == pcs::whir::paired::CompactGeometry::BUNDLE {
            ChipIdentity::Static(StaticChip::WhirBundlePrefix)
        } else if self.1.is_some() {
            ChipIdentity::Static(StaticChip::WhirChildPrefix)
        } else {
            ChipIdentity::Static(StaticChip::WhirPrefix)
        }
    }
}

impl RecursionAirRows for CorePrefixAir {
    fn included(&self, r: &RecursionRecord) -> bool {
        r.proof_records
            .iter()
            .any(|p| self.1.is_none_or(|proof| proof == p.proof_idx) && p.whir.compact.is_some())
    }

    fn num_rows(&self, r: &RecursionRecord) -> Option<usize> {
        Some(self.populated_rows(r).max(2).next_power_of_two())
    }

    fn generate_trace(&self, r: &RecursionRecord) -> CompressedMatrix<F> {
        let populated = self.populated_rows(r);
        let rows = populated.max(2).next_power_of_two();
        let width = self.main_width();
        let narrow = self.0.prefix_bits() == 5;
        let mut data = vec![F::zero(); populated * width];
        let mut destinations = data.chunks_exact_mut(width);
        for proof in &r.proof_records {
            if self.1.is_some_and(|id| id != proof.proof_idx) {
                continue;
            }
            let Some(core) = &proof.whir.compact else {
                continue;
            };
            let mut offsets = std::collections::BTreeMap::new();
            for (slot, layout) in core.inventory.layouts.iter().enumerate() {
                let batch = core.inventory.slot(slot);
                let mut heights = std::collections::BTreeMap::<usize, usize>::new();
                for (matrix, pool) in layout.pools().iter().enumerate() {
                    let offset = heights.entry(pool.physical_log_height).or_default();
                    offsets.insert((batch, matrix), *offset);
                    *offset += pool.blocks * (1 << pool.tail_log_height);
                }
            }
            let batch_eq =
                pcs::whir::paired::compact_batch_eq_halves(&core.preparation.batch_point);
            for block in &core.preparation.blocks {
                let pool = &core.inventory.layout_for_slot(block.batch_idx).unwrap().pools()
                    [block.matrix_idx];
                let partials = if narrow {
                    (0..4)
                        .map(|j| {
                            interpolate(&block.values[8 * j..8 * j + 8], &core.preparation.rho[2..])
                                [6]
                        })
                        .collect::<Vec<_>>()
                } else {
                    Vec::new()
                };
                for phase in 0..if narrow { 5 } else { 1 } {
                    let combine = !narrow || phase == 4;
                    let destination = destinations.next().unwrap();
                    let (base, extra) = destination.split_at_mut(WIDTH);
                    let q: &mut CorePrefixCols<F> = base.borrow_mut();
                    q.active = F::one();
                    q.proof = f(proof.proof_idx);
                    q.batch = f(block.batch_idx);
                    q.matrix = f(block.matrix_idx);
                    q.source_height = f(pool.original_log_height);
                    q.height = f(pool.physical_log_height);
                    q.tail = f(pool.tail_log_height);
                    q.tails[pool.tail_log_height] = F::one();
                    q.width = f(pool.logical_width);
                    q.blocks = f(pool.blocks);
                    q.offset = f(offsets[&(block.batch_idx, block.matrix_idx)]);
                    q.pool_active = f(usize::from(block.active));
                    q.block = f(block.block_idx);
                    q.block_bits = bits(block.block_idx);
                    let slack = pool.blocks - block.block_idx - 1;
                    q.block_slack = bits(slack);
                    q.last = f(usize::from(slack == 0));
                    q.slack_inverse = if slack == 0 { F::zero() } else { f(slack).inverse() };
                    q.masks = core::array::from_fn(|i| {
                        f(usize::from(
                            (!narrow || !combine)
                                && self.0.lanes() * block.block_idx + 8 * phase + i
                                    < pool.logical_width,
                        ))
                    });
                    q.base = f(block.global_block_idx - block.block_idx);
                    q.column = f(offsets[&(block.batch_idx, block.matrix_idx)]
                        + block.block_idx * (1 << pool.tail_log_height));
                    if combine {
                        q.weight.copy_from_slice(
                            (block.gamma * if block.active { EF::one() } else { EF::zero() })
                                .as_base_slice(),
                        );
                        q.gamma.copy_from_slice(block.gamma.as_base_slice());
                        let half_index =
                            [block.global_block_idx / HALF, block.global_block_idx % HALF];
                        q.batch_half_index = half_index.map(f);
                        for half in 0..2 {
                            q.batch_half_eq[half]
                                .copy_from_slice(batch_eq[half][half_index[half]].as_base_slice());
                        }
                        q.contribution.copy_from_slice((block.gamma * block.claim).as_base_slice());
                    }
                    let selectors = if !narrow {
                        core.preparation.rho.clone()
                    } else if combine {
                        vec![EF::zero(), core.preparation.rho[0], core.preparation.rho[1]]
                    } else {
                        core.preparation.rho[2..].to_vec()
                    };
                    for i in 0..3 {
                        q.rho[i].copy_from_slice(selectors[i].as_base_slice());
                    }
                    let mut values = [EF::zero(); 8];
                    if narrow && combine {
                        values[..4].copy_from_slice(&partials);
                    } else {
                        values.copy_from_slice(&block.values[8 * phase..8 * phase + 8]);
                    }
                    for i in 0..8 {
                        q.values[i].copy_from_slice(values[i].as_base_slice());
                    }
                    let nodes = interpolate(&values, &selectors);
                    for i in 0..7 {
                        q.nodes[i].copy_from_slice(nodes[i].as_base_slice());
                    }
                    if narrow {
                        let control: &mut ChunkCols<F> = extra.borrow_mut();
                        control.combine = f(usize::from(combine));
                        control.ordinal_bits = bits(if combine { 0 } else { phase });
                        control.tail_demand =
                            f(if combine { 1 << pool.tail_log_height } else { 0 });
                    }
                }
            }
        }
        crate::chips::whir::common::compressed_values(data, width, rows.next_power_of_two())
    }
}

fn interpolate(values: &[EF], rho: &[EF]) -> [EF; 7] {
    let mut nodes = [EF::zero(); 7];
    for i in 0..4 {
        nodes[i] = values[2 * i] + rho[2] * (values[2 * i + 1] - values[2 * i]);
    }
    for i in 4..6 {
        nodes[i] = nodes[2 * (i - 4)] + rho[1] * (nodes[2 * (i - 4) + 1] - nodes[2 * (i - 4)]);
    }
    nodes[6] = nodes[4] + rho[0] * (nodes[5] - nodes[4]);
    nodes
}

#[cfg(test)]
mod narrow_tests {
    use super::*;
    use crate::{
        chips::{
            interaction_full_air::record_check::{check_row, Key},
            whir::compact::{CompactInventory, CompactRecord, WhirTerminal},
        },
        dsl::system::RecursionProofRecord,
    };
    use p3_matrix::Dimensions;
    use pcs::whir::{
        paired::CompactGeometry, MlOpeningContext, PairedBatchKind, PairedBatchLayout,
    };
    use std::collections::BTreeMap;

    fn ext(n: usize) -> EF {
        EF::from_base_fn(|i| f(n + 13 * i))
    }
    fn fixture(width: usize) -> RecursionRecord {
        let dims = vec![
            vec![Dimensions { width: 7, height: 1 }, Dimensions { width: 9, height: 2 }],
            vec![Dimensions { width, height: 1 << 18 }],
            vec![Dimensions { width: 5 * width, height: 1 << 18 }],
        ];
        let layouts = [PairedBatchKind::Preprocessed, PairedBatchKind::Main, PairedBatchKind::P]
            .into_iter()
            .zip(&dims)
            .map(|(k, d)| PairedBatchLayout::with_geometry(k, d, CompactGeometry::APEX).unwrap())
            .collect::<Vec<_>>();
        let active_sources = vec![vec![1], vec![0], vec![0]];
        let values = vec![
            vec![vec![ext(11); 9]],
            vec![(0..width).map(|i| ext(31 + i)).collect()],
            vec![(0..width).map(|i| ext(71 + i)).collect()],
        ];
        let preparation = pcs::whir::paired::paired_preparation_witness::<F, EF>(
            &MlOpeningContext { layouts: layouts.clone(), active_sources: active_sources.clone() },
            &dims,
            &vec![ext(97); 18],
            &values,
            [ext(3), ext(5), ext(7), ext(9), ext(13)],
            [ext(17); pcs::whir::paired::COMPACT_BATCH_EQ_BITS],
        )
        .unwrap();
        let mut proof = RecursionProofRecord::default();
        proof.whir.compact = Some(CompactRecord {
            original_point: vec![ext(97); 18],
            inventory: CompactInventory {
                slots: crate::chips::whir::compact::OriginalSlots::Native,
                layout_slots: vec![0, 1, 2],
                auxiliary: Vec::new(),
                prep: Vec::new(),
                layouts,
                source_chips: Vec::new(),
                active_sources,
                physical_height: 22,
                claim_count: 16 + 2 * width,
            },
            opened_eval_demands: Vec::new(),
            claims_tidx: 0,
            preparation,
            messages: Default::default(),
            challenges: Vec::new(),
            queries: Vec::new(),
            pool_rows: Vec::new(),
            input_values: Vec::new(),
            grouped_rows: Vec::new(),
            terminal: WhirTerminal {
                evaluations: Vec::new(),
                folds: Vec::new(),
                butterflies: Vec::new(),
                codeword: Vec::new(),
            },
        });
        RecursionRecord::from_raw_parts(vec![proof], None)
    }
    fn partials(air: &CorePrefixAir, rows: &[Vec<F>]) -> BTreeMap<Key, F> {
        let mut totals = BTreeMap::<Key, F>::new();
        for row in rows {
            for (k, m) in check_row(air, row, &[]).1 {
                if k.1[0] == 1110 {
                    *totals.entry(k).or_default() += m;
                }
            }
        }
        totals.retain(|_, m| !m.is_zero());
        totals
    }

    #[test]
    fn narrow_prefix_binds_inventory_partials_and_modes() {
        let air = CorePrefixAir(CompactGeometry::APEX, None);
        let chip = prover_core::Chip::<_, F>::new_terminal(air);
        assert_eq!((chip.air.main_width(), chip.num_lookup()), (185, 24));
        assert!(chip.symbolic_builder().get_max_degree() <= 3);
        for width in [1, 7, 8, 9, 31, 32, 33] {
            let record = fixture(width);
            let blocks =
                record.proof_records[0].whir.compact.as_ref().unwrap().preparation.blocks.len();
            let trace = air.generate_trace(&record);
            let rows =
                (0..trace.stored_height()).map(|i| trace.row_slice(i).to_vec()).collect::<Vec<_>>();
            assert_eq!(rows.len(), 5 * blocks);
            let mut columns = F::zero();
            let mut selectors = [F::zero(); 5];
            let mut batch_weights = F::zero();
            for row in &rows {
                let (bad, terms) = check_row(&air, row, &[]);
                assert_eq!(bad, 0);
                for (k, m) in terms {
                    match k.1[0] {
                        1093 => columns -= m,
                        1082 if !m.is_zero() => selectors[k.1[2] as usize] -= m,
                        id if id == CORE_BATCH_EQ_LEAF_SCHEMA.interaction_idx.0 as u32 => {
                            batch_weights -= m
                        }
                        _ => {}
                    }
                }
            }
            assert_eq!(columns, f(16 + 2 * width));
            assert_eq!(
                selectors,
                [f(blocks), f(blocks), f(4 * blocks), f(4 * blocks), f(4 * blocks)]
            );
            assert_eq!(batch_weights, f(2 * blocks));
            assert!(partials(&air, &rows).is_empty());
            let mut reversed = rows.clone();
            reversed.reverse();
            assert!(partials(&air, &reversed).is_empty());
            let mut missing = rows.clone();
            missing.remove(3);
            assert!(!partials(&air, &missing).is_empty());
            let mut duplicate = rows.clone();
            duplicate[3] = duplicate[2].clone();
            assert!(!partials(&air, &duplicate).is_empty());
            let mut wrong = rows.clone();
            let s: &mut ChunkCols<F> = wrong[0][WIDTH..].borrow_mut();
            s.ordinal_bits[0] = F::one();
            assert!(!partials(&air, &wrong).is_empty());
            let mut wrong = rows.clone();
            let q: &mut CorePrefixCols<F> = wrong[0][..WIDTH].borrow_mut();
            q.matrix += F::one();
            assert!(!partials(&air, &wrong).is_empty());
            let mut wrong = rows[4].clone();
            let q: &mut CorePrefixCols<F> = wrong[..WIDTH].borrow_mut();
            q.values[4][0] = F::one();
            assert!(check_row(&air, &wrong, &[]).0 > 0);
            let mut wrong = rows[0].clone();
            let s: &mut ChunkCols<F> = wrong[WIDTH..].borrow_mut();
            s.combine = f(2);
            assert!(check_row(&air, &wrong, &[]).0 > 0);
            for mutation in 0..4 {
                let mut wrong = rows[0].clone();
                let q: &mut CorePrefixCols<F> = wrong[..WIDTH].borrow_mut();
                match mutation {
                    0 => q.masks[0] = f(2),
                    1 => q.rho[1][0] += F::one(),
                    2 => q.tail += F::one(),
                    _ => {
                        let s: &mut ChunkCols<F> = wrong[WIDTH..].borrow_mut();
                        s.tail_demand = F::one();
                    }
                }
                let (gates, terms) = check_row(&air, &wrong, &[]);
                assert!(
                    gates > 0 || terms != check_row(&air, &rows[0], &[]).1,
                    "mutation {mutation} escaped gates and authenticated buses"
                );
            }
            assert_eq!(check_row(&air, &vec![F::zero(); air.main_width()], &[]).0, 0);
        }
    }
}
