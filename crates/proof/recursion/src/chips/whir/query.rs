//! One fixed transcript position per global query. The sampled bits determine
//! every grouped address and terminal projection, including duplicate uses.
use crate::{
    chips::{
        interaction_full_air::RecursionNativeAirBus,
        interaction_registry::{
            CORE_GROUP_OUTPUT_SCHEMA, CORE_GROUP_VALUE_SCHEMA, CORE_INPUT_REQUEST_SCHEMA,
            CORE_INPUT_VALUE_SCHEMA, CORE_QUERY_INFO_SCHEMA, CORE_TERMINAL_VALUE_SCHEMA,
        },
        transcript::bus::TranscriptEventBus,
        RecursionAirRows,
    },
    dsl::system::{RecursionProgram, RecursionRecord},
    seal::config::F,
};
use ::protocol::chip::{ChipIdentity, StaticChip};
use core::borrow::{Borrow, BorrowMut};
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractExtensionField, AbstractField};
use p3_matrix::Matrix;
use prover_core::{
    engine::trace::CompressedMatrix,
    ir::air::{AirSchema, NativeAir, NativeAirBuilder, RowColumn},
};

#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
struct QueryPosition<T> {
    active: T,
    proof: T,
    query: T,
}
const PREP: usize = QueryPosition::<u8>::width();
#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct CoreQueryCols<T> {
    pub active: T,
    pub heights: [T; 20],
    pub queries_tidx: T,
    pub bits: [T; 24],
    pub rows: [T; 6],
    pub positions: [T; 6],
    pub terminal_index: T,
    pub values: [[T; 5]; 7],
}
const WIDTH: usize = CoreQueryCols::<u8>::width();
const _: () = assert!(WIDTH <= 96);
fn f(i: usize) -> F {
    F::from_canonical_usize(i)
}
fn c<AB: NativeAirBuilder>(i: usize) -> AB::VarMaybeExt {
    AB::VarMaybeExt::from(AB::F::from_canonical_usize(i))
}
fn height_for(contexts: usize) -> usize {
    (contexts * prover_core::protocol::COMPACT_NUM_QUERIES).next_power_of_two()
}
fn geometry(contexts: usize) -> Vec<QueryPosition<F>> {
    (0..contexts)
        .flat_map(|proof| {
            (0..prover_core::protocol::COMPACT_NUM_QUERIES).map(move |query| QueryPosition {
                active: F::one(),
                proof: f(proof),
                query: f(query),
            })
        })
        .collect()
}
fn height_value<AB: NativeAirBuilder>(
    q: &CoreQueryCols<AB::VarMaybeExt>,
    value: impl Fn(usize) -> usize,
) -> AB::VarMaybeExt {
    (3..=22).fold(AB::zero_maybe(), |v, h| {
        v + q.heights[h - 3].clone() * AB::F::from_canonical_usize(value(h))
    })
}
fn index<AB: NativeAirBuilder>(
    q: &CoreQueryCols<AB::VarMaybeExt>,
    skip: usize,
    count: usize,
) -> AB::VarMaybeExt {
    (0..count).fold(AB::zero_maybe(), |v, bit| {
        v + q.bits[skip + bit].clone() * AB::F::from_canonical_usize(1 << bit)
    })
}
fn live<AB: NativeAirBuilder>(q: &CoreQueryCols<AB::VarMaybeExt>, group: usize) -> AB::VarMaybeExt {
    (7 + 3 * group..=22).fold(AB::zero_maybe(), |v, h| v + q.heights[h - 3].clone())
}
fn denominators<AB: NativeAirBuilder<F = F>>(
    b: &AB,
    p: &QueryPosition<AB::VarMaybeExt>,
    q: &CoreQueryCols<AB::VarMaybeExt>,
) -> Vec<AB::VarExt> {
    let bus = |schema, fields| {
        RecursionNativeAirBus::new(schema).denominator_for_proof(b, p.proof.clone(), fields)
    };
    let h = height_value::<AB>(q, |h| h);
    let bits = height_value::<AB>(q, |h| h.min(6));
    let mut result = vec![
        bus(CORE_QUERY_INFO_SCHEMA, vec![h.clone(), bits.clone(), q.queries_tidx.clone()]),
        TranscriptEventBus::new().event(
            b,
            p.proof.clone(),
            q.queries_tidx.clone() + p.query.clone(),
            c::<AB>(2),
            h.clone() + c::<AB>(2),
            index::<AB>(q, 0, 24),
        ),
    ];
    let mut input = vec![index::<AB>(q, 0, 24)];
    input.extend(q.values[0].iter().cloned());
    result.push(bus(CORE_INPUT_VALUE_SCHEMA, input));
    for group in 0..6 {
        let mut value = vec![c::<AB>(group), q.rows[group].clone(), q.positions[group].clone()];
        value.extend(q.values[group].iter().cloned());
        result.push(bus(CORE_GROUP_VALUE_SCHEMA, value));
        let mut output = vec![c::<AB>(group), q.rows[group].clone()];
        output.extend(q.values[group + 1].iter().cloned());
        result.push(bus(CORE_GROUP_OUTPUT_SCHEMA, output));
    }
    let mut terminal = vec![c::<AB>(1), bits, q.terminal_index.clone()];
    terminal.extend(q.values[6].iter().cloned());
    result.push(bus(CORE_TERMINAL_VALUE_SCHEMA, terminal));
    result.push(bus(CORE_INPUT_REQUEST_SCHEMA, vec![index::<AB>(q, 0, 24), h]));
    result
}
#[derive(Clone, Copy, Debug)]
pub struct CoreQueryAir {
    contexts: usize,
}
impl Default for CoreQueryAir {
    fn default() -> Self {
        Self { contexts: crate::chips::whir::CORE_SOURCE_CONTEXT_CAPACITY }
    }
}
impl CoreQueryAir {
    pub(crate) fn contexts(&self) -> usize {
        self.contexts
    }
    pub fn with_contexts(mut self, contexts: usize) -> Self {
        assert!(contexts > 0 && contexts <= crate::chips::whir::CORE_SOURCE_CONTEXT_CAPACITY);
        self.contexts = contexts;
        self
    }
}
impl BaseAir<F> for CoreQueryAir {
    fn width(&self) -> usize {
        WIDTH
    }
}
impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for CoreQueryAir {
    fn width(&self) -> usize {
        WIDTH
    }
    fn required_max_beta_power(&self) -> usize {
        13
    }
    fn build(&self, b: &mut AB) {
        {
            let p: &QueryPosition<AB::VarMaybeExt> = b.preprocessed().borrow();
            let q: &CoreQueryCols<AB::VarMaybeExt> = b.main().borrow();
            for d in denominators(b, p, q) {
                b.retain_precomputed(d);
            }
        }
        {
            let reserved = b.project_columns(
                (0..PREP).map(RowColumn::Prep).chain((0..WIDTH).map(RowColumn::Main)),
            );
            let row = reserved.row_slice(0);
            let q: &CoreQueryCols<AB::VarMaybeExt> = row.as_ref()[PREP..].borrow();
            for _ in 0..3 {
                b.recv(q.active.clone());
            }
            for group in 0..6 {
                let mult = live::<AB>(q, group);
                b.recv(mult.clone());
                b.recv(mult);
            }
            b.recv(q.active.clone());
            b.send(q.active.clone());
        }
        {
            let reserved = b.project_columns(
                (0..PREP).map(RowColumn::Prep).chain((0..WIDTH).map(RowColumn::Main)),
            );
            let row = reserved.row_slice(0);
            let p: &QueryPosition<AB::VarMaybeExt> = row.as_ref()[..PREP].borrow();
            let q: &CoreQueryCols<AB::VarMaybeExt> = row.as_ref()[PREP..].borrow();
            let one = AB::one_maybe();
            let boolean =
                |b: &mut AB, v: AB::VarMaybeExt| b.assert_zero(v.clone() * (v - one.clone()));
            boolean(b, q.active.clone());
            b.assert_zero(q.active.clone() * (one.clone() - p.active.clone()));
            let mut total = AB::zero_maybe();
            for flag in &q.heights {
                boolean(b, flag.clone());
                total = total + flag.clone();
            }
            b.assert_eq(total, q.active.clone());
            for bit in 0..24 {
                boolean(b, q.bits[bit].clone());
                if bit >= 5 {
                    let forbidden =
                        q.heights[..bit - 4].iter().cloned().fold(AB::zero_maybe(), |a, h| a + h);
                    b.assert_zero(forbidden * q.bits[bit].clone());
                }
            }
            for group in 0..6 {
                let mut row = AB::zero_maybe();
                let mut position = AB::zero_maybe();
                for h in 7 + 3 * group..=22 {
                    let folds = (h - 6 - 3 * group).min(3);
                    row = row
                        + q.heights[h - 3].clone()
                            * index::<AB>(q, 3 * group + folds, 24 - 3 * group - folds);
                    position =
                        position + q.heights[h - 3].clone() * index::<AB>(q, 3 * group, folds);
                }
                b.assert_eq(q.rows[group].clone(), row);
                b.assert_eq(q.positions[group].clone(), position);
            }
            let terminal = (3..=22).fold(AB::zero_maybe(), |v, h| {
                let skip = h - h.min(6);
                v + q.heights[h - 3].clone() * index::<AB>(q, skip, 24 - skip)
            });
            b.assert_eq(q.terminal_index.clone(), terminal);
            for group in 0..6 {
                let close = q.active.clone() - live::<AB>(q, group);
                for limb in 0..5 {
                    b.assert_zero(
                        close.clone()
                            * (q.values[group + 1][limb].clone() - q.values[group][limb].clone()),
                    );
                }
            }
        }
    }
}
impl AirSchema<F> for CoreQueryAir {
    fn identity(&self) -> ChipIdentity {
        ChipIdentity::Static(StaticChip::WhirQuery)
    }
    fn preprocessed_width(&self) -> usize {
        PREP
    }
}

impl RecursionAirRows for CoreQueryAir {
    fn preprocessed_num_rows(&self, _: &RecursionProgram<F>, _: usize) -> Option<usize> {
        Some(height_for(self.contexts))
    }

    fn generate_preprocessed_trace(&self, _: &RecursionProgram<F>) -> Option<CompressedMatrix<F>> {
        let rows = geometry(self.contexts);
        let mut data = vec![F::zero(); rows.len() * PREP];
        for (dst, p) in data.chunks_exact_mut(PREP).zip(rows) {
            *<[_] as BorrowMut<QueryPosition<F>>>::borrow_mut(dst) = p;
        }
        Some(crate::chips::whir::common::compressed_values(data, PREP, height_for(self.contexts)))
    }

    fn included(&self, r: &RecursionRecord) -> bool {
        r.proof_records.iter().any(|p| p.whir.compact.is_some())
    }

    fn num_rows(&self, _: &RecursionRecord) -> Option<usize> {
        Some(height_for(self.contexts))
    }

    fn generate_trace(&self, r: &RecursionRecord) -> CompressedMatrix<F> {
        let populated = r
            .proof_records
            .iter()
            .filter(|p| p.whir.compact.is_some())
            .map(|p| prover_core::protocol::COMPACT_NUM_QUERIES * (p.proof_idx + 1))
            .max()
            .unwrap_or(0);
        let mut data = vec![F::zero(); populated * WIDTH];
        for proof in &r.proof_records {
            let Some(core) = &proof.whir.compact else {
                continue;
            };
            let h = core.inventory.physical_height;
            let schedule = core.inventory.transcript(prover_core::protocol::COMPACT_NUM_QUERIES);
            let by_group = core
                .grouped_rows
                .iter()
                .map(|row| ((row.group, row.index), row))
                .collect::<std::collections::BTreeMap<_, _>>();
            for (ordinal, &query) in core.queries.iter().enumerate() {
                let dst = (proof.proof_idx * prover_core::protocol::COMPACT_NUM_QUERIES + ordinal)
                    * WIDTH;
                let q: &mut CoreQueryCols<F> = data[dst..dst + WIDTH].borrow_mut();
                q.active = F::one();
                q.heights[h - 3] = F::one();
                q.queries_tidx = f(core.claims_tidx + schedule.queries_offset);
                q.bits = core::array::from_fn(|i| f((query >> i) & 1));
                q.values[0].copy_from_slice(core.input_values[ordinal].as_base_slice());
                let mut consumed = 0;
                for (group, event) in schedule.roots.iter().enumerate() {
                    let row = by_group[&(group, query >> (consumed + event.folding_bits))];
                    let position = (query >> consumed) & ((1 << event.folding_bits) - 1);
                    q.rows[group] = f(row.index);
                    q.positions[group] = f(position);
                    q.values[group + 1]
                        .copy_from_slice(row.folds.last().unwrap().value.as_base_slice());
                    consumed += event.folding_bits;
                }
                q.terminal_index = f(query >> consumed);
                let last = schedule.roots.len();
                let final_value = q.values[last];
                q.values[last + 1..].fill(final_value);
            }
        }
        crate::chips::whir::common::compressed_values(data, WIDTH, height_for(self.contexts))
    }
}
