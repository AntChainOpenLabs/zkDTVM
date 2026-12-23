//! Bounded compact Core terminal circuit. Fixed preprocessing supplies the
//! entire small butterfly/fold geometry; host indices and twiddles are never
//! accepted as circuit parameters. Both networks read the same Observe rows.
use crate::{
    chips::{
        interaction_full_air::RecursionNativeAirBus,
        interaction_registry::{
            CORE_PCS_GEOMETRY_SCHEMA, CORE_ROUND_CHALLENGE_SCHEMA, CORE_TERMINAL_COVERAGE_SCHEMA,
            CORE_TERMINAL_GEOMETRY_SCHEMA, CORE_TERMINAL_SIZE_SCHEMA, CORE_TERMINAL_VALUE_SCHEMA,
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
use p3_field::{AbstractField, TwoAdicField};
use p3_matrix::Matrix;
use prover_core::{
    engine::trace::CompressedMatrix,
    ir::air::{AirSchema, NativeAir, NativeAirBuilder, RowColumn},
};

#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct Geometry<T> {
    pub f: T,
    pub ordinal: T,
    pub operations: T,
    pub absorb: T,
    pub fold: T,
    pub butterfly: T,
    pub input_namespace: T,
    pub first: T,
    pub last: T,
    pub stage: T,
    pub left: T,
    pub right: T,
    pub left_input: T,
    pub right_input: T,
    pub twiddle: T,
    pub query_output: T,
    pub left_fixed_mult: T,
    pub right_fixed_mult: T,
}
const PREP: usize = Geometry::<u8>::width();

#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct TerminalCols<T> {
    pub active: T,
    pub header: T,
    pub proof: T,
    pub geometry: Geometry<T>,
    pub height: T,
    pub terminal_tidx: T,
    pub left: [T; 5],
    pub right: [T; 5],
    pub left_out: [T; 5],
    pub right_out: [T; 5],
    pub r: [T; 5],
    pub left_demand: T,
    pub right_demand: T,
}

fn core_terminal_mults<T: AbstractField + From<F> + core::ops::Mul<F, Output = T>>(
    g: &Geometry<T>,
    q: &TerminalCols<T>,
) -> Vec<(bool, T)> {
    let mut out = Vec::with_capacity(17);
    let inputs = g.fold.clone() + g.butterfly.clone();
    out.push((false, inputs.clone()));
    out.push((false, inputs));
    out.push((true, q.left_demand.clone()));
    out.push((true, q.right_demand.clone()));
    out.push((false, q.header.clone()));
    out.push((false, g.fold.clone()));
    for _ in 0..5 {
        out.push((false, g.absorb.clone()));
    }
    let op = q.active.clone() - q.header.clone();
    out.push((false, op.clone()));
    out.push((false, q.header.clone()));
    out.push((true, q.header.clone()));
    out.push((false, q.header.clone()));
    out.push((false, op.clone()));
    out.push((true, op));
    out
}

const WIDTH: usize = TerminalCols::<u8>::width();
const _: () = assert!(WIDTH <= 51);

fn c<AB: NativeAirBuilder>(v: usize) -> AB::VarMaybeExt {
    AB::VarMaybeExt::from(AB::F::from_canonical_usize(v))
}
fn f(v: usize) -> F {
    F::from_canonical_usize(v)
}
fn reverse(i: usize, n: usize) -> usize {
    i.reverse_bits() >> (usize::BITS as usize - n)
}

/// Immutable geometry is shared across child identities and covers all f=3..6.
pub fn geometry() -> &'static [Geometry<F>] {
    static TABLE: std::sync::LazyLock<Vec<Geometry<F>>> = std::sync::LazyLock::new(|| {
        let mut rows = Vec::with_capacity((3..=6).map(operation_count).sum());
        for bits in 3..=6 {
            let start = rows.len();
            let len = 1usize << bits;
            for i in 0..len {
                rows.push(Geometry {
                    ordinal: F::zero(),
                    operations: F::zero(),
                    f: f(bits),
                    absorb: F::one(),
                    fold: F::zero(),
                    butterfly: F::zero(),
                    input_namespace: F::zero(),
                    first: F::zero(),
                    last: F::zero(),
                    stage: F::zero(),
                    left: f(i),
                    right: F::zero(),
                    left_input: f(i),
                    right_input: F::zero(),
                    twiddle: F::one(),
                    query_output: F::zero(),
                    left_fixed_mult: f(5),
                    right_fixed_mult: F::zero(),
                });
            }
            for stage in 0..bits {
                for i in 0..len >> (stage + 1) {
                    rows.push(Geometry {
                        ordinal: F::zero(),
                        operations: F::zero(),
                        f: f(bits),
                        absorb: F::zero(),
                        fold: F::one(),
                        butterfly: F::zero(),
                        input_namespace: F::zero(),
                        first: F::zero(),
                        last: f(usize::from(stage + 1 == bits)),
                        stage: f(stage),
                        left: f(i),
                        right: F::zero(),
                        left_input: f(2 * i),
                        right_input: f(2 * i + 1),
                        twiddle: F::one(),
                        query_output: F::zero(),
                        left_fixed_mult: F::one(),
                        right_fixed_mult: F::zero(),
                    });
                }
            }
            let size = len * 4;
            let generator = F::two_adic_generator(bits + 2);
            for stage in 0..bits {
                let block_bits = stage + 2;
                let block_size = size >> block_bits;
                let half = block_size / 2;
                for block in 0..1 << block_bits {
                    let twiddle = generator
                        .exp_u64((reverse(block, block_bits) << (bits - stage - 1)) as u64);
                    for offset in 0..half {
                        let left = block * block_size + offset;
                        let right = left + half;
                        rows.push(Geometry {
                            ordinal: F::zero(),
                            operations: F::zero(),
                            f: f(bits),
                            absorb: F::zero(),
                            fold: F::zero(),
                            butterfly: F::one(),
                            input_namespace: f(usize::from(stage != 0)),
                            first: f(usize::from(stage == 0)),
                            last: f(usize::from(stage + 1 == bits)),
                            stage: f(stage),
                            left: f(left),
                            right: f(right),
                            left_input: f(if stage == 0 { left % len } else { left }),
                            right_input: f(if stage == 0 { right % len } else { right }),
                            twiddle,
                            query_output: f(usize::from(stage + 1 == bits)),
                            left_fixed_mult: f(usize::from(stage + 1 != bits)),
                            right_fixed_mult: f(usize::from(stage + 1 != bits)),
                        });
                    }
                }
            }
            let operations = rows.len() - start;
            assert_eq!(operations, operation_count(bits));
            for (ordinal, row) in rows[start..].iter_mut().enumerate() {
                row.ordinal = f(ordinal);
                row.operations = f(operations);
            }
        }
        rows
    });
    &TABLE
}

fn operations(bits: usize) -> &'static [Geometry<F>] {
    let start: usize = (3..bits).map(operation_count).sum();
    &geometry()[start..start + operation_count(bits)]
}

#[derive(Clone, Copy, Debug)]
pub struct CoreTerminalAir;
impl BaseAir<F> for CoreTerminalAir {
    fn width(&self) -> usize {
        WIDTH
    }
}

fn denominators<AB: NativeAirBuilder<F = F>>(
    b: &AB,
    g: &Geometry<AB::VarMaybeExt>,
    q: &TerminalCols<AB::VarMaybeExt>,
) -> Vec<AB::VarExt> {
    let bus = RecursionNativeAirBus::new(CORE_TERMINAL_VALUE_SCHEMA);
    let value = |namespace, stage, index, limbs: &[AB::VarMaybeExt; 5]| {
        let mut payload = vec![namespace, stage, index];
        payload.extend(limbs.iter().cloned());
        bus.denominator_for_proof(b, q.proof.clone(), payload)
    };
    let input_namespace = g.input_namespace.clone();
    let mut result = vec![
        value(input_namespace.clone(), g.stage.clone(), g.left_input.clone(), &q.left),
        value(input_namespace, g.stage.clone(), g.right_input.clone(), &q.right),
        value(
            g.butterfly.clone(),
            g.stage.clone() + AB::one_maybe() - g.absorb.clone(),
            g.left.clone(),
            &q.left_out,
        ),
        value(AB::one_maybe(), g.stage.clone() + AB::one_maybe(), g.right.clone(), &q.right_out),
        RecursionNativeAirBus::new(CORE_PCS_GEOMETRY_SCHEMA).denominator_for_proof(
            b,
            q.proof.clone(),
            [q.height.clone(), g.f.clone(), q.terminal_tidx.clone()],
        ),
    ];
    let mut challenge = vec![q.height.clone() - g.f.clone() + g.stage.clone()];
    challenge.extend(q.r.iter().cloned());
    result.push(RecursionNativeAirBus::new(CORE_ROUND_CHALLENGE_SCHEMA).denominator_for_proof(
        b,
        q.proof.clone(),
        challenge,
    ));
    for i in 0..5 {
        result.push(TranscriptEventBus::new().denominator(
            b,
            q.proof.clone(),
            q.terminal_tidx.clone() + g.left.clone() * f(5) + c::<AB>(i),
            AB::zero_maybe(),
            q.left_out[i].clone(),
        ));
    }
    result.push(
        RecursionNativeAirBus::new(CORE_TERMINAL_GEOMETRY_SCHEMA)
            .denominator(b, geometry_fields(g)),
    );
    result.push(
        RecursionNativeAirBus::new(CORE_TERMINAL_SIZE_SCHEMA)
            .denominator(b, [g.f.clone(), g.operations.clone()]),
    );
    let coverage = |ordinal| {
        RecursionNativeAirBus::new(CORE_TERMINAL_COVERAGE_SCHEMA).denominator_for_proof(
            b,
            q.proof.clone(),
            [q.height.clone(), g.f.clone(), q.terminal_tidx.clone(), ordinal],
        )
    };
    result.push(coverage(AB::zero_maybe()));
    result.push(coverage(g.operations.clone()));
    result.push(coverage(g.ordinal.clone()));
    result.push(coverage(g.ordinal.clone() + AB::one_maybe()));
    result
}

fn geometry_fields<T: Clone>(g: &Geometry<T>) -> Vec<T> {
    vec![
        g.f.clone(),
        g.ordinal.clone(),
        g.operations.clone(),
        g.absorb.clone(),
        g.fold.clone(),
        g.butterfly.clone(),
        g.input_namespace.clone(),
        g.first.clone(),
        g.last.clone(),
        g.stage.clone(),
        g.left.clone(),
        g.right.clone(),
        g.left_input.clone(),
        g.right_input.clone(),
        g.twiddle.clone(),
        g.query_output.clone(),
        g.left_fixed_mult.clone(),
        g.right_fixed_mult.clone(),
    ]
}

impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for CoreTerminalAir {
    fn width(&self) -> usize {
        WIDTH
    }
    fn required_max_beta_power(&self) -> usize {
        19
    }
    fn build(&self, b: &mut AB) {
        {
            let q: &TerminalCols<AB::VarMaybeExt> = b.main().borrow();
            let g = &q.geometry;
            let values = denominators(b, g, q);
            for d in values {
                b.retain_precomputed(d);
            }
        }
        {
            let r = b.project_columns((0..WIDTH).map(RowColumn::Main));
            let row = r.row_slice(0);
            let q: &TerminalCols<AB::VarMaybeExt> = row.as_ref().borrow();
            let g = &q.geometry;
            for (send, m) in core_terminal_mults(g, q) {
                if send {
                    b.send(m.clone());
                } else {
                    b.recv(m.clone());
                }
            }
        }
        {
            let reserved = b.project_columns((0..WIDTH).map(RowColumn::Main));
            let row = reserved.row_slice(0);
            let q: &TerminalCols<AB::VarMaybeExt> = row.as_ref().borrow();
            let g = &q.geometry;
            let one = AB::one_maybe();
            b.assert_zero(q.active.clone() * (q.active.clone() - one.clone()));
            for flag in [&q.header, &g.absorb, &g.fold, &g.butterfly] {
                b.assert_zero(flag.clone() * (flag.clone() - one.clone()));
            }
            b.assert_eq(
                q.header.clone() + g.absorb.clone() + g.fold.clone() + g.butterfly.clone(),
                q.active.clone(),
            );
            let left = AB::pack_ext_limbs(&q.left);
            let right = AB::pack_ext_limbs(&q.right);
            let out = AB::pack_ext_limbs(&q.left_out);
            let right_out = AB::pack_ext_limbs(&q.right_out);
            let r = AB::pack_ext_limbs(&q.r);
            b.assert_zero_ext(
                (out.clone() - left.clone() - r * (right.clone() - left.clone())) * g.fold.clone(),
            );
            let delta = (right - left.clone()) * g.twiddle.clone();
            b.assert_zero_ext((out - left.clone() - delta.clone()) * g.butterfly.clone());
            b.assert_zero_ext((right_out - left + delta) * g.butterfly.clone());
            for (side, demand) in [&q.left_demand, &q.right_demand].into_iter().enumerate() {
                let active = q.active.clone() - q.header.clone();
                let slack = c::<AB>(prover_core::protocol::COMPACT_NUM_QUERIES) * active.clone()
                    - demand.clone();
                for value in [demand.clone(), slack] {
                    crate::chips::primitives::bus::RangeCheckerBus::check_byte(
                        b,
                        value,
                        active.clone(),
                    );
                }
                let fixed =
                    if side == 0 { g.left_fixed_mult.clone() } else { g.right_fixed_mult.clone() };
                b.assert_zero(
                    (one.clone() - g.query_output.clone())
                        * (demand.clone() - q.active.clone() * fixed),
                );
            }
        }
    }
}

impl AirSchema<F> for CoreTerminalAir {
    fn identity(&self) -> ChipIdentity {
        ChipIdentity::Static(StaticChip::WhirTerminal)
    }
}

impl RecursionAirRows for CoreTerminalAir {
    fn num_rows(&self, input: &RecursionRecord) -> Option<usize> {
        Some(
            input
                .proof_records
                .iter()
                .filter_map(|p| p.whir.compact.as_ref())
                .map(|c| 1 + operation_count(c.terminal.evaluations.len().ilog2() as usize))
                .sum::<usize>()
                .max(2)
                .next_power_of_two(),
        )
    }

    fn included(&self, record: &RecursionRecord) -> bool {
        record.proof_records.iter().any(|p| p.whir.compact.is_some())
    }

    fn generate_trace(&self, input: &RecursionRecord) -> CompressedMatrix<F> {
        use p3_field::{AbstractExtensionField, PrimeField32};
        let planned = self.num_rows(input).unwrap();
        let populated = input
            .proof_records
            .iter()
            .filter_map(|p| p.whir.compact.as_ref())
            .map(|c| 1 + operation_count(c.terminal.evaluations.len().ilog2() as usize))
            .sum::<usize>();
        let mut values = vec![F::zero(); populated * WIDTH];
        let mut dst = values.chunks_exact_mut(WIDTH);
        for proof in &input.proof_records {
            let Some(core) = &proof.whir.compact else {
                continue;
            };
            let bits = core.terminal.evaluations.len().ilog2() as usize;
            let height = f(core.inventory.physical_height);
            let tidx =
                f(core.claims_tidx + core.inventory.transcript(core.queries.len()).terminal_offset);
            let header: &mut TerminalCols<F> = dst.next().unwrap().borrow_mut();
            header.active = F::one();
            header.header = F::one();
            header.proof = f(proof.proof_idx);
            header.height = height;
            header.terminal_tidx = tidx;
            header.geometry.f = f(bits);
            header.geometry.operations = f(operation_count(bits));

            let query_counts = query_counts(core, bits);
            for g in operations(bits) {
                let q: &mut TerminalCols<F> = dst.next().unwrap().borrow_mut();
                q.active = F::one();
                q.proof = f(proof.proof_idx);
                q.height = height;
                q.terminal_tidx = tidx;
                q.geometry = g.clone();
                let stage = g.stage.as_canonical_u32() as usize;
                let left = g.left.as_canonical_u32() as usize;
                let [left_demand, right_demand] = operation_demands(g, &query_counts);
                if g.absorb == F::one() {
                    q.left_out.copy_from_slice(core.terminal.evaluations[left].as_base_slice());
                } else if g.fold == F::one() {
                    let len = core.terminal.evaluations.len();
                    let r = &core.terminal.folds[len - (len >> stage) + left];
                    q.left.copy_from_slice(r.left.as_base_slice());
                    q.right.copy_from_slice(r.right.as_base_slice());
                    q.left_out.copy_from_slice(r.value.as_base_slice());
                    q.r.copy_from_slice(r.challenge.as_base_slice());
                } else {
                    let size = core.terminal.codeword.len();
                    let block_size = size >> (stage + 2);
                    let r = &core.terminal.butterflies[stage * (size / 2)
                        + (left / block_size) * (block_size / 2)
                        + left % block_size];
                    q.left.copy_from_slice(r.left.as_base_slice());
                    q.right.copy_from_slice(r.right.as_base_slice());
                    q.left_out.copy_from_slice(r.left_out.as_base_slice());
                    q.right_out.copy_from_slice(r.right_out.as_base_slice());
                }
                q.left_demand = f(left_demand);
                q.right_demand = f(right_demand);
            }
        }
        crate::chips::whir::common::compressed_values(values, WIDTH, planned)
    }
}

pub(crate) fn operation_count(bits: usize) -> usize {
    2 * (1usize << bits) - 1 + bits * (1usize << (bits + 1))
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CoreTerminalGeometryAir {
    regional: bool,
}
impl CoreTerminalGeometryAir {
    pub(crate) fn is_regional(&self) -> bool {
        self.regional
    }
    pub(crate) const STANDALONE: Self = Self { regional: false };
    pub(crate) const REGIONAL: Self = Self { regional: true };
    const fn count_bits(self) -> usize {
        self.count_bound().ilog2() as usize + 1
    }
    const fn count_bound(self) -> usize {
        if self.regional {
            prover_core::schema::composite::MAX_FRAGMENTS
                * crate::readers::reader::regional::CONTEXTS
        } else {
            crate::chips::whir::CORE_SOURCE_CONTEXT_CAPACITY
        }
    }
}

pub(crate) fn terminal_size_demand(record: &RecursionRecord) -> [usize; 4] {
    let mut counts = [0; 4];
    for context in record.proof_records.iter().filter_map(|p| p.whir.compact.as_ref()) {
        counts[context.terminal.evaluations.len().ilog2() as usize - 3] += 1;
    }
    counts
}
impl BaseAir<F> for CoreTerminalGeometryAir {
    fn width(&self) -> usize {
        2 + 4 * self.count_bits()
    }
}
impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for CoreTerminalGeometryAir {
    fn width(&self) -> usize {
        BaseAir::<F>::width(self)
    }
    fn required_max_beta_power(&self) -> usize {
        19
    }
    fn build(&self, b: &mut AB) {
        {
            let g: &Geometry<AB::VarMaybeExt> = b.preprocessed().borrow();
            let denoms = [
                RecursionNativeAirBus::new(CORE_TERMINAL_GEOMETRY_SCHEMA)
                    .denominator(b, geometry_fields(g)),
                RecursionNativeAirBus::new(CORE_TERMINAL_SIZE_SCHEMA)
                    .denominator(b, [g.f.clone(), g.operations.clone()]),
            ];
            for d in denoms {
                b.retain_precomputed(d);
            }
        }
        {
            let r = b.project_columns({
                (0..PREP)
                    .map(RowColumn::Prep)
                    .chain((0..BaseAir::<F>::width(self)).map(RowColumn::Main))
            });
            let row = r.row_slice(0);
            b.send(row[PREP].clone());
            b.send(row[PREP + 1].clone());
        }
        {
            let r = b.project_columns({
                (0..PREP)
                    .map(RowColumn::Prep)
                    .chain((0..BaseAir::<F>::width(self)).map(RowColumn::Main))
            });
            let row = r.row_slice(0);
            let g: &Geometry<AB::VarMaybeExt> = row.as_ref()[..PREP].borrow();
            let q = &row.as_ref()[PREP..];
            let bits = self.count_bits();
            let active = g.absorb.clone() + g.fold.clone() + g.butterfly.clone();
            for i in 0..2 {
                let mut count = AB::zero_maybe();
                let mut slack = AB::zero_maybe();
                for bit in 0..bits {
                    let bit_value = &q[2 + i * bits + bit];
                    let slack_value = &q[2 + (i + 2) * bits + bit];
                    for v in [bit_value, slack_value] {
                        b.assert_zero(v.clone() * (v.clone() - AB::one_maybe()));
                    }
                    count = count + bit_value.clone() * f(1 << bit);
                    slack = slack + slack_value.clone() * f(1 << bit);
                }
                b.assert_eq(q[i].clone(), count);
                b.assert_eq(q[i].clone() + slack, active.clone() * f(self.count_bound()));
            }
            b.assert_zero(q[1].clone() * (AB::one_maybe() - g.absorb.clone()));
            b.assert_zero(q[1].clone() * g.left.clone());
        }
    }
}
impl AirSchema<F> for CoreTerminalGeometryAir {
    fn identity(&self) -> ChipIdentity {
        if self.regional {
            ChipIdentity::Static(StaticChip::BridgeTerminalGeometry)
        } else {
            ChipIdentity::Static(StaticChip::WhirTerminalGeometry)
        }
    }
    fn preprocessed_width(&self) -> usize {
        PREP
    }
}

impl RecursionAirRows for CoreTerminalGeometryAir {
    fn preprocessed_num_rows(&self, _: &RecursionProgram<F>, _: usize) -> Option<usize> {
        Some(2048)
    }

    fn generate_preprocessed_trace(&self, _: &RecursionProgram<F>) -> Option<CompressedMatrix<F>> {
        let table = geometry();
        let mut values = vec![F::zero(); table.len() * PREP];
        for (dst, g) in values.chunks_exact_mut(PREP).zip(table) {
            *<[_] as BorrowMut<Geometry<F>>>::borrow_mut(dst) = g.clone();
        }
        Some(crate::chips::whir::common::compressed_values(values, PREP, 2048))
    }

    fn included(&self, input: &RecursionRecord) -> bool {
        if self.regional {
            input.regional_terminal_demand != [0; 4]
        } else {
            input.proof_records.iter().any(|p| p.whir.compact.is_some())
        }
    }

    fn num_rows(&self, _: &RecursionRecord) -> Option<usize> {
        Some(2048)
    }

    fn generate_trace(&self, input: &RecursionRecord) -> CompressedMatrix<F> {
        let counts = if self.regional {
            input.regional_terminal_demand
        } else {
            terminal_size_demand(input)
        };
        let table = geometry();
        let width = BaseAir::<F>::width(self);
        let bits = self.count_bits();
        let mut values = vec![F::zero(); table.len() * width];
        for (dst, g) in values.chunks_exact_mut(width).zip(table) {
            use p3_field::PrimeField32;
            let count = counts[g.f.as_canonical_u32() as usize - 3];
            let n = [count, if g.ordinal == F::zero() { count } else { 0 }];
            dst[..2].copy_from_slice(&n.map(f));
            for (i, n) in n.into_iter().enumerate() {
                let slack = self.count_bound() - n;
                for j in 0..bits {
                    dst[2 + i * bits + j] = f((n >> j) & 1);
                    dst[2 + (i + 2) * bits + j] = f((slack >> j) & 1);
                }
            }
        }
        crate::chips::whir::common::compressed_values(values, width, 2048)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chips::interaction_full_air::record_check::check_row;
    use p3_field::{Field, PrimeField32};

    #[test]
    fn immutable_geometry_and_coverage_cannot_skip_or_cross_children() {
        let table = geometry();
        assert_eq!(table.len(), 1500);
        for bits in 3..=6 {
            let rows = table.iter().filter(|g| g.f == f(bits)).collect::<Vec<_>>();
            assert_eq!(rows.len(), operation_count(bits));
            let mut coverage = std::collections::BTreeMap::new();
            let mut data_edges = std::collections::BTreeMap::new();
            // Use a zero table/challenge to exercise every network edge without
            // borrowing the native terminal generator's arithmetic.
            let mut all = Vec::new();
            let mut header = vec![F::zero(); WIDTH];
            let q: &mut TerminalCols<F> = header.as_mut_slice().borrow_mut();
            q.active = F::one();
            q.header = F::one();
            q.proof = f(7);
            q.height = f(12);
            q.terminal_tidx = f(19);
            q.geometry.f = f(bits);
            q.geometry.operations = f(rows.len());

            all.push(header);
            for (ordinal, g) in rows.iter().enumerate() {
                assert_eq!(g.ordinal.as_canonical_u32() as usize, ordinal);
                assert_eq!(g.operations, f(rows.len()));
                let mut row = vec![F::zero(); WIDTH];
                let q: &mut TerminalCols<F> = row.as_mut_slice().borrow_mut();
                q.active = F::one();
                q.proof = f(7);
                q.height = f(12);
                q.terminal_tidx = f(19);
                q.geometry = (*g).clone();
                q.left_demand = g.left_fixed_mult;
                q.right_demand = g.right_fixed_mult;
                assert_eq!(check_row(&CoreTerminalAir, &row, &[]).0, 0);
                all.push(row);
            }
            for row in &all {
                let (bad, terms) = check_row(&CoreTerminalAir, row, &[]);
                assert_eq!(bad, 0);
                for (k, m) in terms {
                    if k.1[0] == 1109 {
                        *coverage.entry(k).or_insert(F::zero()) += m;
                    } else if k.1[0] == 1062 {
                        *data_edges.entry(k).or_insert(F::zero()) += m;
                    }
                }
            }
            assert!(coverage.values().all(|m| m.is_zero()));
            // The only unmatched data edge is the final MLE scalar consumed
            // by CoreRound. Query demand is zero in this isolated test.
            assert_eq!(data_edges.values().filter(|m| !m.is_zero()).count(), 1);
            let mut borrowed_table = all[1].clone();
            let q: &mut TerminalCols<F> = borrowed_table.as_mut_slice().borrow_mut();
            q.left_out[1] += F::one();
            let (bad, changed) = check_row(&CoreTerminalAir, &borrowed_table, &[]);
            assert_eq!(bad, 0, "absorption reaches the shared terminal-data edge");
            let original = check_row(&CoreTerminalAir, &all[1], &[]).1;
            let mut delta = std::collections::BTreeMap::new();
            for (terms, sign) in [(original, -F::one()), (changed, F::one())] {
                for (k, m) in terms {
                    if k.1[0] == 1062 {
                        *delta.entry(k).or_insert(F::zero()) += sign * m;
                    }
                }
            }
            assert!(
                delta.values().any(|m| !m.is_zero()),
                "MLE and butterfly must consume the same absorption"
            );
            let before = check_row(&CoreTerminalAir, &all[1], &[]).1;
            let mut forged = all[1].clone();
            let q: &mut TerminalCols<F> = forged.as_mut_slice().borrow_mut();
            q.geometry.ordinal += F::one();
            assert_eq!(check_row(&CoreTerminalAir, &forged, &[]).0, 0);
            assert_ne!(
                before,
                check_row(&CoreTerminalAir, &forged, &[]).1,
                "skip changes ROM and coverage"
            );
            let mut malformed = all[1].clone();
            let q: &mut TerminalCols<F> = malformed.as_mut_slice().borrow_mut();
            q.geometry.f += F::one();
            q.geometry.operations += F::one();
            assert_eq!(check_row(&CoreTerminalAir, &malformed, &[]).0, 0);
            assert_ne!(
                before,
                check_row(&CoreTerminalAir, &malformed, &[]).1,
                "ROM rejects forged f/N"
            );
            let butterfly = all
                .iter()
                .position(|row| {
                    let q: &TerminalCols<F> = row.as_slice().borrow();
                    q.geometry.butterfly == F::one()
                })
                .unwrap();
            let mut malformed = all[butterfly].clone();
            let original = check_row(&CoreTerminalAir, &malformed, &[]).1;
            let q: &mut TerminalCols<F> = malformed.as_mut_slice().borrow_mut();
            q.geometry.twiddle += F::one();
            assert_eq!(check_row(&CoreTerminalAir, &malformed, &[]).0, 0);
            assert_ne!(
                original,
                check_row(&CoreTerminalAir, &malformed, &[]).1,
                "ROM certifies off-query twiddles"
            );
            let fold = all
                .iter()
                .position(|row| {
                    let q: &TerminalCols<F> = row.as_slice().borrow();
                    q.geometry.fold == F::one()
                })
                .unwrap();
            let mut malformed = all[fold].clone();
            let original = check_row(&CoreTerminalAir, &malformed, &[]).1;
            let q: &mut TerminalCols<F> = malformed.as_mut_slice().borrow_mut();
            q.r[1] += F::one();
            assert_eq!(check_row(&CoreTerminalAir, &malformed, &[]).0, 0);
            assert_ne!(
                original,
                check_row(&CoreTerminalAir, &malformed, &[]).1,
                "even a zero table uses the authenticated challenge"
            );
            for sign in [-F::one(), F::one()] {
                let mut missing = coverage.clone();
                for (k, m) in &before {
                    if k.1[0] == 1109 {
                        *missing.entry(k.clone()).or_insert(F::zero()) += sign * *m;
                    }
                }
                assert!(
                    missing.values().any(|m| !m.is_zero()),
                    "skip/duplicate cannot close coverage"
                );
            }
            let q: &mut TerminalCols<F> = forged.as_mut_slice().borrow_mut();
            q.proof += F::one();
            q.height += F::one();
            q.terminal_tidx += F::one();
            assert_ne!(
                before,
                check_row(&CoreTerminalAir, &forged, &[]).1,
                "child/parameter identity is bound"
            );
        }
        assert_eq!(check_row(&CoreTerminalAir, &vec![F::zero(); WIDTH], &[]).0, 0);
    }
}

fn query_counts(core: &crate::chips::whir::compact::CompactRecord, bits: usize) -> Vec<usize> {
    let mut counts = vec![0; core.terminal.codeword.len()];
    let shift = core.inventory.physical_height - bits;
    for &query in &core.queries {
        counts[query >> shift] += 1;
    }
    counts
}

fn operation_demands(g: &Geometry<F>, query_counts: &[usize]) -> [usize; 2] {
    use p3_field::PrimeField32;
    if g.absorb == F::one() {
        [5, 0]
    } else if g.fold == F::one() {
        [1, 0]
    } else if g.last == F::one() {
        [
            query_counts[g.left.as_canonical_u32() as usize],
            query_counts[g.right.as_canonical_u32() as usize],
        ]
    } else {
        [1, 1]
    }
}

pub(crate) fn record_ranges(
    proof: &crate::dsl::system::RecursionProofRecord,
    ranges: &mut crate::dsl::system::RecursionRangePool,
) {
    let Some(core) = &proof.whir.compact else { return };
    let bits = core.terminal.evaluations.len().ilog2() as usize;
    let query_counts = query_counts(core, bits);
    for g in operations(bits) {
        for demand in operation_demands(g, &query_counts) {
            ranges.record_byte(demand as u8);
            ranges.record_byte((prover_core::protocol::COMPACT_NUM_QUERIES - demand) as u8);
        }
    }
}
