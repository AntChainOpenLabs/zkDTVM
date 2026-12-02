//! Homogeneous compact Core sumcheck and its exact transcript schedule.
//! Original AIR rounds never determine this fixed PCS geometry.
use crate::{
    chips::{
        interaction_full_air::RecursionNativeAirBus,
        interaction_registry::{
            CORE_GROUP_INFO_SCHEMA, CORE_PCS_GEOMETRY_SCHEMA, CORE_POINT_SCHEMA,
            CORE_QUERY_INFO_SCHEMA, CORE_ROUND_CHAIN_SCHEMA, CORE_ROUND_CHALLENGE_SCHEMA,
            CORE_STATEMENT_SCHEMA,
        },
        transcript::{bus::TranscriptEventBus, merkle_path::MerkleCommitmentRootBus},
        RecursionAirRows,
    },
    dsl::system::{RecursionProgram, RecursionRecord},
    seal::config::{EF, F},
};
use ::protocol::chip::{ChipIdentity, StaticChip};
use core::borrow::{Borrow, BorrowMut};
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractExtensionField, AbstractField, Field, PrimeField32};
use p3_matrix::Matrix;
use pcs::whir::paired::CompactTranscriptLayout;
use prover_core::{
    engine::trace::CompressedMatrix,
    ir::air::{AirSchema, NativeAir, NativeAirBuilder, RowColumn},
};

#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct Geometry<T> {
    pub proof: T,
    pub iopp_base: T,
    pub height: T,
    pub f: T,
    pub header: T,
    pub round: T,
    pub final_row: T,
    pub round_idx: T,
    pub next_round: T,
    pub leaf_width: T,
    pub coefficient_offset: T,
    pub challenge_offset: T,
    pub non_terminal: T,
    pub folding_bits: T,
    pub root: T,
    pub root_offset: T,
    pub group: T,
    pub folds: T,
    pub row_height: T,
    pub next_challenges: [T; 2],
    pub challenge_demand: T,
    pub terminal_offset: T,
    pub query_pow_offset: T,
    pub queries_offset: T,
}
const PREP: usize = Geometry::<u8>::width();

#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct CoreRoundCols<T> {
    pub lookup_mults: [T; 10],
    pub active: T,
    pub air_height: T,
    pub claim_count: T,
    pub claims_tidx: T,
    pub initial_claim: [T; 5],
    pub claim_in: [T; 5],
    pub claim_out: [T; 5],
    pub send_claim: [T; 5],
    pub eq_in: [T; 5],
    pub eq_out: [T; 5],
    pub point: [T; 5],
    pub coefficients: [[T; 5]; 2],
    pub challenges: [[T; 5]; 3],
    pub challenge_square: [T; 5],
    pub eq_factor: [T; 5],
    pub root: [T; 16],
    pub batching_pow: [T; 2],
    pub folding_pow: [T; 2],
    pub query_pow: [T; 2],
    pub group_demand: T,
    pub group_bits: [T; 8],
    pub group_slack: [T; 8],
}

fn round_weights<T: AbstractField>(g: &Geometry<T>, q: &CoreRoundCols<T>) -> [T; 10] {
    let header = q.active.clone() * g.header.clone();
    let round = q.active.clone() * g.round.clone();
    let end = q.active.clone() * g.final_row.clone();
    [
        round.clone() + end.clone(),
        header.clone() + round.clone(),
        round,
        header,
        end,
        q.active.clone() * g.challenge_demand.clone(),
        q.active.clone() * g.next_challenges[0].clone(),
        q.active.clone() * g.next_challenges[1].clone(),
        q.active.clone() * g.root.clone(),
        q.active.clone() * g.non_terminal.clone(),
    ]
}

fn round_lookups<T: AbstractField>(q: &CoreRoundCols<T>) -> impl Iterator<Item = (bool, T)> + '_ {
    (0..62).map(|site| {
        let w = &q.lookup_mults;
        let mult = match site {
            0 => q.active.clone(),
            1..=5 => w[site - 1].clone(),
            6 => w[3].clone() * T::from_canonical_usize(prover_core::protocol::COMPACT_NUM_QUERIES),
            7..=9 => w[site - 2].clone(),
            10 | 13 => q.group_demand.clone(),
            11 | 12 | 34..=52 => w[8].clone(),
            14..=33 => w[2].clone(),
            53..=55 => w[3].clone(),
            56..=58 => w[4].clone(),
            _ => w[9].clone(),
        };
        (matches!(site, 2 | 4 | 6 | 7 | 10..=13), mult)
    })
}
const WIDTH: usize = CoreRoundCols::<u8>::width();
const _: () = assert!(WIDTH <= 127);
fn f(i: usize) -> F {
    F::from_canonical_usize(i)
}
fn c<AB: NativeAirBuilder>(i: usize) -> AB::VarMaybeExt {
    AB::VarMaybeExt::from(AB::F::from_canonical_usize(i))
}
fn geometry(compact: pcs::whir::paired::CompactGeometry, contexts: usize) -> Vec<Geometry<F>> {
    let mut rows = Vec::new();
    for proof in 0..contexts {
        for height in compact.prefix_bits()..=22 {
            let schedule = CompactTranscriptLayout::with_geometry(
                0,
                height,
                prover_core::protocol::COMPACT_NUM_QUERIES,
                compact,
                prover_core::protocol::COMPACT_FOLDING_POW_BITS != 0,
            )
            .unwrap();
            let bits = height.min(6);
            let base = Geometry {
                iopp_base: F::zero(),
                proof: f(proof),
                height: f(height),
                f: f(bits),
                header: F::zero(),
                round: F::zero(),
                final_row: F::zero(),
                round_idx: F::zero(),
                next_round: F::zero(),
                leaf_width: F::zero(),
                coefficient_offset: F::zero(),
                challenge_offset: F::zero(),
                non_terminal: F::zero(),
                folding_bits: F::zero(),
                root: F::zero(),
                root_offset: F::zero(),
                group: F::zero(),
                folds: F::zero(),
                row_height: F::zero(),
                next_challenges: [F::zero(); 2],
                challenge_demand: F::zero(),
                terminal_offset: f(schedule.terminal_offset),
                query_pow_offset: f(schedule.query_pow_offset),
                queries_offset: f(schedule.queries_offset),
            };
            rows.push(Geometry { header: F::one(), ..base.clone() });
            for (round, event) in schedule.rounds.iter().enumerate() {
                let mut row = Geometry {
                    round: F::one(),
                    round_idx: f(round),
                    next_round: f(round + 1),
                    coefficient_offset: f(event.coefficients_offset),
                    challenge_offset: f(event.challenge_offset),
                    non_terminal: F::from_bool(event.pow_offset.is_some()),
                    folding_bits: if event.pow_offset.is_some() {
                        f(pcs::whir::paired::compact_folding_pow_bits(
                            prover_core::protocol::COMPACT_FOLDING_POW_BITS,
                            height - round,
                        ))
                    } else {
                        F::zero()
                    },
                    ..base.clone()
                };
                if round >= height - bits {
                    row.challenge_demand = f(1 << (height - round - 1));
                }
                if let Some((group, root)) =
                    schedule.roots.iter().enumerate().find(|(_, root)| root.first_round == round)
                {
                    row.root = F::one();
                    row.root_offset = f(root.offset);
                    row.group = f(group);
                    row.folds = f(root.folding_bits);
                    row.leaf_width = f(5 << root.folding_bits);
                    row.row_height = f(height + 2 - round - root.folding_bits);
                    for next in 1..root.folding_bits {
                        row.next_challenges[next - 1] = F::one();
                    }
                }
                if schedule.roots.iter().any(|root| {
                    round > root.first_round && round < root.first_round + root.folding_bits
                }) {
                    row.challenge_demand += F::one();
                }
                rows.push(row);
            }
            rows.push(Geometry { final_row: F::one(), round_idx: f(height), ..base });
        }
    }
    rows
}
#[cfg(test)]
pub(crate) fn height(compact: pcs::whir::paired::CompactGeometry) -> usize {
    height_for(compact, crate::chips::whir::CORE_SOURCE_CONTEXT_CAPACITY)
}

fn height_for(compact: pcs::whir::paired::CompactGeometry, contexts: usize) -> usize {
    (contexts * (compact.prefix_bits()..=22).map(|h| h + 2).sum::<usize>()).next_power_of_two()
}
fn denominators<AB: NativeAirBuilder<F = F>>(
    b: &AB,
    g: &Geometry<AB::VarMaybeExt>,
    q: &CoreRoundCols<AB::VarMaybeExt>,
    batching_bits: usize,
    compact: pcs::whir::paired::CompactGeometry,
) -> Vec<AB::VarExt> {
    let bus = |schema, fields| {
        RecursionNativeAirBus::new(schema).denominator_for_proof(b, g.proof.clone(), fields)
    };
    let start = q.claims_tidx.clone() + q.claim_count.clone() * f(5);
    let mut statement =
        vec![g.height.clone(), q.air_height.clone(), q.claim_count.clone(), q.claims_tidx.clone()];
    statement.extend(q.initial_claim.iter().cloned());
    let chain = |round, claim: &[AB::VarMaybeExt; 5], eq: &[AB::VarMaybeExt; 5]| {
        let mut payload = vec![g.height.clone(), round];
        payload.extend(claim.iter().cloned());
        payload.extend(eq.iter().cloned());
        bus(CORE_ROUND_CHAIN_SCHEMA, payload)
    };
    let mut result = vec![
        bus(CORE_STATEMENT_SCHEMA, statement),
        chain(g.round_idx.clone(), &q.claim_in, &q.eq_in),
        chain(g.next_round.clone(), &q.send_claim, &q.eq_out),
    ];
    let mut point = vec![g.height.clone() - AB::one_maybe() - g.round_idx.clone()];
    point.extend(q.point.iter().cloned());
    result.push(bus(CORE_POINT_SCHEMA, point));
    result.push(bus(
        CORE_PCS_GEOMETRY_SCHEMA,
        vec![g.height.clone(), g.f.clone(), start.clone() + g.terminal_offset.clone()],
    ));
    let mut terminal = vec![AB::zero_maybe(), g.f.clone(), AB::zero_maybe()];
    terminal.extend(q.send_claim.iter().cloned());
    result.push(bus(crate::chips::interaction_registry::CORE_TERMINAL_VALUE_SCHEMA, terminal));
    result.push(bus(
        CORE_QUERY_INFO_SCHEMA,
        vec![g.height.clone(), g.f.clone(), start.clone() + g.queries_offset.clone()],
    ));
    for i in 0..3 {
        let mut challenge = vec![g.round_idx.clone() + c::<AB>(i)];
        challenge.extend(q.challenges[i].iter().cloned());
        result.push(bus(CORE_ROUND_CHALLENGE_SCHEMA, challenge));
    }
    let mut group = vec![g.group.clone(), g.row_height.clone(), g.folds.clone()];
    group.extend(q.challenges.iter().flatten().cloned());
    result.push(bus(CORE_GROUP_INFO_SCHEMA, group));
    result.push(MerkleCommitmentRootBus::new().denominator(
        b,
        g.proof.clone(),
        g.group.clone() + g.iopp_base.clone(),
        q.root.clone(),
    ));
    result.push(bus(
        crate::chips::interaction_registry::CORE_MERKLE_SHAPE_SCHEMA,
        vec![g.group.clone() + g.iopp_base.clone(), g.row_height.clone(), c::<AB>(0)],
    ));
    result.push(bus(
        crate::chips::interaction_registry::CORE_LEAF_GEOMETRY_SCHEMA,
        vec![
            g.group.clone() + g.iopp_base.clone(),
            (g.group.clone() + g.iopp_base.clone()) * f(32) + g.row_height.clone(),
            c::<AB>(0),
            g.leaf_width.clone(),
            c::<AB>(0),
        ],
    ));
    let coefficients: [[AB::VarMaybeExt; 5]; 3] = [
        q.coefficients[0].clone(),
        core::array::from_fn(|i| {
            q.claim_in[i].clone()
                - q.coefficients[0][i].clone() * f(2)
                - q.coefficients[1][i].clone()
        }),
        q.coefficients[1].clone(),
    ];
    for (offset, kind, values) in [
        (g.coefficient_offset.clone(), 0, coefficients.as_flattened()),
        (g.challenge_offset.clone(), 1, q.challenges[0].as_slice()),
    ] {
        for (i, value) in values.iter().enumerate() {
            result.push(TranscriptEventBus::new().denominator(
                b,
                g.proof.clone(),
                start.clone() + offset.clone() + c::<AB>(i),
                c::<AB>(kind),
                value.clone(),
            ));
        }
    }
    for i in 0..19 {
        let value = match i {
            0 => c::<AB>(protocol::PCS_COMMITMENT_TAG as usize),
            1 => c::<AB>(1),
            2 => c::<AB>(16),
            _ => q.root[i - 3].clone(),
        };
        result.push(TranscriptEventBus::new().denominator(
            b,
            g.proof.clone(),
            start.clone() + g.root_offset.clone() + c::<AB>(i),
            AB::zero_maybe(),
            value,
        ));
    }
    for (offset, witness, bits) in [
        (
            c::<AB>(
                pcs::whir::paired::PairedTranscriptLayout::with_geometry(0, compact)
                    .expect("trusted compact geometry")
                    .pow_offset,
            ),
            &q.batching_pow,
            c::<AB>(batching_bits),
        ),
        (
            g.query_pow_offset.clone(),
            &q.query_pow,
            c::<AB>(prover_core::protocol::COMPACT_QUERY_POW_BITS),
        ),
        (g.coefficient_offset.clone() + c::<AB>(15), &q.folding_pow, g.folding_bits.clone()),
    ] {
        for i in 0..3 {
            result.push(TranscriptEventBus::new().event(
                b,
                g.proof.clone(),
                start.clone() + offset.clone() + c::<AB>(i),
                c::<AB>(if i == 2 { 2 } else { 0 }),
                if i == 2 { bits.clone() } else { AB::zero_maybe() },
                if i == 2 { AB::zero_maybe() } else { witness[i].clone() },
            ));
        }
    }
    result
}

#[derive(Clone, Copy, Debug)]
pub struct CoreRoundAir {
    contexts: usize,
    proof_start: usize,
    slots: crate::chips::whir::compact::OriginalSlots,
    batching_bits: usize,
    compact: pcs::whir::paired::CompactGeometry,
}
impl CoreRoundAir {
    pub(crate) fn program_parameters(&self) -> [usize; 6] {
        [
            self.contexts,
            self.proof_start,
            self.slots as usize,
            self.batching_bits,
            self.compact.prefix_bits(),
            self.compact.source_log_height(),
        ]
    }
    pub fn for_original(
        role: crate::seal::config::ChildVerifierConfig,
        slots: crate::chips::whir::compact::OriginalSlots,
    ) -> Self {
        Self { slots, ..Self::new(role) }
    }
    pub fn with_contexts(mut self, contexts: usize) -> Self {
        assert!(contexts > 0 && contexts <= crate::chips::whir::CORE_SOURCE_CONTEXT_CAPACITY);
        self.contexts = contexts;
        self
    }
    pub fn new(role: crate::seal::config::ChildVerifierConfig) -> Self {
        Self {
            contexts: crate::chips::whir::CORE_SOURCE_CONTEXT_CAPACITY,
            proof_start: 0,
            slots: crate::chips::whir::compact::OriginalSlots::Native,
            batching_bits: prover_core::protocol::protocol_config()
                .stage(role.class())
                .grinding_bits_batching,
            compact: role.compact_geometry(),
        }
    }
    pub(crate) fn for_bundle(mut self, proof: usize) -> Self {
        self.contexts = 1;
        self.proof_start = proof;
        self.compact = pcs::whir::paired::CompactGeometry::BUNDLE;
        self
    }
    pub(crate) fn proof_start(&self) -> usize {
        self.proof_start
    }
    fn geometry(&self) -> Vec<Geometry<F>> {
        let mut rows = geometry(self.compact, self.contexts);
        for row in &mut rows {
            row.proof += f(self.proof_start);
            row.iopp_base = f(self.slots.count());
        }
        rows
    }
}
impl Default for CoreRoundAir {
    fn default() -> Self {
        Self::new(crate::seal::config::ChildVerifierConfig::Core)
    }
}
impl BaseAir<F> for CoreRoundAir {
    fn width(&self) -> usize {
        WIDTH
    }
}
impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for CoreRoundAir {
    fn width(&self) -> usize {
        WIDTH
    }
    fn required_max_beta_power(&self) -> usize {
        20
    }
    fn build(&self, b: &mut AB) {
        {
            let g: &Geometry<AB::VarMaybeExt> = b.preprocessed().borrow();
            let q: &CoreRoundCols<AB::VarMaybeExt> = b.main().borrow();
            for d in denominators(b, g, q, self.batching_bits, self.compact) {
                b.retain_precomputed(d);
            }
        }
        {
            let r = b.project_columns(
                (0..PREP).map(RowColumn::Prep).chain((0..WIDTH).map(RowColumn::Main)),
            );
            let row = r.row_slice(0);
            let q: &CoreRoundCols<AB::VarMaybeExt> = row.as_ref()[PREP..].borrow();
            for (send, m) in round_lookups(q) {
                if send {
                    b.send(m.clone());
                } else {
                    b.recv(m.clone());
                }
            }
        }
        {
            let reserved = b.project_columns(
                (0..PREP).map(RowColumn::Prep).chain((0..WIDTH).map(RowColumn::Main)),
            );
            let row = reserved.row_slice(0);
            let g: &Geometry<AB::VarMaybeExt> = row.as_ref()[..PREP].borrow();
            let q: &CoreRoundCols<AB::VarMaybeExt> = row.as_ref()[PREP..].borrow();
            let one = AB::one_maybe();
            b.assert_zero(q.active.clone() * (q.active.clone() - one.clone()));
            b.assert_zero(
                q.active.clone()
                    * (one.clone() - g.header.clone() - g.round.clone() - g.final_row.clone()),
            );
            let round = q.active.clone() * g.round.clone();
            let final_row = q.active.clone() * g.final_row.clone();
            let pack = |limbs: &[AB::VarMaybeExt; 5]| AB::pack_ext_limbs(limbs);
            let [c0, c2] = q.coefficients.each_ref().map(pack);
            let c1 = pack(&q.claim_in) - c0.clone() - c0.clone() - c2.clone();
            let r = pack(&q.challenges[0]);
            let r2 = pack(&q.challenge_square);
            b.assert_zero_ext((r2.clone() - r.clone() * r.clone()) * round.clone());
            b.assert_zero_ext((pack(&q.claim_out) - c0 - c1 * r.clone() - c2 * r2) * round.clone());
            for i in 0..5 {
                b.assert_zero(
                    g.header.clone() * (q.send_claim[i].clone() - q.initial_claim[i].clone()),
                );
                b.assert_zero(g.round.clone() * (q.send_claim[i].clone() - q.claim_out[i].clone()));
                b.assert_zero(
                    g.header.clone()
                        * (q.eq_out[i].clone() - q.active.clone() * c::<AB>(usize::from(i == 0))),
                );
            }
            let y = pack(&q.point);
            let factor = pack(&q.eq_factor);
            b.assert_zero_ext(
                (factor.clone() - AB::from_ef(AB::EF::one()) + y.clone() + r.clone()
                    - y * r * c::<AB>(2))
                    * round.clone(),
            );
            b.assert_zero_ext((pack(&q.eq_out) - pack(&q.eq_in) * factor) * round);
            b.assert_zero_ext(
                (pack(&q.eq_in) * pack(&q.eq_out) - AB::from_ef(AB::EF::one())) * final_row.clone(),
            );
            b.assert_zero_ext(
                (pack(&q.claim_in) - pack(&q.send_claim) * pack(&q.eq_in)) * final_row,
            );
            let mut demand = AB::zero_maybe();
            let mut slack = AB::zero_maybe();
            for i in 0..8 {
                let v = q.group_bits[i].clone();
                b.assert_zero(v.clone() * (v.clone() - one.clone()));
                demand = demand + v * f(1 << i);
            }
            for i in 0..8 {
                let v = q.group_slack[i].clone();
                b.assert_zero(v.clone() * (v.clone() - one.clone()));
                slack = slack + v * f(1 << i);
            }
            b.assert_eq(demand, q.group_demand.clone());
            b.assert_eq(
                q.group_demand.clone() + slack,
                q.active.clone() * g.root.clone() * f(prover_core::protocol::COMPACT_NUM_QUERIES),
            );
            for i in 0..2 {
                for limb in &q.challenges[i + 1] {
                    b.assert_zero((one.clone() - g.next_challenges[i].clone()) * limb.clone());
                }
            }
            for (expected, actual) in round_weights(g, q).into_iter().zip(&q.lookup_mults) {
                b.assert_eq(actual.clone(), expected);
            }
        }
    }
}
impl AirSchema<F> for CoreRoundAir {
    fn identity(&self) -> ChipIdentity {
        use crate::chips::whir::compact::OriginalSlots;
        if self.compact == pcs::whir::paired::CompactGeometry::BUNDLE {
            return ChipIdentity::Static(StaticChip::WhirBundleRound);
        }
        match self.slots {
            OriginalSlots::Native => ChipIdentity::Static(StaticChip::WhirRound),
            OriginalSlots::Composite => ChipIdentity::Static(StaticChip::WhirRosterRound),
        }
    }
    fn preprocessed_width(&self) -> usize {
        PREP
    }
}

impl RecursionAirRows for CoreRoundAir {
    fn preprocessed_num_rows(&self, _: &RecursionProgram<F>, _: usize) -> Option<usize> {
        Some(height_for(self.compact, self.contexts))
    }

    fn generate_preprocessed_trace(&self, _: &RecursionProgram<F>) -> Option<CompressedMatrix<F>> {
        let rows = self.geometry();
        let mut values = vec![F::zero(); rows.len() * PREP];
        for (dst, g) in values.chunks_exact_mut(PREP).zip(rows) {
            *<[_] as BorrowMut<Geometry<F>>>::borrow_mut(dst) = g;
        }
        Some(crate::chips::whir::common::compressed_values(
            values,
            PREP,
            height_for(self.compact, self.contexts),
        ))
    }

    fn num_rows(&self, _: &RecursionRecord) -> Option<usize> {
        Some(height_for(self.compact, self.contexts))
    }

    fn included(&self, record: &RecursionRecord) -> bool {
        record.proof_records.iter().any(|p| {
            (self.proof_start..self.proof_start + self.contexts).contains(&p.proof_idx)
                && p.whir.compact.is_some()
        })
    }

    fn generate_trace(&self, record: &RecursionRecord) -> CompressedMatrix<F> {
        let rows = self.geometry();
        let populated = rows
            .iter()
            .rposition(|g| {
                record.proof_records.iter().any(|p| {
                    p.proof_idx == g.proof.as_canonical_u32() as usize
                        && p.whir
                            .compact
                            .as_ref()
                            .is_some_and(|c| g.height == f(c.inventory.physical_height))
                })
            })
            .map_or(0, |i| i + 1);
        let mut values = vec![F::zero(); populated * WIDTH];
        for (dst, g) in values.chunks_exact_mut(WIDTH).zip(rows) {
            let proof_idx = g.proof.as_canonical_u32() as usize;
            let Some(proof) = record.proof_records.iter().find(|p| p.proof_idx == proof_idx) else {
                continue;
            };
            let Some(core) = &proof.whir.compact else {
                continue;
            };
            let h = core.inventory.physical_height;
            if g.height != f(h) {
                continue;
            }
            let q: &mut CoreRoundCols<F> = dst.borrow_mut();
            q.active = F::one();
            q.air_height = f(core.original_point.len());
            q.claim_count = f(core.inventory.claim_count);
            q.claims_tidx = f(core.claims_tidx);
            let initial =
                core.preparation.blocks.iter().map(|block| block.gamma * block.claim).sum::<EF>();
            q.initial_claim.copy_from_slice(initial.as_base_slice());
            q.batching_pow = core.messages.batching_pow;
            q.query_pow = core.messages.query_pow;
            let round = g.round_idx.as_canonical_u32() as usize;
            let mut claim = initial;
            let mut eq = EF::one();
            for i in 0..round {
                let [c0, c1, c2] = core.messages.polynomials[i];
                let r = core.challenges[i];
                let y = core.preparation.point[h - 1 - i];
                claim = c0 + r * (c1 + r * c2);
                eq *= EF::one() - y - r + (y * r) * F::from_canonical_usize(2);
            }
            q.claim_in.copy_from_slice(claim.as_base_slice());
            q.eq_in.copy_from_slice(eq.as_base_slice());
            if g.round == F::one() {
                if g.non_terminal == F::one() {
                    q.folding_pow = core.messages.folding_pow[round];
                }
                let coefficients = core.messages.polynomials[round];
                let r = core.challenges[round];
                let y = core.preparation.point[h - 1 - round];
                for (i, coefficient) in [coefficients[0], coefficients[2]].into_iter().enumerate() {
                    q.coefficients[i].copy_from_slice(coefficient.as_base_slice());
                }
                q.challenges[0].copy_from_slice(r.as_base_slice());
                q.challenge_square.copy_from_slice((r * r).as_base_slice());
                q.point.copy_from_slice(y.as_base_slice());
                let factor = EF::one() - y - r + y * r * F::from_canonical_usize(2);
                q.eq_factor.copy_from_slice(factor.as_base_slice());
                q.eq_out.copy_from_slice((eq * factor).as_base_slice());
                q.claim_out.copy_from_slice(
                    (coefficients[0] + r * (coefficients[1] + r * coefficients[2])).as_base_slice(),
                );
                if g.root == F::one() {
                    let group = g.group.as_canonical_u32() as usize;
                    q.root = core.messages.roots[group];
                    for i in 0..2 {
                        if g.next_challenges[i] == F::one() {
                            q.challenges[i + 1]
                                .copy_from_slice(core.challenges[round + i + 1].as_base_slice());
                        }
                    }
                    let demand = core.grouped_rows.iter().filter(|row| row.group == group).count();
                    q.group_demand = f(demand);
                    q.group_bits = core::array::from_fn(|i| f((demand >> i) & 1));
                    q.group_slack = core::array::from_fn(|i| {
                        f(((prover_core::protocol::COMPACT_NUM_QUERIES - demand) >> i) & 1)
                    });
                }
            } else if g.final_row == F::one() {
                q.eq_out.copy_from_slice(eq.inverse().as_base_slice());
                q.send_claim
                    .copy_from_slice(core.terminal.folds.last().unwrap().value.as_base_slice());
            } else {
                q.eq_out[0] = F::one();
            }
            for i in 0..5 {
                if g.final_row.is_zero() {
                    q.send_claim[i] = g.header * q.initial_claim[i] + g.round * q.claim_out[i];
                }
            }
            q.lookup_mults = round_weights(&g, q);
        }
        crate::chips::whir::common::compressed_values(
            values,
            WIDTH,
            height_for(self.compact, self.contexts),
        )
    }
}

#[cfg(test)]
mod geometry_tests {
    use super::*;
    use crate::{
        chips::interaction_full_air::record_check::check_row, seal::config::ChildVerifierConfig,
    };
    #[test]
    fn batching_pow_precedes_rho_and_equality_samples() {
        for role in [ChildVerifierConfig::Core, ChildVerifierConfig::Apex] {
            let air = CoreRoundAir::new(role);
            let g = geometry(role.compact_geometry(), 1).remove(0);
            let mut fixed = vec![F::zero(); PREP];
            let pp: &mut Geometry<F> = fixed.as_mut_slice().borrow_mut();
            *pp = g.clone();
            let mut row = vec![F::zero(); WIDTH];
            let q: &mut CoreRoundCols<F> = row.as_mut_slice().borrow_mut();
            q.active = F::one();
            q.claims_tidx = f(7);
            q.claim_count = f(2);
            q.initial_claim[0] = f(31);
            q.claim_in[0] = f(73);
            q.send_claim = q.initial_claim;
            q.eq_out[0] = F::one();
            q.batching_pow = [f(0), f(709)];
            q.lookup_mults = round_weights(&g, q);
            let terms = check_row(&air, &row, &fixed).1;
            assert_eq!(terms[0].0 .1[6], 31);
            assert_eq!(terms[0].1, -F::one());
            let second_pow = terms
                .into_iter()
                .find(|(k, m)| {
                    k.1.first() == Some(&1055) && k.1.get(5) == Some(&709) && !m.is_zero()
                })
                .unwrap();
            assert_eq!(second_pow.0 .1[2], 7 + 2 * 5 + 1);
            assert_eq!(second_pow.1, -F::one());
        }
    }
}
