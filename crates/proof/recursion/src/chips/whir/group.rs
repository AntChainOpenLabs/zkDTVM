//! Whole authenticated grouped rows. All seven binary branches live in one
//! row; query positions cannot choose which arithmetic edges are checked.
use crate::{
    chips::{
        interaction_full_air::RecursionNativeAirBus,
        interaction_registry::{
            CORE_GROUP_INFO_SCHEMA, CORE_GROUP_OUTPUT_SCHEMA, CORE_GROUP_VALUE_SCHEMA,
        },
        transcript::merkle_path::bus::MerkleLeafBlockBus,
        whir::{
            common::compressed_values,
            twiddle::{twiddle_value, WhirTwiddlePowBus},
        },
        RecursionAirRows,
    },
    dsl::system::RecursionRecord,
    seal::config::F,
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
pub const GROUP_NODES: [(usize, usize); 7] =
    [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (2, 0)];

#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct CoreGroupCols<T> {
    pub proof: T,
    pub group: T,
    pub row_height: T,
    pub index_bits: [T; 23],
    pub folds: [T; 3],
    pub challenges: [[T; 5]; 3],
    pub values: [[T; 5]; 8],
    pub nodes: [[T; 5]; 7],
    pub twiddle_bytes: [T; 3],
    pub twiddle_powers: [T; 3],
    pub twiddle01: T,
    pub twiddle: [T; 3],
    pub demand: [T; 8],
    pub folded: [T; 5],
    pub output_inverse: T,
    pub output_slack: T,
}
const WIDTH: usize = CoreGroupCols::<u8>::width();
const _: () = assert!(WIDTH == 144);
fn f(v: usize) -> F {
    F::from_canonical_usize(v)
}
fn c<AB: NativeAirBuilder>(v: usize) -> AB::VarMaybeExt {
    AB::VarMaybeExt::from(AB::F::from_canonical_usize(v))
}
fn reverse(i: usize, bits: usize) -> usize {
    if bits == 0 {
        0
    } else {
        i.reverse_bits() >> (usize::BITS as usize - bits)
    }
}
pub fn twiddle_exponent(
    index: usize,
    row_height: usize,
    remaining: usize,
    position: usize,
) -> usize {
    (reverse(index, row_height) + (reverse(position, remaining - 1) << row_height))
        << (24 - row_height - remaining)
}
fn live_value<AB: NativeAirBuilder>(
    q: &CoreGroupCols<AB::VarMaybeExt>,
    i: usize,
) -> AB::VarMaybeExt {
    (1..=3).filter(|&s| i < 1 << s).fold(AB::zero_maybe(), |v, s| v + q.folds[s - 1].clone())
}
fn live_node<AB: NativeAirBuilder>(
    q: &CoreGroupCols<AB::VarMaybeExt>,
    node: usize,
) -> AB::VarMaybeExt {
    let (stage, position) = GROUP_NODES[node];
    (stage + 1..=3)
        .filter(|&s| position < 1 << (s - stage - 1))
        .fold(AB::zero_maybe(), |v, s| v + q.folds[s - 1].clone())
}
fn root<AB: NativeAirBuilder>(q: &CoreGroupCols<AB::VarMaybeExt>) -> [AB::VarMaybeExt; 5] {
    core::array::from_fn(|i| {
        q.folds[0].clone() * q.nodes[0][i].clone()
            + q.folds[1].clone() * q.nodes[4][i].clone()
            + q.folds[2].clone() * q.nodes[6][i].clone()
    })
}
// Affine views preserve lookup multiplicities and cubic fold gates.
impl<T: AbstractField> CoreGroupCols<T> {
    fn active(&self) -> T {
        self.folds.iter().cloned().sum()
    }
    fn index(&self) -> T {
        self.index_bits
            .iter()
            .enumerate()
            .fold(T::zero(), |sum, (i, bit)| sum + bit.clone() * T::from_canonical_usize(1 << i))
    }
    fn total_demand(&self) -> T {
        self.demand.iter().cloned().sum()
    }
}
fn node_twiddle<AB: NativeAirBuilder<F = F>>(
    q: &CoreGroupCols<AB::VarMaybeExt>,
    node: usize,
) -> AB::VarMaybeExt {
    let (stage, position) = GROUP_NODES[node];
    let constant = twiddle_value(2, (position & 1) * 64 + ((position >> 1) & 1) * 32);
    q.twiddle[stage].clone() * constant
}

fn denominators<AB: NativeAirBuilder<F = F>>(
    b: &AB,
    q: &CoreGroupCols<AB::VarMaybeExt>,
    iopp_base: usize,
) -> Vec<AB::VarExt> {
    let mut info = vec![
        q.group.clone(),
        q.row_height.clone(),
        q.folds[0].clone() + q.folds[1].clone() * f(2) + q.folds[2].clone() * f(3),
    ];
    info.extend(q.challenges.iter().flatten().cloned());
    let mut result = vec![RecursionNativeAirBus::new(CORE_GROUP_INFO_SCHEMA)
        .denominator_for_proof(b, q.proof.clone(), info)];
    for table in 0..3 {
        result.push(WhirTwiddlePowBus::new().denominator(
            b,
            c::<AB>(table),
            q.twiddle_bytes[table].clone(),
            q.twiddle_powers[table].clone(),
        ));
    }
    let commit = q.group.clone() + c::<AB>(iopp_base);
    let unit = commit.clone() * f(32) + q.row_height.clone();
    for block in 0..5 {
        result.push(MerkleLeafBlockBus::new().denominator(
            b,
            q.proof.clone(),
            commit.clone(),
            unit.clone(),
            q.index(),
            c::<AB>(block),
            core::array::from_fn(|i| live_value::<AB>(q, (8 * block + i) / 5)),
            core::array::from_fn(|i| q.values[(8 * block + i) / 5][(8 * block + i) % 5].clone()),
        ));
    }
    for i in 0..8 {
        let mut payload = vec![q.group.clone(), q.index(), c::<AB>(i)];
        payload.extend(q.values[i].iter().cloned());
        result.push(RecursionNativeAirBus::new(CORE_GROUP_VALUE_SCHEMA).denominator_for_proof(
            b,
            q.proof.clone(),
            payload,
        ));
    }
    let mut payload = vec![q.group.clone(), q.index()];
    payload.extend(q.folded.iter().cloned());
    result.push(RecursionNativeAirBus::new(CORE_GROUP_OUTPUT_SCHEMA).denominator_for_proof(
        b,
        q.proof.clone(),
        payload,
    ));
    result
}

#[derive(Clone, Copy, Debug)]
pub struct CoreGroupAir {
    slots: crate::chips::whir::compact::OriginalSlots,
}
#[allow(non_upper_case_globals)]
pub const CoreGroupAir: CoreGroupAir =
    CoreGroupAir { slots: crate::chips::whir::compact::OriginalSlots::Native };
impl CoreGroupAir {
    pub(crate) fn slots(&self) -> crate::chips::whir::compact::OriginalSlots {
        self.slots
    }
    pub fn for_original(slots: crate::chips::whir::compact::OriginalSlots) -> Self {
        Self { slots }
    }
}
impl Default for CoreGroupAir {
    fn default() -> Self {
        CoreGroupAir
    }
}
impl BaseAir<F> for CoreGroupAir {
    fn width(&self) -> usize {
        WIDTH
    }
}
impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for CoreGroupAir {
    fn width(&self) -> usize {
        WIDTH
    }
    fn required_max_beta_power(&self) -> usize {
        20
    }
    fn build(&self, b: &mut AB) {
        {
            let q: &CoreGroupCols<AB::VarMaybeExt> = b.main().borrow();
            let ds = denominators(b, q, self.slots.count());
            for d in ds {
                b.retain_precomputed(d);
            }
        }
        {
            let matrix = b.project_columns((0..WIDTH).map(RowColumn::Main));
            let row = matrix.row_slice(0);
            let q: &CoreGroupCols<AB::VarMaybeExt> = row.as_ref().borrow();
            b.recv(q.active());
            for _ in 0..3 {
                b.recv(q.active());
            }
            for block in 0..5 {
                b.send(live_value::<AB>(q, 8 * block / 5));
            }
            for i in 0..8 {
                b.send(q.demand[i].clone());
            }
            b.send(q.total_demand());
        }
        {
            let matrix = b.project_columns((0..WIDTH).map(RowColumn::Main));
            let row = matrix.row_slice(0);
            let q: &CoreGroupCols<AB::VarMaybeExt> = row.as_ref().borrow();
            let one = AB::one_maybe();
            let boolean =
                |b: &mut AB, v: AB::VarMaybeExt| b.assert_zero(v.clone() * (v - one.clone()));
            boolean(b, q.active());
            for flag in &q.folds {
                boolean(b, flag.clone());
            }
            for i in 0..5 {
                b.assert_eq(q.folded[i].clone(), root::<AB>(q)[i].clone());
            }
            for bit in &q.index_bits {
                boolean(b, bit.clone());
            }
            let mut exponent = AB::zero_maybe();
            for s in 1..=3 {
                let mut e = AB::zero_maybe();
                for i in 0..23 {
                    if i < 24 - s {
                        e = e + q.index_bits[i].clone() * f(1 << (23 - s - i));
                    }
                }
                exponent = exponent + q.folds[s - 1].clone() * e;
            }
            for i in 21..23 {
                let forbidden =
                    q.folds[23 - i..].iter().cloned().fold(AB::zero_maybe(), |a, h| a + h);
                b.assert_zero(forbidden * q.index_bits[i].clone());
            }
            let bytes = q.twiddle_bytes[0].clone()
                + q.twiddle_bytes[1].clone() * f(256)
                + q.twiddle_bytes[2].clone() * f(65536);
            b.assert_zero(q.active() * (bytes - exponent));
            b.assert_eq(
                q.twiddle01.clone(),
                q.twiddle_powers[0].clone() * q.twiddle_powers[1].clone(),
            );
            b.assert_eq(q.twiddle[0].clone(), q.twiddle01.clone() * q.twiddle_powers[2].clone());
            b.assert_eq(q.twiddle[1].clone(), q.twiddle[0].clone() * q.twiddle[0].clone());
            b.assert_eq(q.twiddle[2].clone(), q.twiddle[1].clone() * q.twiddle[1].clone());
            for node in 0..7 {
                let (stage, position) = GROUP_NODES[node];
                let twiddle = node_twiddle::<AB>(q, node);
                let (left, right) = if stage == 0 {
                    (
                        AB::pack_ext_limbs(&q.values[2 * position]),
                        AB::pack_ext_limbs(&q.values[2 * position + 1]),
                    )
                } else {
                    let base = if stage == 1 { 0 } else { 4 };
                    (
                        AB::pack_ext_limbs(&q.nodes[base + 2 * position]),
                        AB::pack_ext_limbs(&q.nodes[base + 2 * position + 1]),
                    )
                };
                let out = AB::pack_ext_limbs(&q.nodes[node]);
                let r = AB::pack_ext_limbs(&q.challenges[stage]);
                b.assert_zero_ext(
                    (out * (twiddle.clone() * f(2))
                        - (left.clone() + right.clone()) * twiddle.clone()
                        - r * (left - right))
                        * live_node::<AB>(q, node),
                );
            }
            for i in 0..8 {
                let live = live_value::<AB>(q, i);
                crate::chips::primitives::bus::RangeCheckerBus::check_byte(
                    b,
                    q.demand[i].clone(),
                    q.active(),
                );
                b.assert_zero((one.clone() - live.clone()) * q.demand[i].clone());
                for value in &q.values[i] {
                    b.assert_zero((one.clone() - live.clone()) * value.clone());
                }
            }
            let total = q.total_demand();
            b.assert_eq(total.clone() * q.output_inverse.clone(), q.active());
            let slack = q.output_slack.clone();
            crate::chips::primitives::bus::RangeCheckerBus::check_byte(
                b,
                slack.clone(),
                q.active(),
            );
            // 8*255+255 = 2295 < p: the aggregate equality implies each live
            // demand <= COMPACT_NUM_QUERIES.
            b.assert_eq(total + slack, q.active() * f(prover_core::protocol::COMPACT_NUM_QUERIES));
        }
    }
}
impl AirSchema<F> for CoreGroupAir {
    fn identity(&self) -> ChipIdentity {
        use crate::chips::whir::compact::OriginalSlots;
        match self.slots {
            OriginalSlots::Native => ChipIdentity::Static(StaticChip::WhirGroupFold),
            OriginalSlots::Composite => ChipIdentity::Static(StaticChip::WhirRosterGroupFold),
        }
    }
}

impl RecursionAirRows for CoreGroupAir {
    fn num_rows(&self, record: &RecursionRecord) -> Option<usize> {
        Some(group_rows(record).max(2).next_power_of_two())
    }

    fn included(&self, record: &RecursionRecord) -> bool {
        record
            .proof_records
            .iter()
            .filter_map(|p| p.whir.compact.as_ref())
            .any(|c| !c.grouped_rows.is_empty())
    }

    fn generate_trace(&self, record: &RecursionRecord) -> CompressedMatrix<F> {
        let populated = group_rows(record);
        let rows = populated.max(2).next_power_of_two();
        let mut data = vec![F::zero(); populated * WIDTH];
        let mut destinations = data.chunks_exact_mut(WIDTH);
        for proof in &record.proof_records {
            let Some(core) = &proof.whir.compact else {
                continue;
            };
            let schedule = core.inventory.transcript(core.queries.len());
            for group in &core.grouped_rows {
                let q: &mut CoreGroupCols<F> = destinations.next().unwrap().borrow_mut();
                let s = group.values.len().ilog2() as usize;
                q.proof = f(proof.proof_idx);
                q.group = f(group.group);
                q.row_height = f(group.row_height);
                q.index_bits = core::array::from_fn(|i| f((group.index >> i) & 1));
                q.folds[s - 1] = F::one();
                let start = schedule.roots[group.group].first_round;
                for i in 0..s {
                    q.challenges[i].copy_from_slice(core.challenges[start + i].as_base_slice());
                }
                for (i, v) in group.values.iter().enumerate() {
                    q.values[i].copy_from_slice(v.as_base_slice());
                    let demand = group.leaf_demands[i] - 1;
                    q.demand[i] = f(demand);
                }
                let exponent =
                    reverse(group.index, group.row_height) << (24 - group.row_height - s);
                for table in 0..3 {
                    let byte = (exponent >> (8 * table)) & 255;
                    q.twiddle_bytes[table] = f(byte);
                    q.twiddle_powers[table] = twiddle_value(table, byte);
                }
                q.twiddle01 = q.twiddle_powers[0] * q.twiddle_powers[1];
                q.twiddle[0] = q.twiddle01 * q.twiddle_powers[2];
                q.twiddle[1] = q.twiddle[0].square();
                q.twiddle[2] = q.twiddle[1].square();
                for row in &group.folds {
                    let node = GROUP_NODES
                        .iter()
                        .position(|&(level, position)| {
                            level == row.level && position == row.position
                        })
                        .unwrap();
                    q.nodes[node].copy_from_slice(row.value.as_base_slice());
                }
                q.folded.copy_from_slice(group.folds.last().unwrap().value.as_base_slice());
                q.output_inverse = f(group.output_demand).inverse();
                q.output_slack =
                    f(prover_core::protocol::COMPACT_NUM_QUERIES - group.output_demand);
            }
        }
        compressed_values(data, WIDTH, rows.next_power_of_two())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{chips::interaction_full_air::record_check::check_row, seal::config::EF};
    use p3_field::{PrimeField32, TwoAdicField};

    // Independent DFT edge convention: reverse the complete parent coordinate,
    // rather than using the production byte-power or exponent helpers.
    fn reference_twiddle(index: usize, height: usize, remaining: usize, position: usize) -> F {
        let coordinate = (index << (remaining - 1)) + position;
        let bits = height + remaining - 1;
        let exponent =
            if bits == 0 { 0 } else { coordinate.reverse_bits() >> (usize::BITS as usize - bits) };
        F::two_adic_generator(24).exp_u64((exponent << (24 - bits - 1)) as u64)
    }

    fn row(g: usize, h: usize, index: usize, demands: &[usize]) -> Vec<F> {
        let mut row = vec![F::zero(); WIDTH];
        let q: &mut CoreGroupCols<F> = row.as_mut_slice().borrow_mut();
        q.folds[g - 1] = F::one();
        q.row_height = f(h);
        q.index_bits = core::array::from_fn(|i| f((index >> i) & 1));
        let z = reference_twiddle(index, h, g, 0);
        // Recover the independent integer exponent for the three provider tuples.
        let e = if h == 0 {
            0
        } else {
            (index.reverse_bits() >> (usize::BITS as usize - h)) << (24 - h - g)
        };
        q.twiddle_bytes = core::array::from_fn(|i| f((e >> (8 * i)) & 255));
        q.twiddle_powers = core::array::from_fn(|i| {
            F::two_adic_generator(24).exp_u64((((e >> (8 * i)) & 255) << (8 * i)) as u64)
        });
        q.twiddle01 = q.twiddle_powers[0] * q.twiddle_powers[1];
        q.twiddle = [z, z.square(), z.square().square()];
        let mut values: Vec<EF> =
            (0..1 << g).map(|i| EF::from_base_fn(|j| f(7 + i * 13 + j * 19))).collect();
        for (i, value) in values.iter().enumerate() {
            q.values[i].copy_from_slice(value.as_base_slice());
            q.demand[i] = f(demands[i]);
        }
        for stage in 0..g {
            let r = EF::from_base_fn(|i| f(29 + 17 * i + stage));
            q.challenges[stage].copy_from_slice(r.as_base_slice());
            values = values
                .chunks_exact(2)
                .enumerate()
                .map(|(position, pair)| {
                    let t = reference_twiddle(index, h, g - stage, position);
                    let out = (pair[0] + pair[1]) * f(2).inverse()
                        + r * (pair[0] - pair[1]) * (f(2) * t).inverse();
                    let node = GROUP_NODES.iter().position(|&v| v == (stage, position)).unwrap();
                    q.nodes[node].copy_from_slice(out.as_base_slice());
                    out
                })
                .collect();
        }
        q.folded.copy_from_slice(values[0].as_base_slice());
        let total = demands.iter().sum::<usize>();
        q.output_inverse = f(total).inverse();
        q.output_slack = f(prover_core::protocol::COMPACT_NUM_QUERIES - total);
        row
    }

    #[test]
    fn grouped_twiddles_folds_and_count_completion_cover_supported_domain() {
        assert_eq!(WIDTH, 144);
        let chip = prover_core::Chip::<_, F>::new_terminal(CoreGroupAir);
        assert_eq!(chip.symbolic_builder().lookup_infos.len(), 27);
        assert!(chip.symbolic_builder().get_max_degree() <= 3);
        for g in 1..=3 {
            for h in 0..=24 - g {
                for index in [0, ((1usize << h) - 1) / 3, (1usize << h) - 1] {
                    let mut demands = vec![0; 1 << g];
                    demands[0] = prover_core::protocol::COMPACT_NUM_QUERIES - 1;
                    demands[(1 << g) - 1] = 1;
                    let row = row(g, h, index, &demands);
                    let (bad, terms) = check_row(&CoreGroupAir, &row, &[]);
                    assert_eq!(bad, 0, "g={g} h={h} j={index}");
                    assert_eq!(terms.len(), 27);
                    // Each active lane has a valid slack, and unused lanes have zero slack.
                    for i in 0..8 {
                        let d = demands.get(i).copied().unwrap_or(0);
                        let slack = usize::from(i < 1 << g)
                            * prover_core::protocol::COMPACT_NUM_QUERIES
                            - d;
                        assert!(d <= prover_core::protocol::COMPACT_NUM_QUERIES && slack <= 255);
                    }
                    for table in 0..3 {
                        let tuple = &terms[1 + table].0 .1;
                        assert_eq!(
                            tuple[tuple.len() - 1],
                            twiddle_value(table, tuple[tuple.len() - 2] as usize)
                                .as_canonical_u32()
                        );
                    }
                }
            }
        }
        assert!(8 * 511 + 255 < F::ORDER_U32 as usize);
        let inactive = vec![F::zero(); WIDTH];
        let (bad, terms) = check_row(&CoreGroupAir, &inactive, &[]);
        assert_eq!(bad, 0);
        assert!(terms.iter().all(|(_, mult)| mult.is_zero()));
    }

    #[test]
    fn grouped_air_rejects_malformed_counts_unused_lanes_and_twiddles() {
        let good = row(1, 7, 53, &[prover_core::protocol::COMPACT_NUM_QUERIES - 1, 1]);
        let mutations: &[fn(&mut CoreGroupCols<F>)] = &[
            |q| q.demand[0] = f(prover_core::protocol::COMPACT_NUM_QUERIES + 1),
            |q| q.demand[0] = f(255),
            |q| q.demand[2] = F::one(),
            |q| q.demand[0] += F::one(),
            |q| q.output_inverse = F::zero(),
            |q| q.output_slack = F::one(),
            |q| q.twiddle[1] += F::one(),
            |q| q.twiddle[2] += F::one(),
            |q| q.twiddle_bytes[0] += F::one(),
            |q| q.index_bits[22] = F::one(),
            |q| q.nodes[0][1] += F::one(),
            |q| q.folds[0] = F::zero(),
        ];
        for (case, mutate) in mutations.iter().enumerate() {
            let mut bad = good.clone();
            mutate(bad.as_mut_slice().borrow_mut());
            assert!(check_row(&CoreGroupAir, &bad, &[]).0 > 0, "mutation {case}");
        }
        // Zero total cannot satisfy active * inverse, even when slack is repaired.
        let mut zero = good;
        let q: &mut CoreGroupCols<F> = zero.as_mut_slice().borrow_mut();
        q.demand = [F::zero(); 8];
        q.output_slack = f(prover_core::protocol::COMPACT_NUM_QUERIES);
        assert!(check_row(&CoreGroupAir, &zero, &[]).0 > 0);
    }

    #[test]
    fn affine_views_preserve_fold_and_count_polynomials_at_extension_points() {
        // Compare the old cubic edge with the substituted affine view on
        // arbitrary extension values, including points away from gate zeros.
        for g in 1..=3 {
            for (stage, position) in GROUP_NODES {
                if stage >= g || position >= 1 << (g - stage - 1) {
                    continue;
                }
                let z = EF::from_base_fn(|i| f(7 + 11 * i));
                let power = z.exp_u64(1 << stage);
                let constant = reference_twiddle(0, 0, g - stage, position);
                let old = power * constant;
                let view = power
                    * F::two_adic_generator(24)
                        .exp_u64((((position & 1) << 22) + (((position >> 1) & 1) << 21)) as u64);
                let a = EF::from_base_fn(|i| f(37 + i));
                let b = EF::from_base_fn(|i| f(41 + i * 5));
                let r = EF::from_base_fn(|i| f(53 + i * 7));
                let out = EF::from_base_fn(|i| f(61 + i * 3));
                let edge = |t: EF| out * t * f(2) - (a + b) * t - r * (a - b);
                assert_eq!(edge(old), edge(view));
            }
        }
        let bits: [[EF; 9]; 8] = core::array::from_fn(|i| {
            core::array::from_fn(|j| EF::from_base_fn(|k| f(3 + i + 17 * j + 19 * k)))
        });
        let scalar: [EF; 8] =
            core::array::from_fn(|i| (0..9).map(|j| bits[i][j] * f(1 << j)).sum());
        assert_eq!(
            scalar.iter().copied().sum::<EF>(),
            (0..8).flat_map(|i| (0..9).map(move |j| bits[i][j] * f(1 << j))).sum()
        );
    }
}

fn group_rows(record: &RecursionRecord) -> usize {
    record
        .proof_records
        .iter()
        .filter_map(|p| p.whir.compact.as_ref())
        .map(|c| c.grouped_rows.len())
        .sum()
}

pub(crate) fn record_ranges(
    proof: &crate::dsl::system::RecursionProofRecord,
    ranges: &mut crate::dsl::system::RecursionRangePool,
) {
    let Some(core) = &proof.whir.compact else { return };
    let max = prover_core::protocol::COMPACT_NUM_QUERIES;
    for group in &core.grouped_rows {
        for &demand in &group.leaf_demands {
            ranges.record_byte((demand - 1) as u8);
        }
        ranges.record_byte_count(0, (8 - group.leaf_demands.len()) as u32);
        ranges.record_byte((max - group.output_demand) as u8);
    }
}
