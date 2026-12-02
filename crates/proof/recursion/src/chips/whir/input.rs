//! Authenticated sixteen-value input tiles and the constant-extension sum.
//! Tile chains carry exact unit widths; a separate bounded publisher handles
//! duplicate query demand without multiplying the leaf family's height cap.
use crate::{
    chips::{
        interaction_full_air::RecursionNativeAirBus,
        interaction_registry::{
            CORE_COEFFICIENT_SCHEMA, CORE_DIRECTORY_LENGTH_SCHEMA, CORE_INPUT_CATALOG_SCHEMA,
            CORE_INPUT_CHAIN_SCHEMA, CORE_INPUT_REQUEST_SCHEMA, CORE_INPUT_VALUE_SCHEMA,
            CORE_LEAF_CHAIN_SCHEMA, CORE_UNIT_RESULT_SCHEMA, CORE_UNIT_VALUE_SCHEMA,
        },
        transcript::merkle_path::MerkleLeafBlockBus,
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
use std::collections::BTreeMap;

fn f(i: usize) -> F {
    F::from_canonical_usize(i)
}
fn c<AB: NativeAirBuilder>(i: usize) -> AB::VarMaybeExt {
    AB::VarMaybeExt::from(AB::F::from_canonical_usize(i))
}
fn bits<const N: usize>(i: usize) -> [F; N] {
    core::array::from_fn(|b| f((i >> b) & 1))
}
fn unpack<AB: NativeAirBuilder>(v: &[AB::VarMaybeExt]) -> AB::VarMaybeExt {
    v.iter()
        .enumerate()
        .fold(AB::zero_maybe(), |s, (i, bit)| s + bit.clone() * AB::F::from_canonical_usize(1 << i))
}
fn bit_value<T: AbstractField>(bits: &[T]) -> T {
    bits.iter()
        .enumerate()
        .fold(T::zero(), |s, (i, bit)| s + bit.clone() * T::from_canonical_usize(1 << i))
}
fn boolean<AB: NativeAirBuilder>(b: &mut AB, v: AB::VarMaybeExt) {
    b.assert_zero(v.clone() * (v - AB::one_maybe()));
}
fn one_hot<AB: NativeAirBuilder>(b: &mut AB, v: &[AB::VarMaybeExt], active: AB::VarMaybeExt) {
    for flag in v {
        boolean(b, flag.clone());
    }
    b.assert_eq(v.iter().cloned().fold(AB::zero_maybe(), |s, v| s + v), active);
}
fn height<AB: NativeAirBuilder>(v: &[AB::VarMaybeExt; 20]) -> AB::VarMaybeExt {
    v.iter().enumerate().fold(AB::zero_maybe(), |s, (i, flag)| {
        s + flag.clone() * AB::F::from_canonical_usize(i + 3)
    })
}
fn batch<AB: NativeAirBuilder, const N: usize>(v: &[AB::VarMaybeExt; N]) -> AB::VarMaybeExt {
    if N == 3 {
        v[1].clone() + v[2].clone() * AB::F::from_canonical_usize(2)
    } else {
        v.iter()
            .enumerate()
            .fold(AB::zero_maybe(), |s, (i, bit)| s + bit.clone() * AB::F::from_canonical_usize(i))
    }
}

#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct CoreLeafCols<T, const E: usize, const N: usize = 3> {
    pub proof: T,
    pub batches: [T; N],
    pub heights: [T; 20],
    pub index_bits: [T; 24],
    pub tile_bytes: [T; 3],
    pub width_bytes: [T; 3],
    pub last: T,
    pub slack_bytes: [T; 3],
    pub slack_inverse: T,
    pub masks: [T; 16],
    pub values: [[T; E]; 16],
    pub weights: [[T; 5]; 16],
    pub sum_in: [T; 5],
    pub sum_out: [T; 5],
}
impl<T: AbstractField, const E: usize, const N: usize> CoreLeafCols<T, E, N> {
    pub fn active(&self) -> T {
        self.masks[0].clone()
    }
    pub fn index(&self) -> T {
        bit_value(&self.index_bits)
    }
    pub fn tile(&self) -> T {
        byte_value(&self.tile_bytes)
    }
    pub fn logical_width(&self) -> T {
        byte_value(&self.width_bytes)
    }
}
fn byte_value<T: AbstractField>(bytes: &[T]) -> T {
    bytes.iter().enumerate().fold(T::zero(), |sum, (i, byte)| {
        sum + byte.clone() * T::from_canonical_usize(1 << (8 * i))
    })
}

fn leaf_denominators<AB: NativeAirBuilder<F = F>, const E: usize, const N: usize>(
    b: &AB,
    q: &CoreLeafCols<AB::VarMaybeExt, E, N>,
) -> Vec<AB::VarExt> {
    let batch = batch::<AB, N>(&q.batches);
    let h = height::<AB>(&q.heights);
    let bus = |schema, fields| {
        RecursionNativeAirBus::new(schema).denominator_for_proof(b, q.proof.clone(), fields)
    };
    let chain = |tile, value: &[AB::VarMaybeExt; 5]| {
        let mut fields = vec![batch.clone(), h.clone(), q.index(), tile, q.logical_width()];
        fields.extend(value.iter().cloned());
        fields
    };
    let mut result = vec![
        bus(CORE_LEAF_CHAIN_SCHEMA, chain(q.tile(), &q.sum_in)),
        bus(CORE_LEAF_CHAIN_SCHEMA, chain(q.tile() + c::<AB>(1), &q.sum_out)),
    ];
    let mut final_value = vec![batch.clone(), h.clone(), q.index(), q.logical_width()];
    final_value.extend(q.sum_out.iter().cloned());
    result.push(bus(CORE_UNIT_RESULT_SCHEMA, final_value));
    for i in 0..16 {
        let mut fields = vec![batch.clone(), h.clone(), q.tile() * f(16) + c::<AB>(i)];
        fields.extend(q.weights[i].iter().cloned());
        result.push(bus(CORE_COEFFICIENT_SCHEMA, fields));
    }
    for block in 0..2 * E {
        result.push(MerkleLeafBlockBus::new().denominator(
            b,
            q.proof.clone(),
            batch.clone(),
            batch.clone() * f(32) + h.clone() + c::<AB>(2),
            q.index(),
            q.tile() * f(2 * E) + c::<AB>(block),
            core::array::from_fn(|i| q.masks[(8 * block + i) / E].clone()),
            core::array::from_fn(|i| q.values[(8 * block + i) / E][(8 * block + i) % E].clone()),
        ));
    }
    result
}

const NATIVE_ORIGINALS: u8 = crate::chips::whir::compact::OriginalSlots::Native as u8;
const COMPOSITE_ORIGINALS: u8 = crate::chips::whir::compact::OriginalSlots::Composite as u8;

#[derive(Clone, Copy, Debug, Default)]
pub struct CoreLeafAir<const E: usize, const N: usize = 3, const ROLE: u8 = NATIVE_ORIGINALS>;
impl<const E: usize, const N: usize, const ROLE: u8> BaseAir<F> for CoreLeafAir<E, N, ROLE> {
    fn width(&self) -> usize {
        CoreLeafCols::<u8, E, N>::width()
    }
}
impl<AB: NativeAirBuilder<F = F>, const E: usize, const N: usize, const ROLE: u8> NativeAir<AB>
    for CoreLeafAir<E, N, ROLE>
{
    fn width(&self) -> usize {
        CoreLeafCols::<u8, E, N>::width()
    }
    fn required_max_beta_power(&self) -> usize {
        20
    }
    fn build(&self, b: &mut AB) {
        {
            let q: &CoreLeafCols<AB::VarMaybeExt, E, N> = b.main().borrow();
            for d in leaf_denominators(b, q) {
                b.retain_precomputed(d);
            }
        }
        {
            let reserved =
                b.project_columns((0..CoreLeafCols::<u8, E, N>::width()).map(RowColumn::Main));
            let row = reserved.row_slice(0);
            let q: &CoreLeafCols<AB::VarMaybeExt, E, N> = row.as_ref().borrow();
            b.recv(q.active());
            b.send(q.active() - q.last.clone());
            b.send(q.last.clone());
            for mask in &q.masks {
                b.recv(mask.clone());
            }
            for block in 0..2 * E {
                b.send(q.masks[8 * block / E].clone());
            }
        }
        {
            let reserved =
                b.project_columns((0..CoreLeafCols::<u8, E, N>::width()).map(RowColumn::Main));
            let row = reserved.row_slice(0);
            let q: &CoreLeafCols<AB::VarMaybeExt, E, N> = row.as_ref().borrow();
            boolean(b, q.last.clone());
            one_hot(b, &q.batches, q.active());
            one_hot(b, &q.heights, q.active());
            if E == 5 {
                b.assert_eq(q.batches[N - 1].clone(), q.active());
            } else {
                b.assert_zero(q.batches[N - 1].clone());
            }
            for bit in &q.index_bits {
                boolean(b, bit.clone());
            }
            for i in 5..24 {
                let forbidden =
                    q.heights[..i - 4].iter().cloned().fold(AB::zero_maybe(), |a, h| a + h);
                b.assert_zero(forbidden * q.index_bits[i].clone());
            }
            for bytes in [&q.tile_bytes, &q.width_bytes, &q.slack_bytes] {
                for byte in bytes {
                    crate::chips::primitives::bus::RangeCheckerBus::check_byte(
                        b,
                        byte.clone(),
                        q.active(),
                    );
                }
                crate::chips::primitives::bus::RangeCheckerBus::check_byte(
                    b,
                    bytes[2].clone() * f(8),
                    q.active(),
                );
            }
            let slack = byte_value(&q.slack_bytes);
            let mut count = AB::zero_maybe();
            for i in 0..16 {
                boolean(b, q.masks[i].clone());
                count = count + q.masks[i].clone();
                if i != 0 {
                    b.assert_zero(q.masks[i].clone() * (AB::one_maybe() - q.masks[i - 1].clone()));
                }
                for value in &q.values[i] {
                    b.assert_zero((AB::one_maybe() - q.masks[i].clone()) * value.clone());
                }
            }
            b.assert_zero(
                q.active() * (q.tile() * f(16) + count.clone() + slack.clone() - q.logical_width()),
            );
            b.assert_zero((q.active() - q.last.clone()) * (count - c::<AB>(16)));
            b.assert_zero(q.last.clone() * (AB::one_maybe() - q.active()));
            b.assert_zero(q.last.clone() * slack.clone());
            b.assert_eq(slack * q.slack_inverse.clone(), q.active() - q.last.clone());
            let mut sum = AB::pack_ext_limbs(&q.sum_in);
            for i in 0..16 {
                let v = if E == 5 {
                    AB::pack_ext_limbs(&q.values[i])
                } else {
                    AB::pack_ext_limbs(&[
                        q.values[i][0].clone(),
                        AB::zero_maybe(),
                        AB::zero_maybe(),
                        AB::zero_maybe(),
                        AB::zero_maybe(),
                    ])
                };
                sum = sum + v * AB::pack_ext_limbs(&q.weights[i]);
            }
            b.assert_zero_ext((sum - AB::pack_ext_limbs(&q.sum_out)) * q.active());
        }
    }
}

// Group references, rather than concatenating another full authenticated row.
pub type UnitRows<'a> = BTreeMap<
    (usize, usize, usize),
    Vec<(usize, &'a crate::chips::whir::compact::CoreInputPoolRow)>,
>;
pub fn unit_rows(c: &crate::chips::whir::compact::CompactRecord) -> UnitRows<'_> {
    let mut rows = BTreeMap::<_, Vec<_>>::new();
    for row in &c.pool_rows {
        rows.entry((row.batch, row.log_height, row.index)).or_default().push((row.matrix, row));
    }
    for unit in rows.values_mut() {
        unit.sort_unstable_by_key(|&(matrix, _)| matrix);
    }
    rows
}
impl<const E: usize, const N: usize, const ROLE: u8> CoreLeafAir<E, N, ROLE> {
    fn populated_rows(&self, r: &RecursionRecord) -> usize {
        r.proof_records
            .iter()
            .filter_map(|p| p.whir.compact.as_ref())
            .map(|c| {
                unit_rows(c)
                    .iter()
                    .filter(|((batch, _, _), _)| (*batch == N - 1) == (E == 5))
                    .map(|(_, rows)| {
                        rows.iter().map(|(_, row)| row.values.len() / E).sum::<usize>().div_ceil(16)
                    })
                    .sum::<usize>()
            })
            .sum::<usize>()
    }
}
impl<const E: usize, const N: usize, const ROLE: u8> AirSchema<F> for CoreLeafAir<E, N, ROLE> {
    fn identity(&self) -> ChipIdentity {
        match (ROLE, E) {
            (COMPOSITE_ORIGINALS, 1) => ChipIdentity::Static(StaticChip::WhirRosterLeafBase),
            (COMPOSITE_ORIGINALS, _) => ChipIdentity::Static(StaticChip::WhirRosterLeafExt),
            (_, 1) => ChipIdentity::Static(StaticChip::WhirLeafBase),
            _ => ChipIdentity::Static(StaticChip::WhirLeafExt),
        }
    }
}

impl<const E: usize, const N: usize, const ROLE: u8> RecursionAirRows for CoreLeafAir<E, N, ROLE> {
    fn included(&self, r: &RecursionRecord) -> bool {
        r.proof_records.iter().any(|p| p.whir.compact.is_some())
    }

    fn num_rows(&self, r: &RecursionRecord) -> Option<usize> {
        Some(self.populated_rows(r).max(2).next_power_of_two())
    }

    fn generate_trace(&self, r: &RecursionRecord) -> CompressedMatrix<F> {
        let populated = self.populated_rows(r);
        let rows = populated.max(2).next_power_of_two();
        let width = CoreLeafCols::<u8, E, N>::width();
        let mut data = vec![F::zero(); populated * width];
        let mut destinations = data.chunks_exact_mut(width);
        for proof in &r.proof_records {
            let Some(core) = &proof.whir.compact else {
                continue;
            };
            for ((batch, h, index), rows) in unit_rows(core) {
                if (batch == N - 1) != (E == 5) {
                    continue;
                }
                let width = rows.iter().map(|(_, row)| row.values.len() / E).sum::<usize>();
                let mut columns = rows.iter().flat_map(|&(matrix, row)| {
                    let weights = &core.preparation.coefficients[&h]
                        .iter()
                        .find(|((b, m), _)| *b == batch && *m == matrix)
                        .unwrap()
                        .1;
                    row.values.chunks_exact(E).zip(weights.iter())
                });
                let mut sum = EF::zero();
                for tile in 0..width.div_ceil(16) {
                    let q: &mut CoreLeafCols<F, E, N> = destinations.next().unwrap().borrow_mut();

                    q.proof = f(proof.proof_idx);
                    q.batches[batch] = F::one();
                    q.heights[h - 3] = F::one();

                    q.index_bits = bits(index);

                    q.tile_bytes = core::array::from_fn(|i| f((tile >> (8 * i)) & 255));

                    q.width_bytes = core::array::from_fn(|i| f((width >> (8 * i)) & 255));
                    let count = (width - 16 * tile).min(16);
                    let slack = width - 16 * tile - count;
                    q.last = f(usize::from(slack == 0));
                    q.slack_bytes = core::array::from_fn(|i| f((slack >> (8 * i)) & 255));
                    q.slack_inverse = if slack == 0 { F::zero() } else { f(slack).inverse() };
                    q.sum_in.copy_from_slice(sum.as_base_slice());
                    for i in 0..count {
                        let (value, weight) = columns.next().unwrap();
                        q.masks[i] = F::one();
                        q.values[i].copy_from_slice(value);
                        q.weights[i].copy_from_slice(weight.as_base_slice());
                        let value = if E == 5 {
                            EF::from_base_fn(|i| value[i])
                        } else {
                            EF::from_base(value[0])
                        };
                        sum += value * *weight;
                    }
                    q.sum_out.copy_from_slice(sum.as_base_slice());
                }
            }
        }
        crate::chips::whir::common::compressed_values(data, width, rows.next_power_of_two())
    }
}

#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct CoreInputCols<T, const N: usize = 3, const D: usize = 6> {
    pub endpoint_demand: T,
    pub header_demand: T,
    pub active: T,
    pub proof: T,
    // Endpoint, query aggregate header, or authenticated occupied unit.
    pub kinds: [T; 3],
    pub batches: [T; N],
    pub heights: [T; 20],
    pub maxima: [T; 20],
    pub query_bits: [T; 24],
    pub index_bits: [T; 24],
    pub shifts: [T; 20],
    pub ordinal_bits: [T; D],
    pub directory_bits: [T; D],
    pub width: T,
    pub width_inverse: T,
    pub value: [T; 5],
    pub sum_in: [T; 5],
    pub sum_out: [T; 5],
    pub demand_inverse: T,
    pub demand_bits: [T; 8],
    pub slack_bits: [T; 8],
}
impl<T: AbstractField, const N: usize, const D: usize> CoreInputCols<T, N, D> {
    pub fn nonempty(&self) -> T {
        self.kinds[0].clone() + self.kinds[2].clone()
    }
    pub fn query(&self) -> T {
        bit_value(&self.query_bits)
    }
    pub fn index(&self) -> T {
        bit_value(&self.index_bits)
    }
    pub fn logical_width(&self) -> T {
        self.width.clone()
    }
    pub fn ordinal(&self) -> T {
        bit_value(&self.ordinal_bits)
    }
    pub fn directory_len(&self) -> T {
        bit_value(&self.directory_bits)
    }
    pub fn demand(&self) -> T {
        bit_value(&self.demand_bits)
    }
}
fn input_denominators<AB: NativeAirBuilder<F = F>, const N: usize, const D: usize>(
    b: &AB,
    q: &CoreInputCols<AB::VarMaybeExt, N, D>,
) -> Vec<AB::VarExt> {
    let bus = |schema, fields| {
        RecursionNativeAirBus::new(schema).denominator_for_proof(b, q.proof.clone(), fields)
    };
    let batch_id = batch::<AB, N>(&q.batches);
    let h = height::<AB>(&q.heights);
    let max = height::<AB>(&q.maxima);
    let mut start = vec![batch_id.clone(), h.clone(), q.index(), c::<AB>(0), q.logical_width()];
    start.extend((0..5).map(|_| AB::zero_maybe()));
    let mut unit = vec![batch_id.clone(), h.clone(), q.index(), q.logical_width()];
    unit.extend(q.value.iter().cloned());
    let chain = |step, value: &[AB::VarMaybeExt; 5]| {
        let mut v = vec![max.clone(), q.query(), q.directory_len(), step];
        v.extend(value.iter().cloned());
        v
    };
    let step = q.ordinal();
    let mut input = vec![q.query()];
    input.extend(q.sum_out.iter().cloned());
    vec![
        bus(CORE_LEAF_CHAIN_SCHEMA, start),
        bus(CORE_UNIT_RESULT_SCHEMA, unit.clone()),
        bus(CORE_UNIT_VALUE_SCHEMA, unit),
        bus(CORE_INPUT_REQUEST_SCHEMA, vec![q.query(), max.clone()]),
        bus(CORE_INPUT_VALUE_SCHEMA, input),
        bus(
            CORE_INPUT_CHAIN_SCHEMA,
            chain(
                c::<AB>(0),
                &[
                    AB::zero_maybe(),
                    AB::zero_maybe(),
                    AB::zero_maybe(),
                    AB::zero_maybe(),
                    AB::zero_maybe(),
                ],
            ),
        ),
        bus(CORE_INPUT_CHAIN_SCHEMA, chain(q.directory_len(), &q.sum_out)),
        bus(CORE_INPUT_CATALOG_SCHEMA, vec![q.ordinal(), batch_id, h, q.logical_width()]),
        bus(CORE_INPUT_CHAIN_SCHEMA, chain(step.clone(), &q.sum_in)),
        bus(CORE_INPUT_CHAIN_SCHEMA, chain(step + c::<AB>(1), &q.sum_out)),
        bus(CORE_DIRECTORY_LENGTH_SCHEMA, vec![max, q.directory_len()]),
    ]
}
#[derive(Clone, Copy, Debug, Default)]
pub struct CoreInputAir<const N: usize = 3, const D: usize = 6, const ROLE: u8 = NATIVE_ORIGINALS>;
impl<const N: usize, const D: usize, const ROLE: u8> BaseAir<F> for CoreInputAir<N, D, ROLE> {
    fn width(&self) -> usize {
        CoreInputCols::<u8, N, D>::width()
    }
}
impl<AB: NativeAirBuilder<F = F>, const N: usize, const D: usize, const ROLE: u8> NativeAir<AB>
    for CoreInputAir<N, D, ROLE>
{
    fn width(&self) -> usize {
        CoreInputCols::<u8, N, D>::width()
    }
    fn required_max_beta_power(&self) -> usize {
        13
    }
    fn build(&self, b: &mut AB) {
        {
            let q: &CoreInputCols<AB::VarMaybeExt, N, D> = b.main().borrow();
            for d in input_denominators(b, q) {
                b.retain_precomputed(d);
            }
        }
        {
            let reserved =
                b.project_columns((0..CoreInputCols::<u8, N, D>::width()).map(RowColumn::Main));
            let row = reserved.row_slice(0);
            let q: &CoreInputCols<AB::VarMaybeExt, N, D> = row.as_ref().borrow();
            let endpoint = q.kinds[0].clone();
            let header = q.kinds[1].clone();
            let unit = q.kinds[2].clone();
            b.send(endpoint.clone());
            b.recv(endpoint.clone());
            b.send(q.endpoint_demand.clone() - unit.clone());
            b.recv(q.header_demand.clone());
            b.send(q.header_demand.clone());
            b.send(header.clone());
            b.recv(header.clone());
            b.recv(unit.clone());
            b.recv(unit.clone());
            b.send(unit.clone());
            b.recv(header);
        }
        {
            let reserved =
                b.project_columns((0..CoreInputCols::<u8, N, D>::width()).map(RowColumn::Main));
            let row = reserved.row_slice(0);
            let q: &CoreInputCols<AB::VarMaybeExt, N, D> = row.as_ref().borrow();
            boolean(b, q.active.clone());
            one_hot(b, &q.kinds, q.active.clone());
            let endpoint = q.kinds[0].clone();
            let header = q.kinds[1].clone();
            let unit = q.kinds[2].clone();
            one_hot(b, &q.batches, endpoint.clone() + unit.clone());
            one_hot(b, &q.heights, endpoint.clone() + unit.clone());
            one_hot(b, &q.maxima, header.clone() + unit.clone());
            for bit in &q.query_bits {
                boolean(b, bit.clone());
            }
            for bit in &q.index_bits {
                boolean(b, bit.clone());
            }
            for i in 5..24 {
                let forbidden = |flags: &[AB::VarMaybeExt; 20]| {
                    flags[..i - 4].iter().cloned().fold(AB::zero_maybe(), |a, h| a + h)
                };
                b.assert_zero(forbidden(&q.maxima) * q.query_bits[i].clone());
                b.assert_zero(forbidden(&q.heights) * q.index_bits[i].clone());
            }

            for bit in &q.ordinal_bits {
                boolean(b, bit.clone());
            }
            for bit in &q.directory_bits {
                boolean(b, bit.clone());
            }
            b.assert_eq(q.logical_width() * q.width_inverse.clone(), q.nonempty());
            b.assert_zero((q.active.clone() - q.nonempty()) * q.logical_width());
            // Every directory unit is occupied and must have physical height at most H.
            one_hot(b, &q.shifts, unit.clone());
            let shift = q
                .shifts
                .iter()
                .enumerate()
                .fold(AB::zero_maybe(), |s, (i, v)| s + v.clone() * f(i));
            b.assert_zero(
                unit.clone() * (height::<AB>(&q.maxima) - height::<AB>(&q.heights) - shift),
            );
            for s in 0..20 {
                b.assert_zero(q.shifts[s].clone() * (q.index() - unpack::<AB>(&q.query_bits[s..])));
            }
            b.assert_zero(endpoint.clone() * q.query());
            for bit in q.demand_bits.iter().chain(&q.slack_bits) {
                boolean(b, bit.clone());
            }
            b.assert_eq(q.endpoint_demand.clone(), endpoint.clone() * q.demand());
            b.assert_eq(q.header_demand.clone(), header.clone() * q.demand());
            let weighted = endpoint.clone() + header.clone();
            b.assert_eq(
                q.demand() + unpack::<AB>(&q.slack_bits),
                weighted.clone() * f(prover_core::protocol::COMPACT_NUM_QUERIES),
            );
            b.assert_eq(q.demand() * q.demand_inverse.clone(), weighted);
            for limb in 0..5 {
                b.assert_zero(
                    unit.clone()
                        * (q.sum_out[limb].clone()
                            - q.sum_in[limb].clone()
                            - q.value[limb].clone()),
                );
            }
        }
    }
}
impl<const N: usize, const D: usize, const ROLE: u8> CoreInputAir<N, D, ROLE> {
    fn populated_rows(&self, r: &RecursionRecord) -> usize {
        r.proof_records
            .iter()
            .filter_map(|p| p.whir.compact.as_ref())
            .map(|c| {
                unit_rows(c).len()
                    + (1 + directory(c).len())
                        * c.queries.iter().copied().collect::<std::collections::BTreeSet<_>>().len()
            })
            .sum::<usize>()
    }
}
impl<const N: usize, const D: usize, const ROLE: u8> AirSchema<F> for CoreInputAir<N, D, ROLE> {
    fn identity(&self) -> ChipIdentity {
        match ROLE {
            COMPOSITE_ORIGINALS => ChipIdentity::Static(StaticChip::WhirRosterInput),
            _ => ChipIdentity::Static(StaticChip::WhirInput),
        }
    }
}

impl<const N: usize, const D: usize, const ROLE: u8> RecursionAirRows for CoreInputAir<N, D, ROLE> {
    fn included(&self, r: &RecursionRecord) -> bool {
        r.proof_records.iter().any(|p| p.whir.compact.is_some())
    }

    fn num_rows(&self, r: &RecursionRecord) -> Option<usize> {
        Some(self.populated_rows(r).max(2).next_power_of_two())
    }

    fn generate_trace(&self, r: &RecursionRecord) -> CompressedMatrix<F> {
        let populated = self.populated_rows(r);
        let rows = populated.max(2).next_power_of_two();
        let mut data = vec![F::zero(); populated * CoreInputCols::<u8, N, D>::width()];
        let mut destinations = data.chunks_exact_mut(CoreInputCols::<u8, N, D>::width());
        for proof in &r.proof_records {
            let Some(core) = &proof.whir.compact else {
                continue;
            };
            let max = core.inventory.physical_height;
            let mut frequencies = BTreeMap::<usize, usize>::new();
            for &q in &core.queries {
                *frequencies.entry(q).or_default() += 1;
            }
            let directory = directory(core);
            let mut units = BTreeMap::new();
            for ((batch, h, index), rows) in unit_rows(core) {
                let e = if batch == N - 1 { 5 } else { 1 };
                let width = rows.iter().map(|(_, r)| r.values.len() / e).sum();
                let value = rows
                    .iter()
                    .map(|&(matrix, row)| {
                        let weights = &core.preparation.coefficients[&h]
                            .iter()
                            .find(|((b, m), _)| *b == batch && *m == matrix)
                            .unwrap()
                            .1;
                        row.values
                            .chunks_exact(e)
                            .zip(weights)
                            .map(|(v, &q)| {
                                (if e == 5 {
                                    EF::from_base_fn(|i| v[i])
                                } else {
                                    EF::from_base(v[0])
                                }) * q
                            })
                            .sum::<EF>()
                    })
                    .sum::<EF>();
                units.insert((batch, h, index), value);
                let q: &mut CoreInputCols<F, N, D> = destinations.next().unwrap().borrow_mut();
                q.active = F::one();
                q.proof = f(proof.proof_idx);
                q.kinds[0] = F::one();
                q.batches[batch] = F::one();
                q.heights[h - 3] = F::one();

                q.index_bits = bits(index);

                q.width = f(width);

                q.width_inverse = q.logical_width().inverse();
                q.value.copy_from_slice(value.as_base_slice());
                let demand = frequencies.keys().filter(|&&g| g >> (max - h) == index).count();
                fill_demand(q, demand);
            }
            for (query, demand) in frequencies {
                let header: &mut CoreInputCols<F, N, D> = destinations.next().unwrap().borrow_mut();
                header.active = F::one();
                header.proof = f(proof.proof_idx);
                header.kinds[1] = F::one();
                header.maxima[max - 3] = F::one();

                header.query_bits = bits(query);
                fill_demand(header, demand);

                header.directory_bits = bits(directory.len());
                let mut sum = EF::zero();
                for (ordinal, &(batch, h, width)) in directory.iter().enumerate() {
                    let q: &mut CoreInputCols<F, N, D> = destinations.next().unwrap().borrow_mut();
                    q.active = F::one();
                    q.proof = f(proof.proof_idx);
                    q.kinds[2] = F::one();
                    q.batches[batch] = F::one();
                    q.heights[h - 3] = F::one();
                    q.maxima[max - 3] = F::one();

                    q.query_bits = bits(query);

                    q.ordinal_bits = bits(ordinal);

                    q.directory_bits = bits(directory.len());

                    q.width = f(width);
                    let index = query >> (max - h);

                    q.index_bits = bits(index);
                    q.shifts[max - h] = F::one();

                    q.width_inverse = q.logical_width().inverse();
                    let value = units[&(batch, h, index)];
                    q.value.copy_from_slice(value.as_base_slice());
                    q.sum_in.copy_from_slice(sum.as_base_slice());
                    sum += value;
                    q.sum_out.copy_from_slice(sum.as_base_slice());
                }
                header.sum_out.copy_from_slice(sum.as_base_slice());
            }
        }
        for row in data.chunks_exact_mut(CoreInputCols::<u8, N, D>::width()) {
            let q: &mut CoreInputCols<F, N, D> = row.borrow_mut();
            q.endpoint_demand = q.kinds[0] * q.demand();
            q.header_demand = q.kinds[1] * q.demand();
        }
        crate::chips::whir::common::compressed_values(
            data,
            CoreInputCols::<u8, N, D>::width(),
            rows.next_power_of_two(),
        )
    }
}
fn fill_demand<const N: usize, const D: usize>(q: &mut CoreInputCols<F, N, D>, demand: usize) {
    q.demand_bits = bits(demand);
    q.demand_inverse = q.demand().inverse();
    q.slack_bits = bits(prover_core::protocol::COMPACT_NUM_QUERIES - demand);
}

/// Complete layout widths, before query aliasing and independent of witness rows.
pub fn catalog_widths(core: &crate::chips::whir::compact::CompactRecord) -> Vec<[usize; 20]> {
    let mut widths = vec![[0; 20]; core.inventory.iopp_base()];
    for (slot, layout) in core.inventory.layouts.iter().enumerate() {
        let batch = core.inventory.slot(slot);
        for pool in layout.pools() {
            widths[batch][pool.physical_log_height - 3] +=
                pool.blocks * (1 << pool.tail_log_height);
        }
    }
    widths
}
pub fn directory(core: &crate::chips::whir::compact::CompactRecord) -> Vec<(usize, usize, usize)> {
    catalog_widths(core)
        .into_iter()
        .enumerate()
        .flat_map(|(batch, widths)| {
            (3..=22)
                .rev()
                .filter_map(move |h| (widths[h - 3] != 0).then_some((batch, h, widths[h - 3])))
        })
        .collect()
}

#[cfg(test)]
mod stage_b_tests {
    use super::*;
    use crate::chips::interaction_full_air::record_check::check_row;

    fn tiles<const E: usize>() {
        for width in 1usize..=35 {
            let mut sum = EF::zero();
            for tile in 0..width.div_ceil(16) {
                let mut row = vec![F::zero(); CoreLeafCols::<u8, E>::width()];
                let q: &mut CoreLeafCols<F, E> = row.as_mut_slice().borrow_mut();

                q.batches[if E == 5 { 2 } else { 1 }] = F::one();
                q.heights[0] = F::one();

                q.index_bits = bits(7);

                q.tile_bytes = core::array::from_fn(|i| f((tile >> (8 * i)) & 255));

                q.width_bytes = core::array::from_fn(|i| f((width >> (8 * i)) & 255));
                let count = (width - 16 * tile).min(16);
                let slack = width - 16 * tile - count;
                q.last = f(usize::from(slack == 0));
                q.slack_bytes = core::array::from_fn(|i| f((slack >> (8 * i)) & 255));
                q.slack_inverse = if slack == 0 { F::zero() } else { f(slack).inverse() };
                q.sum_in.copy_from_slice(sum.as_base_slice());
                for i in 0..count {
                    q.masks[i] = F::one();
                    q.values[i] = core::array::from_fn(|e| f(17 + (16 * tile + i) * E + e));
                    let weight = EF::from_base_fn(|e| f(3 + (16 * tile + i) * 7 + e * 13));
                    q.weights[i].copy_from_slice(weight.as_base_slice());
                    let value = if E == 5 {
                        EF::from_base_slice(&q.values[i])
                    } else {
                        EF::from_base(q.values[i][0])
                    };
                    sum += value * weight;
                }
                q.sum_out.copy_from_slice(sum.as_base_slice());
                let (_, terms) = check_row(&CoreLeafAir::<E>, &row, &[]);
                assert_eq!(check_row(&CoreLeafAir::<E>, &row, &[]).0, 0);
                let chunks = terms
                    .iter()
                    .filter(|(k, m)| k.1[0] == 1004 && !m.is_zero())
                    .collect::<Vec<_>>();
                assert_eq!(chunks.len(), (count * E).div_ceil(8));
                for (chunk, (key, mult)) in chunks.iter().enumerate() {
                    assert_eq!(*mult, F::one());
                    // Payload: proof, batch, commitment, index, chunk ordinal,
                    // packed eight-bit mask, then eight flattened base coordinates.
                    assert_eq!(key.1[5] as usize, tile * 2 * E + chunk);
                    let mask =
                        (0..8).fold(0, |m, i| m | (usize::from((8 * chunk + i) / E < count) << i));
                    assert_eq!(key.1[6] as usize, mask);
                    for i in 0..8 {
                        let flat = 8 * chunk + i;
                        let expected =
                            if flat / E < count { 17 + (16 * tile) * E + flat } else { 0 };
                        assert_eq!(key.1.get(7 + i).copied().unwrap_or(0) as usize, expected);
                    }
                }
                let q: &mut CoreLeafCols<F, E> = row.as_mut_slice().borrow_mut();

                q.width_bytes = core::array::from_fn(|i| f(((width + 1) >> (8 * i)) & 255));
                assert_ne!(check_row(&CoreLeafAir::<E>, &row, &[]).0, 0, "forged last-tile width");
            }
        }
        assert_eq!(
            check_row(&CoreLeafAir::<E>, &vec![F::zero(); CoreLeafCols::<u8, E>::width()], &[]).0,
            0
        );
    }
    #[test]
    fn tile16_base_ext_basis_stride_and_partial_chunks() {
        tiles::<1>();
        tiles::<5>();
    }

    #[test]
    fn sparse_projection_is_exact_and_aliases_have_distinct_demands() {
        for hmax in 3..=22 {
            for h in 3..=hmax {
                let shift = hmax - h;
                let query = (1usize << (hmax + 1)) + 3;
                let mut row = vec![F::zero(); CoreInputCols::<u8>::width()];
                let q: &mut CoreInputCols<F> = row.as_mut_slice().borrow_mut();
                q.active = F::one();
                q.kinds[2] = F::one();
                q.batches[1] = F::one();
                q.heights[h - 3] = F::one();
                q.maxima[hmax - 3] = F::one();

                q.query_bits = bits(query);

                q.index_bits = bits(query >> shift);
                q.shifts[shift] = F::one();

                q.width = f(8);
                q.width_inverse = f(8).inverse();

                q.ordinal_bits = bits(2);

                q.directory_bits = bits(3);
                assert_eq!(check_row(&CoreInputAir::<3, 6>, &row, &[]).0, 0);
                let before = check_row(&CoreInputAir::<3, 6>, &row, &[]).1;
                let q: &mut CoreInputCols<F> = row.as_mut_slice().borrow_mut();

                q.ordinal_bits = bits(1);
                assert_eq!(check_row(&CoreInputAir::<3, 6>, &row, &[]).0, 0);
                assert_ne!(
                    before,
                    check_row(&CoreInputAir::<3, 6>, &row, &[]).1,
                    "skip/duplicate changes authenticated ordinal and coverage edges"
                );
                let q: &mut CoreInputCols<F> = row.as_mut_slice().borrow_mut();

                q.index_bits = bits((query >> shift) + 1);
                assert_ne!(check_row(&CoreInputAir::<3, 6>, &row, &[]).0, 0, "projected index");
                let positions = [query, query, query ^ 1];
                let distinct = positions.into_iter().collect::<std::collections::BTreeSet<_>>();
                let endpoint_uses =
                    distinct.iter().filter(|&&g| g >> shift == query >> shift).count();
                let raw_uses = positions.iter().filter(|&&g| g >> shift == query >> shift).count();
                assert_eq!(raw_uses, endpoint_uses + 1);
            }
        }
        assert_eq!(
            check_row(&CoreInputAir::<3, 6>, &vec![F::zero(); CoreInputCols::<u8>::width()], &[]).0,
            0
        );
    }
}

pub(crate) fn record_leaf_ranges(
    proof: &crate::dsl::system::RecursionProofRecord,
    ranges: &mut crate::dsl::system::RecursionRangePool,
) {
    let Some(core) = &proof.whir.compact else { return };
    let last = core.inventory.iopp_base() - 1;
    for ((batch, _, _), rows) in unit_rows(core) {
        let encoding = if batch == last { 5 } else { 1 };
        let width = rows.iter().map(|(_, row)| row.values.len() / encoding).sum::<usize>();
        for tile in 0..width.div_ceil(16) {
            let slack = width.saturating_sub(16 * (tile + 1));
            for value in [tile, width, slack] {
                let [lo, mid, hi, _] = (value as u32).to_le_bytes();
                for byte in [lo, mid, hi, hi * 8] {
                    ranges.record_byte(byte);
                }
            }
        }
    }
}
