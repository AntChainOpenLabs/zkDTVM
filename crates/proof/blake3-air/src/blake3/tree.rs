//! Unit-weight internal chunk-tree routing. PCS query multiplicities belong to
//! the outer source controller and never enter these interval edges.
use super::{CompressionInput, PAYLOAD_FIELDS};
use crate::byte::XorByteBuses;
use core::{borrow::Borrow, mem::size_of};
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field};
use p3_matrix::{dense::RowMajorMatrix, Matrix};
use prover_core::{
    ir::air::{NativeAir, NativeAirBuilder, RowColumn},
    protocol::blake3::{self as native, Purpose},
};

/// proof, purpose, source family, and six authenticated source coordinates.
/// Merkle coordinates are commitment/unit/level/index/width/injects; FS and fixed
/// encoders use their existing flush or kind/index coordinates, with zero fill.
pub const SCOPE_FIELDS: usize = 9;
pub type Scope<T> = [T; SCOPE_FIELDS];

#[derive(Clone, Copy, Debug)]
pub struct Buses {
    pub xor: XorByteBuses,
    pub compression: u32,
    pub context: u32,
    pub power: u32,
    pub cv: u32,
    pub completion: u32,
    pub result: u32,
}
impl Buses {
    pub fn denominator<AB: NativeAirBuilder>(
        &self,
        b: &AB,
        schema: u32,
        values: impl IntoIterator<Item = AB::VarMaybeExt>,
    ) -> AB::VarExt {
        let value = AB::VarMaybeExt::from(AB::F::from_canonical_u32(schema));
        let value = if schema == self.compression || schema == self.context || schema == self.power
        {
            value
        } else {
            b.private_lookup_schema(value)
        };
        b.lookup_denominator(
            AB::VarMaybeExt::from(AB::F::from_canonical_u32(self.xor.kind)),
            core::iter::once(value).chain(values),
        )
    }
}

/// Two bytes and five Boolean bits, representing an integer in [0, 2^21).
#[repr(C)]
#[derive(Clone, Debug)]
pub struct Uint21<T> {
    pub low: [T; 2],
    pub high: [T; 5],
}
impl<T: AbstractField> Uint21<T> {
    pub fn value(&self) -> T {
        self.low[0].clone()
            + self.low[1].clone() * T::from_canonical_u16(256)
            + self
                .high
                .iter()
                .enumerate()
                .map(|(i, bit)| bit.clone() * T::from_canonical_usize(1 << (16 + i)))
                .sum::<T>()
    }
}
impl<F: Field> Uint21<F> {
    pub fn populate(&mut self, value: u32) {
        assert!(value < 1 << 21);
        self.low = [value as u8, (value >> 8) as u8].map(F::from_canonical_u8);
        self.high = core::array::from_fn(|i| F::from_bool(value & (1 << (16 + i)) != 0));
    }
}
fn range_precompute<AB: NativeAirBuilder>(
    b: &mut AB,
    q: &Uint21<AB::VarMaybeExt>,
    xor: XorByteBuses,
) {
    for byte in &q.low {
        xor.retain(b, 0, &[byte.clone(), AB::zero_maybe(), byte.clone()]);
    }
}
fn range_eval<AB: NativeAirBuilder>(b: &mut AB, q: &Uint21<AB::VarMaybeExt>) {
    for bit in &q.high {
        b.assert_zero(bit.clone() * (bit.clone() - AB::one_maybe()));
    }
}

#[repr(C)]
#[derive(AlignedBorrow, Clone, Debug)]
pub struct MergeCols<T> {
    pub scope: Scope<T>,
    pub active: T,
    pub root: T,
    pub length: T,
    pub start: Uint21<T>,
    pub exponent: T,
    pub split: T,
    /// k - 1 - split and 2*split - k certify split < k <= 2*split.
    pub left_slack: Uint21<T>,
    pub right_slack: Uint21<T>,
    /// 2^21 - (start + k), with no field wrap.
    pub end_slack: Uint21<T>,
    pub key: [T; 16],
    pub left: [T; 16],
    pub right: [T; 16],
    pub output: [T; 16],
}
pub const MERGE_WIDTH: usize = size_of::<MergeCols<u8>>();
impl<T: AbstractField> MergeCols<T> {
    pub fn count(&self) -> T {
        self.split.clone() + T::one() + self.left_slack.value()
    }
    fn cv(&self, start: T, count: T, value: &[T; 16]) -> Vec<T> {
        self.scope.iter().cloned().chain([start, count]).chain(value.iter().cloned()).collect()
    }
    fn completion(&self) -> Vec<T> {
        self.scope.iter().cloned().chain([self.length.clone(), self.count()]).collect()
    }
    fn result(&self) -> Vec<T> {
        self.scope
            .iter()
            .cloned()
            .chain([self.length.clone()])
            .chain(self.output.iter().cloned())
            .collect()
    }
    fn compression(&self) -> Vec<T> {
        self.key
            .iter()
            .chain(self.left.iter())
            .chain(self.right.iter())
            .cloned()
            .chain([
                T::zero(),
                T::zero(),
                T::from_canonical_u8(64),
                T::from_canonical_u8(68) + self.root.clone() * T::from_canonical_u8(8),
            ])
            .chain(self.output.iter().cloned())
            .collect()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MergeAir {
    pub buses: Buses,
}
impl<F: Field> BaseAir<F> for MergeAir {
    fn width(&self) -> usize {
        MERGE_WIDTH
    }
}
impl<AB: NativeAirBuilder> NativeAir<AB> for MergeAir {
    fn width(&self) -> usize {
        MERGE_WIDTH
    }
    fn num_public_values(&self) -> usize {
        0
    }
    fn required_max_beta_power(&self) -> usize {
        PAYLOAD_FIELDS + 1
    }
    fn build(&self, b: &mut AB) {
        {
            let q: &MergeCols<AB::VarMaybeExt> = b.main().borrow();
            let q = q.clone();
            for range in [&q.start, &q.left_slack, &q.right_slack, &q.end_slack] {
                range_precompute(b, range, self.buses.xor);
            }
            for (schema, values) in [
                (
                    self.buses.context,
                    core::iter::once(q.scope[1].clone()).chain(q.key.iter().cloned()).collect(),
                ),
                (self.buses.power, vec![q.exponent.clone(), q.split.clone()]),
                (self.buses.compression, q.compression()),
                (self.buses.cv, q.cv(q.start.value(), q.split.clone(), &q.left)),
                (
                    self.buses.cv,
                    q.cv(q.start.value() + q.split.clone(), q.count() - q.split.clone(), &q.right),
                ),
                (self.buses.cv, q.cv(q.start.value(), q.count(), &q.output)),
                (self.buses.completion, q.completion()),
                (self.buses.result, q.result()),
            ] {
                let d = self.buses.denominator(b, schema, values);
                b.retain_precomputed(d);
            }
        }
        {
            let reserved = b.project_columns((0..MERGE_WIDTH).map(RowColumn::Main));
            let row = reserved.row_slice(0);
            let q: &MergeCols<AB::VarMaybeExt> = row.as_ref().borrow();
            for _ in 0..8 {
                b.recv(AB::one_maybe());
            }
            // Context, power, compression, and ordered children are unit requests.
            for _ in 0..5 {
                b.recv(q.active.clone());
            }
            b.send(q.active.clone() - q.root.clone());
            b.recv(q.root.clone());
            b.send(q.root.clone());
        }
        {
            let reserved = b.project_columns((0..MERGE_WIDTH).map(RowColumn::Main));
            let row = reserved.row_slice(0);
            let q: &MergeCols<AB::VarMaybeExt> = row.as_ref().borrow();
            for flag in [&q.active, &q.root] {
                b.assert_zero(flag.clone() * (flag.clone() - AB::one_maybe()));
            }
            b.assert_zero(q.root.clone() * (AB::one_maybe() - q.active.clone()));
            for range in [&q.start, &q.left_slack, &q.right_slack, &q.end_slack] {
                range_eval(b, range);
            }
            // All addends are bounded by the fixed 2^20 split and 21-bit slacks;
            // both equations are integer equalities, with totals below the field.
            b.assert_eq(q.count() + q.right_slack.value(), q.split.clone() * AB::F::two());
            b.assert_eq(
                q.start.value() + q.count() + q.end_slack.value(),
                AB::VarMaybeExt::from(AB::F::from_canonical_u32(1 << 21)),
            );
            b.assert_zero(q.root.clone() * q.start.value());
            b.assert_zero((AB::one_maybe() - q.root.clone()) * q.length.clone());
        }
    }
}

impl<F: Field> MergeCols<F> {
    pub fn populate(
        &mut self,
        scope: Scope<F>,
        purpose: Purpose,
        start: u32,
        count: u32,
        root_length: Option<u32>,
        left: [u32; 8],
        right: [u32; 8],
        compression: impl FnOnce(CompressionInput) -> [u32; 8],
    ) -> [u32; 8] {
        let split = native::left_chunks(count as usize) as u32;
        self.scope = scope;
        self.active = F::one();
        self.root = F::from_bool(root_length.is_some());
        self.length = F::from_canonical_u32(root_length.unwrap_or(0));
        self.start.populate(start);
        self.exponent = F::from_canonical_u32(split.trailing_zeros());
        self.split = F::from_canonical_u32(split);
        self.left_slack.populate(count - 1 - split);
        self.right_slack.populate(2 * split - count);
        self.end_slack.populate((1 << 21) - start - count);
        let limbs = |words: [u32; 8]| {
            core::array::from_fn(|i| F::from_canonical_u16((words[i / 2] >> (16 * (i % 2))) as u16))
        };
        self.key = limbs(purpose.key_words());
        self.left = limbs(left);
        self.right = limbs(right);
        let mut block = [0; 16];
        block[..8].copy_from_slice(&left);
        block[8..].copy_from_slice(&right);
        let output = compression(CompressionInput {
            cv: purpose.key_words(),
            block,
            counter: 0,
            block_len: 64,
            flags: 68 | if root_length.is_some() { 8 } else { 0 },
        });
        self.output = limbs(output);
        output
    }
}

/// One fixed owner supplies independent context and split-power schemas.
pub use native::{CONSTANT_HEIGHT, CONSTANT_PREP_WIDTH};
pub fn constant_trace<F: Field>() -> RowMajorMatrix<F> {
    RowMajorMatrix::new(
        (0..CONSTANT_HEIGHT).flat_map(native::constant_row::<F>).collect(),
        CONSTANT_PREP_WIDTH,
    )
}
#[derive(Clone, Copy, Debug)]
pub struct ConstantsAir {
    pub buses: Buses,
}
impl<F: Field> BaseAir<F> for ConstantsAir {
    fn width(&self) -> usize {
        2
    }
}
impl<AB: NativeAirBuilder> NativeAir<AB> for ConstantsAir {
    fn width(&self) -> usize {
        2
    }
    fn num_public_values(&self) -> usize {
        0
    }
    fn required_max_beta_power(&self) -> usize {
        18
    }
    fn build(&self, b: &mut AB) {
        {
            let fixed = b.preprocessed().to_vec();
            for (schema, values) in
                [(self.buses.context, &fixed[..17]), (self.buses.power, &fixed[17..])]
            {
                let d = self.buses.denominator(b, schema, values.iter().cloned());
                b.retain_precomputed(d);
            }
        }
        {
            let reserved = b.project_columns(vec![RowColumn::Main(0), RowColumn::Main(1)]);
            let row = reserved.row_slice(0);
            b.send(row[0].clone());
            b.send(row[1].clone());
        }
    }
}
