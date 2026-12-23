//! Shared chunk-position certificates embedded in real byte-source controllers.
//! The source owns canonical offset/end/length bytes, the used-byte prefix and
//! its authenticated scope; this helper adds no second data-row family.
use crate::{
    byte::XorByteBuses,
    canonical::{small_inverse, CanonicalBytesCols},
};
use p3_field::{AbstractField, Field, PrimeField32};
use prover_core::ir::air::NativeAirBuilder;

#[repr(C)]
#[derive(Clone, Debug)]
pub struct ChunkCols<T> {
    pub block: [T; 4],
    pub counter: [T; 3],
    pub first: T,
    pub last: T,
    pub chunk_start: T,
    pub block_fifteen: T,
    pub chunk_end: T,
    pub multi: T,
    pub publish_cv: T,
    pub completion: T,
    pub short_root: T,
    pub first_inverse: T,
    pub last_inverse: T,
    pub start_inverse: T,
    pub fifteen_inverse: T,
    pub remaining: [T; 4],
    pub length_delta: [T; 4],
}

impl<T: AbstractField> ChunkCols<T> {
    pub fn chunk(&self) -> T {
        let [lo, hi] = self.counter_limbs();
        lo + hi * T::from_canonical_u32(65536)
    }

    pub fn counter_limbs(&self) -> [T; 2] {
        [
            self.counter[0].clone() + self.counter[1].clone() * T::from_canonical_u16(256),
            self.counter[2].clone(),
        ]
    }
    pub fn flags(&self, active: T) -> T {
        active * T::from_canonical_u8(64)
            + self.chunk_start.clone()
            + self.chunk_end.clone() * T::two()
            + self.short_root.clone() * T::from_canonical_u8(8)
    }
}

pub const POSITION_LOOKUPS: usize = 11;
pub fn precompute<AB: NativeAirBuilder>(
    b: &mut AB,
    q: &ChunkCols<AB::VarMaybeExt>,
    xor: XorByteBuses,
) {
    for byte in q.counter.iter().chain(&q.remaining).chain(&q.length_delta) {
        xor.retain(b, 0, &[byte.clone(), AB::zero_maybe(), byte.clone()]);
    }
}

fn halves<T: AbstractField>(bytes: &[T; 4]) -> [T; 2] {
    core::array::from_fn(|i| {
        bytes[2 * i].clone() + bytes[2 * i + 1].clone() * T::from_canonical_u16(256)
    })
}

/// a+b=out as an integer, not just in the base field. Inputs are certified u16
/// halves; low addition has one Boolean carry and the high half never wraps.
fn add<AB: NativeAirBuilder>(
    b: &mut AB,
    a: [AB::VarMaybeExt; 2],
    rhs: [AB::VarMaybeExt; 2],
    out: [AB::VarMaybeExt; 2],
    gate: AB::VarMaybeExt,
) {
    let carry = (a[0].clone() + rhs[0].clone() - out[0].clone())
        * AB::F::from_canonical_u32(65536).inverse();
    b.assert_zero(gate.clone() * carry.clone() * (carry.clone() - AB::one_maybe()));
    b.assert_zero(gate * (a[1].clone() + rhs[1].clone() + carry - out[1].clone()));
}

/// `nonempty` is the source's first used-byte/word mask. The caller certifies
/// its prefix masks, 0<=used<=64, canonical offsets, and zero unused data bytes.
pub fn eval<AB: NativeAirBuilder>(
    b: &mut AB,
    q: &ChunkCols<AB::VarMaybeExt>,
    active: AB::VarMaybeExt,
    offset: &CanonicalBytesCols<AB::VarMaybeExt>,
    end: &CanonicalBytesCols<AB::VarMaybeExt>,
    length: &CanonicalBytesCols<AB::VarMaybeExt>,
    used: AB::VarMaybeExt,
    nonempty: AB::VarMaybeExt,
) where
    AB::F: PrimeField32,
{
    let one = AB::one_maybe();
    for bit in q.block.iter().chain([
        &q.first,
        &q.last,
        &q.chunk_start,
        &q.block_fifteen,
        &q.chunk_end,
        &q.multi,
        &q.publish_cv,
        &q.completion,
        &q.short_root,
    ]) {
        b.assert_zero(bit.clone() * (bit.clone() - one.clone()));
    }
    for flag in [&q.first, &q.last, &q.chunk_start, &q.block_fifteen, &q.multi] {
        b.assert_zero(flag.clone() * (one.clone() - active.clone()));
    }
    let block = q
        .block
        .iter()
        .enumerate()
        .map(|(i, bit)| bit.clone() * AB::F::from_canonical_u32(1 << i))
        .sum::<AB::VarMaybeExt>();
    let position = block + q.chunk() * AB::F::from_canonical_u8(16);
    b.assert_eq(offset.value(), position * AB::F::from_canonical_u8(64));
    // Both integer sides are multiples of 64. They differ by fewer than 64
    // multiples of p, and p mod 64 is one.
    b.assert_eq(
        offset.bytes[0].clone(),
        q.block[0].clone() * AB::F::from_canonical_u8(64)
            + q.block[1].clone() * AB::F::from_canonical_u8(128),
    );
    add(
        b,
        halves(&offset.bytes),
        [used.clone(), AB::zero_maybe()],
        halves(&end.bytes),
        active.clone(),
    );
    add(b, halves(&end.bytes), halves(&q.remaining), halves(&length.bytes), active.clone());
    let start_sum = q.block.iter().cloned().sum::<AB::VarMaybeExt>();
    let first_sum = start_sum.clone() + q.counter.iter().cloned().sum::<AB::VarMaybeExt>();
    let last_sum = q.remaining.iter().cloned().sum::<AB::VarMaybeExt>();
    let fifteen_sum = AB::VarMaybeExt::from(AB::F::from_canonical_u8(4)) - start_sum.clone();
    for (value, inverse, flag) in [
        (start_sum, &q.start_inverse, &q.chunk_start),
        (first_sum, &q.first_inverse, &q.first),
        (last_sum, &q.last_inverse, &q.last),
        (fifteen_sum, &q.fifteen_inverse, &q.block_fifteen),
    ] {
        b.assert_zero(value.clone() * flag.clone());
        b.assert_eq(value * inverse.clone(), active.clone() - flag.clone());
    }
    b.assert_eq(
        q.chunk_end.clone(),
        q.last.clone() + q.block_fifteen.clone() - q.last.clone() * q.block_fifteen.clone(),
    );
    b.assert_eq(q.publish_cv.clone(), q.chunk_end.clone() * q.multi.clone());
    b.assert_eq(q.completion.clone(), q.last.clone() * q.multi.clone());
    b.assert_eq(q.short_root.clone(), q.last.clone() - q.completion.clone());
    b.assert_zero(
        (active.clone() - q.last.clone())
            * (used - AB::VarMaybeExt::from(AB::F::from_canonical_u8(64))),
    );
    b.assert_zero((active.clone() - q.first.clone()) * (one.clone() - nonempty));
    let n = halves(&length.bytes);
    // A long message has n=1025+delta; a short one has high16=0 and
    // low16+slack=1024. These disjoint integer certificates fix multi on chunk 0.
    let delta = halves(&q.length_delta);
    add(
        b,
        delta.clone(),
        [AB::VarMaybeExt::from(AB::F::from_canonical_u16(1025)), AB::zero_maybe()],
        n.clone(),
        q.multi.clone(),
    );
    let short = active - q.multi.clone();
    b.assert_zero(short.clone() * n[1].clone());
    b.assert_zero(short.clone() * delta[1].clone());
    b.assert_zero(
        short
            * (n[0].clone() + delta[0].clone()
                - AB::VarMaybeExt::from(AB::F::from_canonical_u16(1024))),
    );
}

pub fn position_bytes(offset: u32, end: u32, length: u32) -> ([u8; 3], [u8; 4], [u8; 4]) {
    let [a, b, c, _] = (offset / 1024).to_le_bytes();
    let delta = if length > 1024 { length - 1025 } else { 1024 - length };
    ([a, b, c], (length - end).to_le_bytes(), delta.to_le_bytes())
}

impl<F: PrimeField32> ChunkCols<F> {
    pub fn populate(&mut self, offset: u32, end: u32, length: u32) {
        assert!(
            offset.is_multiple_of(64) && offset <= end && end <= length && length < F::ORDER_U32
        );
        let position = offset / 64;
        self.block = core::array::from_fn(|i| F::from_bool(position & (1 << i) != 0));
        let (counter, remaining, delta) = position_bytes(offset, end, length);
        self.counter = counter.map(F::from_canonical_u8);
        let first = offset == 0;
        let last = end == length;
        let start = position.is_multiple_of(16);
        let fifteen = position % 16 == 15;
        let chunk_end = last || fifteen;
        let multi = length > 1024;
        self.first = F::from_bool(first);
        self.last = F::from_bool(last);
        self.chunk_start = F::from_bool(start);
        self.block_fifteen = F::from_bool(fifteen);
        self.chunk_end = F::from_bool(chunk_end);
        self.multi = F::from_bool(multi);
        self.publish_cv = F::from_bool(chunk_end && multi);
        self.completion = F::from_bool(last && multi);
        self.short_root = F::from_bool(last && !multi);
        let counter_sum: usize = counter.into_iter().map(usize::from).sum();
        self.first_inverse = small_inverse((position & 15).count_ones() as usize + counter_sum);
        self.start_inverse = small_inverse((position & 15).count_ones() as usize);
        self.fifteen_inverse = small_inverse(4 - (position & 15).count_ones() as usize);
        self.remaining = remaining.map(F::from_canonical_u8);
        self.last_inverse = small_inverse(remaining.into_iter().map(usize::from).sum());
        self.length_delta = delta.map(F::from_canonical_u8);
    }
}
