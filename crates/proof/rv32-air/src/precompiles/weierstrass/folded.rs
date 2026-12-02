//! Shared affine RAM and fixed-limb field witnesses.
// Derived from the SP1 short-Weierstrass precompiles. See the workspace license.

use core::mem::{offset_of, size_of};

use curves::{
    params::{FieldParameters, FixedArray},
    weierstrass::WeierstrassParameters,
};
use derive::AlignedBorrow;
use p3_field::{AbstractField, Field};
use prover_core::ir::air::{NativeAirBuilder, RowColumn};
use ruint::Uint;
use rv32::byte::ByteRecord;

use crate::{
    bytes::air::{slice_u16_range_lookup, slice_u8_range_precompute_lc, u16_range_precompute_lc},
    gadgets::field::{
        folded::{folded_product, radix_delta},
        lt_u16::FieldLtU16,
    },
    precompiles::ram::{ram_lookup, word_limbs, HalfWriteSlot, RamBindings, RamSlot},
};

pub(super) type FieldOf<E> = <E as curves::EllipticCurveParameters>::BaseField;
pub(super) type Digits<P> = FixedArray<u8, <P as curves::params::FieldParameters>::Limbs>;
pub(super) type Halves<P> = FixedArray<u16, <P as curves::params::FieldParameters>::U16Limbs>;
pub(super) const CARRY_BITS: u8 = 15;

pub(super) const fn single_offset<P: FieldParameters>() -> i64 {
    if P::NB_LIMBS == 32 {
        16_384
    } else {
        19_456
    }
}

pub(super) const fn mixed_offset<P: FieldParameters>() -> i64 {
    if P::NB_LIMBS == 32 {
        12_288
    } else {
        12_600
    }
}

#[derive(Debug, Clone)]
#[repr(C)]
pub(super) struct PointAccess<T, P: FieldParameters> {
    x: FixedArray<RamSlot<T>, P::WordsFieldElement>,
    y: FixedArray<HalfWriteSlot<T>, P::WordsFieldElement>,
}

impl<F: Field, P: FieldParameters> PointAccess<F, P> {
    pub(super) fn populate(
        &mut self,
        before: &[u32],
        after: &[u32],
        bytes: &mut impl ByteRecord,
    ) -> (Digits<P>, Digits<P>) {
        let words = P::NB_LIMBS / 4;
        let (x, y) = after.split_at(words);
        for (slot, (&old, &value)) in self.x.iter_mut().zip(before.iter().zip(x)) {
            slot.populate_state(old, value);
            bytes.add_u8_range_checks(&value.to_le_bytes());
        }
        for (slot, (&old, &value)) in self.y.iter_mut().zip(before[words..].iter().zip(y)) {
            slot.prev = old.into();
            slot.after = word_limbs(value);
            bytes.add_u16_range_checks(&[value as u16, (value >> 16) as u16]);
        }
        (
            x.iter().flat_map(|v| v.to_le_bytes()).collect(),
            y.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
    }
}

impl<T: AbstractField, P: FieldParameters> PointAccess<T, P> {
    pub(super) fn precompute<AB: NativeAirBuilder<VarMaybeExt = T>>(
        &self,
        b: &mut AB,
        address: T,
        ram: &mut RamBindings<'_, AB>,
    ) {
        let n = P::NB_LIMBS;
        for (i, slot) in self.x.iter().enumerate() {
            ram.bind(
                b,
                address.clone() + T::from_canonical_usize(i * 4),
                &slot.prev_value,
                &slot.access,
            );
            slice_u8_range_precompute_lc(b, &slot.access.0);
        }
        for (i, slot) in self.y.iter().enumerate() {
            ram.bind_half(b, address.clone() + T::from_canonical_usize(n + i * 4), slot);
        }
    }

    pub(super) fn lookup<AB: NativeAirBuilder<VarMaybeExt = T>>(
        b: &mut AB,
        active: T,
        check_before: bool,
    ) {
        for _ in 0..P::NB_LIMBS / 2 {
            ram_lookup(b, active.clone(), check_before);
            slice_u16_range_lookup(b, active.clone(), 2);
        }
    }

    pub(super) fn input_bytes(&self) -> [FixedArray<T, P::Limbs>; 2] {
        [
            self.x.iter().flat_map(|slot| slot.prev_value.0.clone()).collect(),
            self.y.iter().flat_map(|slot| slot.prev.0.clone()).collect(),
        ]
    }
}

impl<P: FieldParameters> PointAccess<u8, P> {
    pub(super) fn reserved(base: usize) -> impl Iterator<Item = RowColumn> {
        let word = P::NB_LIMBS / 4;
        let y = base + offset_of!(Self, y);
        let x = (0..word).flat_map(move |i| {
            let start = base + i * size_of::<RamSlot<u8>>() + offset_of!(RamSlot<u8>, access);
            start..start + 4
        });
        x.chain((0..word).flat_map(move |i| {
            let start =
                y + i * size_of::<HalfWriteSlot<u8>>() + offset_of!(HalfWriteSlot<u8>, after);
            start..start + 2
        }))
        .map(RowColumn::Main)
    }
}

#[derive(AlignedBorrow, Debug, Clone)]
#[repr(C)]
pub(super) struct OutputRange<T, P: FieldParameters> {
    x: FieldLtU16<T, P::U16Carries>,
    y: FieldLtU16<T, P::U16Carries>,
}

pub(super) fn halves<P: FieldParameters>(bytes: &[u8]) -> Halves<P> {
    bytes.chunks_exact(2).map(|limbs| u16::from_le_bytes([limbs[0], limbs[1]])).collect()
}

impl<F: Field, P: FieldParameters> OutputRange<F, P> {
    pub(super) fn pad(&mut self) {
        *self.x.flags.last_mut().unwrap() = F::one();
        *self.y.flags.last_mut().unwrap() = F::one();
    }

    pub(super) fn populate(&mut self, x: &[u8], y: &[u8], bytes: &mut impl ByteRecord) {
        let modulus = halves::<P>(P::MODULUS);
        self.x.populate(&halves::<P>(x), &modulus, bytes);
        self.y.populate(&halves::<P>(y), &modulus, bytes);
    }
}

impl<T: AbstractField, P: FieldParameters> OutputRange<T, P> {
    pub(super) fn precompute<AB: NativeAirBuilder<VarMaybeExt = T>>(&self, b: &mut AB) {
        self.x.precompute(b);
        self.y.precompute(b);
    }

    pub(super) fn eval<AB: NativeAirBuilder<VarMaybeExt = T>>(
        &self,
        b: &mut AB,
        x: &[T],
        y: &[T],
        active: T,
    ) {
        let modulus = halves::<P>(P::MODULUS)
            .into_iter()
            .map(T::from_canonical_u16)
            .collect::<FixedArray<_, P::U16Limbs>>();
        let x = x
            .chunks_exact(2)
            .map(|pair| pair[0].clone() + T::from_canonical_u32(256) * pair[1].clone())
            .collect::<FixedArray<_, P::U16Limbs>>();
        self.x.eval(b, &x, &modulus, active.clone());
        self.y.eval(b, y, &modulus, active);
    }

    pub(super) fn lookup<AB: NativeAirBuilder<VarMaybeExt = T>>(b: &mut AB, active: T) {
        FieldLtU16::<_, P::U16Carries>::lookup(b, active.clone());
        FieldLtU16::<_, P::U16Carries>::lookup(b, active);
    }
}

pub(super) fn product<AB: NativeAirBuilder>(
    b: &AB,
    left: [AB::VarExt; 2],
    right: [AB::VarExt; 2],
) -> AB::VarExt {
    folded_product::<AB>(&left, &right, &radix_delta(b))
}

pub(super) fn digit(bytes: &[u8], k: usize) -> i64 {
    i64::from(bytes.get(k).copied().unwrap_or(0))
}

pub(super) fn range_bytes<F: Field>(out: &mut [F], value: &[u8], bytes: &mut impl ByteRecord) {
    for (limb, &value) in out.iter_mut().zip(value) {
        *limb = F::from_canonical_u8(value);
    }
    bytes.add_u8_range_checks(value);
}

pub(super) fn range_halves<F: Field>(out: &mut [F], value: &[u16], bytes: &mut impl ByteRecord) {
    for (limb, &value) in out.iter_mut().zip(value) {
        *limb = F::from_canonical_u16(value);
    }
    bytes.add_u16_range_checks(value);
}

pub(super) fn intermediates<E: WeierstrassParameters>(
    p: &[u32],
    q: Option<&[u32]>,
) -> [Digits<FieldOf<E>>; 4] {
    fn compute<E: WeierstrassParameters, const B: usize, const L: usize>(
        p: &[u32],
        q: Option<&[u32]>,
    ) -> [Digits<FieldOf<E>>; 4] {
        let n = B / 32;
        let modulus = Uint::<B, L>::from_le_slice(FieldOf::<E>::MODULUS);
        let read = |words: &[u32]| {
            Uint::from_limbs(core::array::from_fn(|i| {
                u64::from(words[2 * i]) | (u64::from(words[2 * i + 1]) << 32)
            })) % modulus
        };
        let sub = |a, b| if a >= b { a - b } else { modulus - (b - a) };
        let [x, y] = [read(&p[..n]), read(&p[n..])];
        let (denominator, numerator, extra) = if let Some(q) = q {
            (sub(read(&q[..n]), x), sub(read(&q[n..]), y), Uint::ZERO)
        } else {
            let square = x.mul_mod(x, modulus);
            let triple = square.add_mod(square, modulus).add_mod(square, modulus);
            let a = Uint::from_le_slice(&E::A);
            let rhs = triple.add_mod(a, modulus);
            // Compute half the canonical numerator without overflowing at a full-width prime.
            let half =
                (rhs >> 1) + if rhs.bit(0) { (modulus >> 1) + Uint::ONE } else { Uint::ZERO };
            (y, half, square)
        };
        let inverse = denominator.inv_mod(modulus).unwrap_or(Uint::ZERO);
        let slope = numerator.mul_mod(inverse, modulus);
        [inverse, slope, numerator, extra]
            .map(|value| value.as_limbs().iter().flat_map(|limb| limb.to_le_bytes()).collect())
    }
    if FieldOf::<E>::NB_LIMBS == 32 {
        compute::<E, 256, 4>(p, q)
    } else {
        compute::<E, 384, 6>(p, q)
    }
}

pub(super) fn u16_ranges<AB: NativeAirBuilder>(b: &mut AB, values: &[AB::VarMaybeExt]) {
    for value in values {
        u16_range_precompute_lc(b, value.clone());
    }
}
