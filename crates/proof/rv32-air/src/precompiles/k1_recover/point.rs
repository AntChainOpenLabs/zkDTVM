//! Canonical coordinates and private point links inside a recovery member.
use super::modular::{halves, raw_halves, Bytes};
use crate::{bytes::air::slice_u8_range_precompute_lc, gadgets::field::lt_u16::FieldLtU16};
use curves::{
    k256::{
        elliptic_curve::sec1::{FromEncodedPoint, ToEncodedPoint},
        AffinePoint, EncodedPoint, FieldElement, ProjectivePoint,
    },
    params::{FieldParameters, Length},
    weierstrass::secp256k1::Secp256k1BaseField,
};
use derive::AlignedBorrow;
use p3_field::{AbstractField, Field};
use prover_core::ir::air::NativeAirBuilder;
use rv32::byte::ByteRecord;

pub(super) const PRIME: [u8; 32] = match Secp256k1BaseField::MODULUS.split_first_chunk::<32>() {
    Some((value, _)) => *value,
    None => panic!("secp256k1 base field width"),
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Point {
    pub(super) x: [u8; 32],
    pub(super) y: [u8; 32],
    pub(super) infinity: bool,
}

impl Point {
    pub(super) const INFINITY: Self = Self { x: [0; 32], y: [0; 32], infinity: true };

    pub(super) fn from_projective(point: ProjectivePoint) -> Self {
        if point == ProjectivePoint::IDENTITY {
            return Self::INFINITY;
        }
        let affine = AffinePoint::from(point).to_encoded_point(false);
        let le = |coordinate: &[u8]| {
            let mut bytes: [u8; 32] = coordinate.try_into().unwrap();
            bytes.reverse();
            bytes
        };
        Self { x: le(&affine.as_bytes()[1..33]), y: le(&affine.as_bytes()[33..]), infinity: false }
    }

    pub(super) fn projective(self) -> ProjectivePoint {
        if self.infinity {
            return ProjectivePoint::IDENTITY;
        }
        let mut encoded = [4; 65];
        for (v, limbs) in encoded[1..].chunks_exact_mut(32).zip([self.x, self.y]) {
            for (out, byte) in v.iter_mut().zip(limbs.iter().rev()) {
                *out = *byte;
            }
        }
        AffinePoint::from_encoded_point(&EncodedPoint::from_bytes(encoded).unwrap()).unwrap().into()
    }

    pub(super) fn field(mut bytes: [u8; 32]) -> FieldElement {
        bytes.reverse();
        FieldElement::from_bytes(&bytes.into()).unwrap()
    }

    pub(super) fn le(field: FieldElement) -> [u8; 32] {
        let mut bytes: [u8; 32] = field.normalize().to_bytes().into();
        bytes.reverse();
        bytes
    }
}

#[derive(AlignedBorrow, Debug)]
#[repr(C)]
pub(super) struct Coordinates<T> {
    pub(super) x: Bytes<T>,
    pub(super) y: Bytes<T>,
    pub(super) infinity: T,
}

impl<F: Field> Coordinates<F> {
    pub(super) fn populate(&mut self, point: Point, bytes: &mut impl ByteRecord) {
        self.write(point);
        bytes.add_u8_range_checks(&point.x);
        bytes.add_u8_range_checks(&point.y);
    }

    pub(super) fn write(&mut self, point: Point) {
        self.x = point.x.map(F::from_canonical_u8);
        self.y = point.y.map(F::from_canonical_u8);
        self.infinity = F::from_bool(point.infinity);
    }
}

impl<T: AbstractField> Coordinates<T> {
    pub(super) fn precompute<AB: NativeAirBuilder<VarMaybeExt = T>>(&self, b: &mut AB) {
        slice_u8_range_precompute_lc(b, &self.x);
        slice_u8_range_precompute_lc(b, &self.y);
    }

    pub(super) fn fields(&self) -> impl Iterator<Item = T> {
        [self.infinity.clone()].into_iter().chain(halves(&self.x)).chain(halves(&self.y))
    }

    pub(super) fn equal<AB: NativeAirBuilder<VarMaybeExt = T>>(
        &self,
        b: &mut AB,
        other: &Self,
        when: T,
    ) {
        for (left, right) in self.fields().zip(other.fields()) {
            b.assert_zero(when.clone() * (left - right));
        }
    }

    pub(super) fn zero<AB: NativeAirBuilder<VarMaybeExt = T>>(&self, b: &mut AB, when: T) {
        b.assert_zero(when.clone() * (self.infinity.clone() - AB::one_maybe()));
        for value in halves(&self.x).into_iter().chain(halves(&self.y)) {
            b.assert_zero(when.clone() * value);
        }
    }
}

pub(super) type LimbRange<T> = FieldLtU16<T, Length<15>>;

pub(super) fn point_range<AB: NativeAirBuilder>(
    b: &mut AB,
    point: &Coordinates<AB::VarMaybeExt>,
    range: &[LimbRange<AB::VarMaybeExt>; 2],
    active: AB::VarMaybeExt,
) {
    let prime = raw_halves(&PRIME).map(AB::VarMaybeExt::from_canonical_u16);
    for (value, proof) in [&point.x, &point.y].into_iter().zip(range) {
        proof.eval(b, &halves(value), &prime, active.clone());
    }
    super::modular::check_bool(b, point.infinity.clone());
    point.zero(b, active * point.infinity.clone());
}

pub(super) fn populate_range<F: Field>(
    proof: &mut [LimbRange<F>; 2],
    point: Point,
    bytes: &mut impl ByteRecord,
) {
    for (coordinate, range) in [point.x, point.y].iter().zip(proof) {
        range.populate(&raw_halves(coordinate), &raw_halves(&PRIME), bytes);
    }
}

pub(super) fn link<AB: NativeAirBuilder>(
    b: &mut AB,
    bus: u32,
    tag: impl IntoIterator<Item = AB::VarMaybeExt>,
    coordinates: &Coordinates<AB::VarMaybeExt>,
) {
    let raw = [coordinates.infinity.clone()]
        .into_iter()
        .chain(coordinates.x.iter().chain(&coordinates.y).cloned());
    super::link(b, bus, tag.into_iter().chain(raw));
}
