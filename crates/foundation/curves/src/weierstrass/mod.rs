//! Short Weierstrass parameters and host affine steps retain the inherited SP1 curve model.
//! Host affine steps use library prime-field inversion. They require coordinates for
//! which the intermediate unsigned subtractions are defined.

use num::{traits::CheckedSub, BigUint, Zero};
use serde::{Deserialize, Serialize};

use super::CurveType;
use crate::{
    params::{FieldParameters, FixedArray},
    AffinePoint, EllipticCurve, EllipticCurveParameters,
};

pub mod bls12_381;
pub mod bn254;
pub mod secp256k1;
pub mod secp256r1;

/// Parameters that specify a short Weierstrass curve : y^2 = x^3 + ax + b.
pub trait WeierstrassParameters: EllipticCurveParameters {
    const A: FixedArray<u8, <Self::BaseField as FieldParameters>::Limbs>;

    fn generator() -> (BigUint, BigUint);

    fn a_int() -> BigUint {
        BigUint::from_bytes_le(&Self::A)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwCurve<E>(pub E);

impl<E: WeierstrassParameters> WeierstrassParameters for SwCurve<E> {
    const A: FixedArray<u8, <Self::BaseField as FieldParameters>::Limbs> = E::A;

    fn a_int() -> BigUint {
        E::a_int()
    }

    fn generator() -> (BigUint, BigUint) {
        E::generator()
    }
}

impl<E: WeierstrassParameters> EllipticCurveParameters for SwCurve<E> {
    type BaseField = E::BaseField;

    const CURVE_TYPE: CurveType = E::CURVE_TYPE;
}

impl<E: WeierstrassParameters> EllipticCurve for SwCurve<E> {
    const NB_LIMBS: usize = Self::BaseField::NB_LIMBS;

    fn try_ec_add(p: &AffinePoint<Self>, q: &AffinePoint<Self>) -> Option<AffinePoint<Self>> {
        p.try_sw_add(q)
    }

    fn try_ec_double(p: &AffinePoint<Self>) -> Option<AffinePoint<Self>> {
        p.try_sw_double()
    }
}

impl<E: WeierstrassParameters> SwCurve<E> {
    pub fn generator() -> AffinePoint<SwCurve<E>> {
        let (x, y) = E::generator();

        AffinePoint::new(x, y)
    }
}

impl<E: WeierstrassParameters> AffinePoint<SwCurve<E>> {
    pub fn try_sw_add(&self, other: &AffinePoint<SwCurve<E>>) -> Option<AffinePoint<SwCurve<E>>> {
        if self.x == other.x && self.y == other.y {
            return None;
        }

        let modulus = E::BaseField::modulus();
        let (m, px, py, qx, qy) = (&modulus, &self.x, &self.y, &other.x, &other.y);

        let mut numerator = m.clone();
        numerator += qy;
        numerator = numerator.checked_sub(py)?;
        numerator %= m;
        let mut denominator = m.clone();
        denominator += qx;
        denominator = denominator.checked_sub(px)?;
        denominator %= m;
        if denominator.is_zero() {
            return None;
        }
        try_affine_finish::<E>(numerator, denominator, m, px, py, qx)
    }

    pub fn try_sw_double(&self) -> Option<AffinePoint<SwCurve<E>>> {
        let modulus = E::BaseField::modulus();
        let a = E::a_int();
        let (m, a, px, py) = (&modulus, &a, &self.x, &self.y);

        let mut numerator = px.clone();
        numerator *= px;
        numerator *= 3u32;
        numerator += a;
        numerator %= m;
        let mut denominator = py.clone();
        denominator *= 2u32;
        denominator %= m;
        if denominator.is_zero() {
            return None;
        }
        try_affine_finish::<E>(numerator, denominator, m, px, py, px)
    }

    pub fn sw_add(&self, other: &AffinePoint<SwCurve<E>>) -> AffinePoint<SwCurve<E>> {
        if self.x == other.x && self.y == other.y {
            panic!("Error: Points are the same. Use sw_double instead.");
        }

        let modulus = E::BaseField::modulus();
        let (m, px, py, qx, qy) = (&modulus, &self.x, &self.y, &other.x, &other.y);

        let mut numerator = m.clone();
        numerator += qy;
        numerator -= py;
        numerator %= m;
        let mut denominator = m.clone();
        denominator += qx;
        denominator -= px;
        denominator %= m;
        affine_finish::<E>(numerator, denominator, m, px, py, qx)
    }

    pub fn sw_double(&self) -> AffinePoint<SwCurve<E>> {
        let modulus = E::BaseField::modulus();
        let a = E::a_int();
        let (m, a, px, py) = (&modulus, &a, &self.x, &self.y);

        let mut numerator = px.clone();
        numerator *= px;
        numerator *= 3u32;
        numerator += a;
        numerator %= m;
        let mut denominator = py.clone();
        denominator *= 2u32;
        denominator %= m;
        affine_finish::<E>(numerator, denominator, m, px, py, px)
    }
}

fn affine_finish<E: WeierstrassParameters>(
    slope: BigUint,
    denominator: BigUint,
    m: &BigUint,
    px: &BigUint,
    py: &BigUint,
    other_x: &BigUint,
) -> AffinePoint<SwCurve<E>> {
    try_affine_finish::<E>(slope, denominator, m, px, py, other_x)
        .expect("nonnegative affine intermediates")
}

fn try_affine_finish<E: WeierstrassParameters>(
    mut slope: BigUint,
    denominator: BigUint,
    m: &BigUint,
    px: &BigUint,
    py: &BigUint,
    other_x: &BigUint,
) -> Option<AffinePoint<SwCurve<E>>> {
    let inverse = crate::utils::inverse_or_zero(&denominator, m);
    slope *= inverse;
    slope %= m;

    // Preserve each positive offset before subtraction, including the raw-input failure boundary.
    let mut x = slope.clone();
    x *= &slope;
    x += m;
    x += m;
    x = x.checked_sub(px)?.checked_sub(other_x)?;
    x %= m;

    let mut y = m.clone();
    y += px;
    y = y.checked_sub(&x)?;
    y *= slope;
    y += m;
    y = y.checked_sub(py)?;
    y %= m;

    Some(AffinePoint::new(x, y))
}

#[derive(Debug)]
pub enum FieldType {
    Bls12381,
    Bn254,
}

pub trait FpOpField: FieldParameters {
    const FIELD_TYPE: FieldType;
}
