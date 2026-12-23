//! Elliptic-curve parameters and operations
//! used by the zkVM's curve precompiles.

#![forbid(unsafe_code)]

pub mod fixed_uint;
#[cfg(not(target_os = "zkvm"))]
pub mod oracle;
pub mod params;
pub mod uint256;
pub mod utils;
pub mod weierstrass;

#[cfg(not(target_os = "zkvm"))]
pub use k256;

use params::{ArrayLength, FieldParameters};
use std::fmt::{Debug, Display, Formatter, Result};

pub use num::{BigUint, One, Zero};
use serde::{de::DeserializeOwned, Serialize};

#[derive(Debug, PartialEq, Eq)]
pub enum CurveType {
    Secp256k1,
    Secp256r1,
    Bn254,
    Bls12381,
}

impl Display for CurveType {
    fn fmt(&self, f: &mut Formatter<'_>) -> Result {
        match self {
            CurveType::Secp256k1 => write!(f, "Secp256k1"),
            CurveType::Secp256r1 => write!(f, "Secp256r1"),
            CurveType::Bn254 => write!(f, "Bn254"),
            CurveType::Bls12381 => write!(f, "Bls12381"),
        }
    }
}

/// Raw BigUint coordinates with a curve type marker; construction does not validate membership.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffinePoint<E> {
    /// Unvalidated x coordinate.
    pub x: BigUint,
    /// Unvalidated y coordinate.
    pub y: BigUint,
    _marker: std::marker::PhantomData<E>,
}

impl<E: EllipticCurveParameters> AffinePoint<E> {
    /// Store coordinates without reduction, curve-membership checks, or subgroup checks.
    pub const fn new(x: BigUint, y: BigUint) -> Self {
        Self { x, y, _marker: std::marker::PhantomData }
    }

    /// Decode the first half of the words as LE x and the remainder as LE y; no validation.
    pub fn from_words_le(words: &[u32]) -> Self {
        let (x_words, y_words) = words.split_at(words.len() / 2);
        Self::new(BigUint::from_slice(x_words), BigUint::from_slice(y_words))
    }

    /// Encode fixed-width LE x || y according to the base-field width, zero-padding or
    /// retaining low words when a raw coordinate exceeds that width.
    pub fn to_words_le(&self) -> Vec<u32> {
        let num_words = <E::BaseField as FieldParameters>::WordsCurvePoint::LEN;
        let mut words = vec![0; num_words];
        self.write_words_le(&mut words);
        words
    }

    /// Overwrite both coordinates, including zero padding, in a fixed-width point.
    pub fn write_words_le(&self, words: &mut [u32]) {
        let width = <E::BaseField as FieldParameters>::WordsCurvePoint::LEN;
        assert_eq!(words.len(), width);
        let (x, y) = words.split_at_mut(width / 2);
        for (out, value) in [(x, &self.x), (y, &self.y)] {
            let mut digits = value.iter_u32_digits();
            for word in out {
                *word = digits.next().unwrap_or(0);
            }
        }
    }
}

pub trait EllipticCurveParameters:
    Debug + Send + Sync + Copy + Serialize + DeserializeOwned + 'static
{
    type BaseField: FieldParameters;

    const CURVE_TYPE: CurveType;
}

/// An interface for elliptic curve groups.
pub trait EllipticCurve: EllipticCurveParameters {
    const NB_LIMBS: usize = Self::BaseField::NB_LIMBS;

    /// Adds two different points when the slope denominator is nonzero.
    fn try_ec_add(p: &AffinePoint<Self>, q: &AffinePoint<Self>) -> Option<AffinePoint<Self>>;

    /// Doubles a point when the slope denominator is nonzero.
    fn try_ec_double(p: &AffinePoint<Self>) -> Option<AffinePoint<Self>>;
}
