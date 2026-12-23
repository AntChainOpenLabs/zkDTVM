//! Ethereum recovery values and integer witness for the short verification relation.

use super::Secp256k1BaseField;
use crate::params::FieldParameters;
use abi::k1_recover::{INPUT_BYTES, OUTPUT_BYTES};
use k256::{
    elliptic_curve::{
        bigint::U256,
        ff::PrimeField,
        ops::Reduce,
        sec1::{FromEncodedPoint, ToEncodedPoint},
    },
    AffinePoint, EncodedPoint, ProjectivePoint, Scalar,
};
use num::{BigInt, BigUint, Integer, One, Signed, Zero};
use std::{array::from_fn, sync::OnceLock};

pub const ORDER_LE: [u8; 32] = [
    0x41, 0x41, 0x36, 0xd0, 0x8c, 0x5e, 0xd2, 0xbf, 0x3b, 0xa0, 0x48, 0xaf, 0xe6, 0xdc, 0xae, 0xba,
    0xfe, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
];

/// Inputs and host result saved together so replay can check the call before reusing its result.
pub struct CapturedRecovery {
    /// Big-endian message digest followed by the little-endian signature scalars `r` and `s`.
    pub input: [u8; INPUT_BYTES],
    /// Whether the ephemeral point's y-coordinate is odd, as selected by the recovery ID.
    pub odd: bool,
    pub result: Recovery,
}

#[derive(Clone)]
pub enum Recovery {
    InvalidScalar,
    NonResidue([u8; 32]),
    Resolved { root: [u8; 32], public: Option<[u8; 64]> },
}

impl Recovery {
    pub fn witness_root(&self) -> ([u8; 32], bool) {
        match self {
            Self::InvalidScalar => ([0; 32], false),
            Self::NonResidue(root) => (*root, false),
            Self::Resolved { root, .. } => (*root, true),
        }
    }

    /// The affine coordinates are big-endian and the Boolean result is a u32.
    pub fn output(&self) -> [u8; OUTPUT_BYTES] {
        let mut result = [0; OUTPUT_BYTES];
        if let Self::Resolved { public: Some(point), .. } = self {
            result[..64].copy_from_slice(point);
            result[64] = 1;
        }
        result
    }
}

fn scalar_from_le(mut bytes: [u8; 32]) -> Option<Scalar> {
    bytes.reverse();
    Option::<Scalar>::from(Scalar::from_repr(bytes.into())).filter(|x| *x != Scalar::ZERO)
}

/// A raw Ethereum signature accepts either half of the scalar field for s.
/// The caller chooses the parity from the already validated recovery ID.
pub fn recover(input: &[u8; INPUT_BYTES], ephemeral_y_is_odd: bool) -> Recovery {
    let [message, r, s] = input.as_chunks::<32>().0 else { unreachable!() };
    let (Some(scalar_r), Some(scalar_s)) = (scalar_from_le(*r), scalar_from_le(*s)) else {
        return Recovery::InvalidScalar;
    };
    let mut compressed = [0; 33];
    compressed[0] = 2 + u8::from(ephemeral_y_is_odd);
    for (dst, src) in compressed[1..].iter_mut().zip(r.iter().rev()) {
        *dst = *src;
    }
    let encoded = EncodedPoint::from_bytes(compressed).expect("compressed point encoding");
    let Some(point) = Option::<AffinePoint>::from(AffinePoint::from_encoded_point(&encoded)) else {
        let prime = Secp256k1BaseField::modulus();
        let x = BigUint::from_bytes_le(r);
        let target = (3u8 * (x.pow(3) + 7u8)) % &prime;
        let root = target.modpow(&((&prime + 1u8) >> 2), &prime);
        debug_assert!(!root.is_zero() && root.pow(2) % &prime == target);
        let root = root.to_bytes_le();
        let mut witness = [0; 32];
        witness[..root.len()].copy_from_slice(&root);
        return Recovery::NonResidue(witness);
    };
    let inverse = scalar_r.invert().unwrap();
    let z = <Scalar as Reduce<U256>>::reduce_bytes(&(*message).into());
    let result = ProjectivePoint::GENERATOR * (-z * inverse)
        + ProjectivePoint::from(point) * (scalar_s * inverse);
    let public = (result != ProjectivePoint::IDENTITY).then(|| {
        let point = AffinePoint::from(result).to_encoded_point(false);
        point.as_bytes()[1..].try_into().expect("uncompressed point encoding")
    });
    let mut root = [0; 32];
    for (target, source) in
        root.iter_mut().zip(point.to_encoded_point(false).as_bytes()[33..].iter().rev())
    {
        *target = *source;
    }
    Recovery::Resolved { root, public }
}

#[derive(Clone, Copy)]
pub struct ShortScalar {
    pub magnitude: u128,
    pub negative: bool,
}

pub struct ShortRelation {
    pub scalars: [ShortScalar; 4],
    pub generator: [u8; 32],
}

impl ShortRelation {
    pub fn combinations(&self) -> [[u8; 32]; 2] {
        let Lattice { lambda, order, .. } = lattice();
        core::array::from_fn(|i| {
            let pair = [self.scalars[2 * i], self.scalars[2 * i + 1]];
            let [a, b] = pair.map(|value| {
                let magnitude = BigInt::from(value.magnitude);
                if value.negative {
                    -magnitude
                } else {
                    magnitude
                }
            });
            let bytes = (a + lambda * b).mod_floor(order).to_bytes_le().1;
            let mut result = [0; 32];
            result[..bytes.len()].copy_from_slice(&bytes);
            result
        })
    }
}

type Vector = [BigInt; 4];
type Basis = [Vector; 4];

struct Lattice {
    order: BigInt,
    lambda: BigInt,
    a1: BigInt,
    b1: BigInt,
    a2: BigInt,
}

fn lattice() -> &'static Lattice {
    static LATTICE: OnceLock<Lattice> = OnceLock::new();
    LATTICE.get_or_init(|| {
        let hex = |s: &[u8]| BigInt::parse_bytes(s, 16).unwrap();
        Lattice {
            order: BigInt::from_bytes_le(num::bigint::Sign::Plus, &ORDER_LE),
            lambda: BigInt::from_bytes_le(num::bigint::Sign::Plus, &LAMBDA_LE),
            a1: hex(b"3086D221A7D46BCDE86C90E49284EB15"),
            b1: -hex(b"E4437ED6010E88286F547FA90ABFE4C3"),
            a2: hex(b"114CA50F7A8E2F3F657C1108D9D44CFD8"),
        }
    })
}

fn nearest(numerator: &BigInt, denominator: &BigInt) -> BigInt {
    let distance: BigInt = (2u32 * numerator.abs() + denominator) / (2u32 * denominator);
    if numerator.is_negative() {
        -distance
    } else {
        distance
    }
}

fn gram(basis: &Basis) -> ([BigInt; 5], Basis) {
    let mut determinant = from_fn(|_| BigInt::one());
    let mut lower: Basis = from_fn(|_| from_fn(|_| BigInt::zero()));
    for i in 0..4 {
        for j in 0..=i {
            let mut value: BigInt = basis[i].iter().zip(&basis[j]).map(|(a, b)| a * b).sum();
            for k in 0..j {
                value =
                    (&determinant[k + 1] * value - &lower[i][k] * &lower[j][k]) / &determinant[k];
            }
            if i == j {
                determinant[i + 1] = value;
            } else {
                lower[i][j] = value;
            }
        }
    }
    (determinant, lower)
}

fn reduce_basis(mut basis: Basis) -> Vector {
    let mut k = 1;
    let (mut determinants, mut lower) = gram(&basis);
    while k < 4 {
        for j in (0..k).rev() {
            let multiple = nearest(&lower[k][j], &determinants[j + 1]);
            if !multiple.is_zero() {
                basis[k] = from_fn(|i| &basis[k][i] - &multiple * &basis[j][i]);
                // This reduction leaves the orthogonal basis and its determinants intact.
                let correction: [BigInt; 4] = from_fn(|i| &multiple * &lower[j][i]);
                for (coefficient, delta) in lower[k][..j].iter_mut().zip(correction) {
                    *coefficient -= delta;
                }
                lower[k][j] -= multiple * &determinants[j + 1];
            }
        }
        let left = &determinants[k + 1] * &determinants[k - 1] + lower[k][k - 1].pow(2);
        if 4 * &left >= 3 * determinants[k].pow(2) {
            k += 1;
        } else {
            let previous = k - 1;
            basis.swap(k, previous);
            let (earlier, later) = lower.split_at_mut(k);
            earlier[previous][..previous].swap_with_slice(&mut later[0][..previous]);
            let old = &determinants[k];
            let (current, rest) = later.split_first_mut().unwrap();
            let coefficient = &current[previous];
            let determinant = &left / old;
            for row in rest {
                let updated_previous =
                    (&determinants[previous] * &row[k] + coefficient * &row[previous]) / old;
                let updated_current =
                    (&determinants[k + 1] * &row[previous] - coefficient * &row[k]) / old;
                row[previous] = updated_previous;
                row[k] = updated_current;
            }
            determinants[k] = determinant;
            k = previous.max(1);
        }
    }
    basis.into_iter().next().unwrap()
}

/// Find `[u0, u1, v0, v1]` with `U = (s/r)V`, where U and V use the fixed K1 endomorphism.
/// The primitive computes the witness independently of the proof schedule.
pub fn short_relation(input: &[u8; INPUT_BYTES]) -> Option<ShortRelation> {
    use num::bigint::Sign;
    let [digest, r, s] = input.as_chunks::<32>().0 else { unreachable!() };
    let r_inverse = scalar_from_le(*r)?.invert().unwrap();
    let d = scalar_from_le(*s)? * r_inverse;
    let d = BigInt::from_bytes_be(Sign::Plus, &d.to_bytes());
    let Lattice { order, lambda, a1, b1, a2 } = lattice();
    let split = |value: &BigInt| {
        let q1 = nearest(&(a1 * value), order);
        let q2 = nearest(&(-b1 * value), order);
        [value - &q1 * a1 - &q2 * a2, -q1 * b1 - q2 * a1]
    };
    // Replace the first two lattice directions with the GLV kernel basis.
    // This preserves the determinant while avoiding oversized initial vectors.
    let [x, y] = split(&d);
    let [a, b] = split(&((&d * lambda).mod_floor(order)));
    let vector = reduce_basis([
        [a1.clone(), b1.clone(), 0.into(), 0.into()],
        [a2.clone(), a1.clone(), 0.into(), 0.into()],
        [x, y, 1.into(), 0.into()],
        [a, b, 0.into(), 1.into()],
    ]);
    let v = (&vector[2] + lambda * &vector[3]).mod_floor(order);
    assert!(!v.is_zero());
    assert!(vector.iter().all(|x| x.bits() <= 65));
    let z = BigInt::from_bytes_be(Sign::Plus, digest);
    let r_inverse = BigInt::from_bytes_be(Sign::Plus, &r_inverse.to_bytes());
    let w = (z * v * r_inverse).mod_floor(order).to_bytes_le().1;
    let mut generator = [0; 32];
    generator[..w.len()].copy_from_slice(&w);
    let scalars = vector.map(|value| ShortScalar {
        magnitude: value.magnitude().try_into().expect("65-bit vector coordinate"),
        negative: value.is_negative(),
    });
    Some(ShortRelation { scalars, generator })
}

pub const ENDO_LE: [u8; 32] = [
    0xee, 0x01, 0x95, 0x71, 0x28, 0x6c, 0x39, 0xc1, 0x95, 0x89, 0xf5, 0x12, 0x75, 0x49, 0xf0, 0x9c,
    0xe9, 0x34, 0x34, 0xac, 0x9e, 0x47, 0x64, 0x6e, 0x10, 0x07, 0x7c, 0x65, 0x2b, 0x6a, 0xe9, 0x7a,
];

pub const LAMBDA_LE: [u8; 32] = [
    0x72, 0xbd, 0x23, 0x1b, 0x7c, 0x96, 0x02, 0xdf, 0x78, 0x66, 0x81, 0x20, 0xea, 0x22, 0x2e, 0x12,
    0x5a, 0x64, 0x12, 0x88, 0x02, 0x1c, 0x26, 0xa5, 0xe0, 0x30, 0x5c, 0xc0, 0x4c, 0xad, 0x63, 0x53,
];
