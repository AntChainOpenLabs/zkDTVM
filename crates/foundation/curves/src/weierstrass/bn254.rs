use num::{BigUint, Zero};
use serde::{Deserialize, Serialize};

use super::{FieldType, FpOpField, SwCurve, WeierstrassParameters};
use crate::{
    params::{FieldParameters, FixedArray, Length},
    CurveType, EllipticCurveParameters,
};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
/// Bn254 curve parameter
pub struct Bn254Parameters;

pub type Bn254 = SwCurve<Bn254Parameters>;

#[derive(Debug, Default, Clone, Copy, PartialEq, Serialize, Deserialize)]
/// Bn254 base field parameter
pub struct Bn254BaseField;

impl FieldParameters for Bn254BaseField {
    type Limbs = Length<32>;
    type U16Limbs = Length<16>;
    type U16Carries = Length<15>;
    type AddWitness = Length<31>;
    type WordsFieldElement = Length<8>;
    type WordsCurvePoint = Length<16>;

    // The modulus has been taken from py_ecc python library by Ethereum Foundation.
    // https://github.com/ethereum/py_pairing/blob/5f609da/py_ecc/bn128/bn128_field_elements.py#L10-L11
    const MODULUS: &'static [u8] = &[
        71, 253, 124, 216, 22, 140, 32, 60, 141, 202, 113, 104, 145, 106, 129, 151, 93, 88, 129,
        129, 182, 69, 80, 184, 41, 160, 49, 225, 114, 78, 100, 48,
    ];
}

impl FpOpField for Bn254BaseField {
    const FIELD_TYPE: FieldType = FieldType::Bn254;
}

impl EllipticCurveParameters for Bn254Parameters {
    type BaseField = Bn254BaseField;

    const CURVE_TYPE: CurveType = CurveType::Bn254;
}

impl WeierstrassParameters for Bn254Parameters {
    // The values have been taken from py_ecc python library by Ethereum Foundation.
    // https://github.com/ethereum/py_pairing/blob/5f609da/py_ecc/bn128/bn128_field_elements.py
    const A: FixedArray<u8, Length<32>> = FixedArray::from_array([
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0,
    ]);

    fn generator() -> (BigUint, BigUint) {
        let x = BigUint::from(1u32);
        let y = BigUint::from(2u32);
        (x, y)
    }

    fn a_int() -> BigUint {
        BigUint::zero()
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    use num::Num;

    #[test]
    fn test_bn254_modulus() {
        assert_eq!(
            Bn254BaseField::modulus(),
            BigUint::from_str_radix(
                "21888242871839275222246405745257275088696311157297823662689037894645226208583",
                10
            )
            .unwrap()
        );
    }
}
