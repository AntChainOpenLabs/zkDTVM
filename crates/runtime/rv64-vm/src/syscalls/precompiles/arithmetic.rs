//! Fixed-width arithmetic on little-endian word snapshots.
use curves::{
    fixed_uint::FixedUint,
    weierstrass::{
        bls12_381::{Bls12381, Bls12381BaseField},
        bn254::{Bn254, Bn254BaseField},
        secp256k1::Secp256k1,
        secp256r1::Secp256r1,
        FpOpField,
    },
    AffinePoint, EllipticCurve,
};
use rv64::field_op::FieldOperation;

use crate::{syscalls::SyscallCode, RunError};

pub(crate) fn evaluate(code: SyscallCode, x: &mut [u32], y: &[u32]) -> Result<(), RunError> {
    use SyscallCode::*;
    let invalid = || RunError::InvalidSyscallUsage(u64::from(code.syscall_id()));
    match code {
        UINT256_MUL => {
            let product = curves::uint256::mul_mod(
                (&*x).try_into().unwrap(),
                y[..8].try_into().unwrap(),
                y[8..].try_into().unwrap(),
            );
            x.copy_from_slice(&product);
        }
        UINT256_MUL_LO => {
            let mut product = [0u32; 8];
            for i in 0..8 {
                let mut carry = 0;
                for j in 0..8 - i {
                    let total =
                        u64::from(y[i]) * u64::from(x[j]) + u64::from(product[i + j]) + carry;
                    product[i + j] = total as u32;
                    carry = total >> 32;
                }
            }
            x.copy_from_slice(&product);
        }
        SECP256K1_ADD | SECP256K1_DOUBLE => affine::<Secp256k1>(x, y).ok_or_else(invalid)?,
        SECP256R1_ADD | SECP256R1_DOUBLE => affine::<Secp256r1>(x, y).ok_or_else(invalid)?,
        BN254_ADD | BN254_DOUBLE => affine::<Bn254>(x, y).ok_or_else(invalid)?,
        BLS12381_ADD | BLS12381_DOUBLE => affine::<Bls12381>(x, y).ok_or_else(invalid)?,
        BN254_FP_ADD => fp::<Bn254BaseField, 4>(x, y, FieldOperation::Add),
        BN254_FP_SUB => fp::<Bn254BaseField, 4>(x, y, FieldOperation::Sub),
        BN254_FP_MUL => fp::<Bn254BaseField, 4>(x, y, FieldOperation::Mul),
        BN254_FP2_ADD => fp2::<Bn254BaseField, 4>(x, y, FieldOperation::Add).ok_or_else(invalid)?,
        BN254_FP2_SUB => fp2::<Bn254BaseField, 4>(x, y, FieldOperation::Sub).ok_or_else(invalid)?,
        BN254_FP2_MUL => fp2::<Bn254BaseField, 4>(x, y, FieldOperation::Mul).ok_or_else(invalid)?,
        BLS12381_FP_ADD => fp::<Bls12381BaseField, 6>(x, y, FieldOperation::Add),
        BLS12381_FP_SUB => fp::<Bls12381BaseField, 6>(x, y, FieldOperation::Sub),
        BLS12381_FP_MUL => fp::<Bls12381BaseField, 6>(x, y, FieldOperation::Mul),
        BLS12381_FP2_ADD => {
            fp2::<Bls12381BaseField, 6>(x, y, FieldOperation::Add).ok_or_else(invalid)?
        }
        BLS12381_FP2_SUB => {
            fp2::<Bls12381BaseField, 6>(x, y, FieldOperation::Sub).ok_or_else(invalid)?
        }
        BLS12381_FP2_MUL => {
            fp2::<Bls12381BaseField, 6>(x, y, FieldOperation::Mul).ok_or_else(invalid)?
        }
        _ => return Err(invalid()),
    }
    Ok(())
}

fn affine<E: EllipticCurve>(x: &mut [u32], y: &[u32]) -> Option<()> {
    if x.len() != E::NB_LIMBS / 2 || (!y.is_empty() && y.len() != x.len()) {
        return None;
    }
    let q = (!y.is_empty()).then_some(y);
    if q == Some(&*x) {
        return None;
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        use curves::CurveType;
        match E::CURVE_TYPE {
            CurveType::Bn254 | CurveType::Secp256k1 => {
                let p = (&*x).try_into().unwrap();
                let q = q.map(|words| words.try_into().unwrap());
                if let Some(point) = super::affine_256(E::CURVE_TYPE, p, q) {
                    x.copy_from_slice(&point);
                    return Some(());
                }
            }
            CurveType::Bls12381 => {
                if let Some(point) = super::fp381::affine(x, q) {
                    x.copy_from_slice(&point);
                    return Some(());
                }
            }
            _ => {}
        }
    }
    // The fixed-width paths defer noncanonical coordinates to the native curve implementation.
    let p = AffinePoint::<E>::from_words_le(x);
    let result = match q {
        Some(words) => E::try_ec_add(&p, &AffinePoint::<E>::from_words_le(words)),
        None => E::try_ec_double(&p),
    }?;
    result.write_words_le(x);
    Some(())
}

fn fp<P: FpOpField, const W: usize>(x: &mut [u32], y: &[u32], op: FieldOperation) {
    const { assert!(P::NB_LIMBS == W * 8) };
    let modulus = const { FixedUint::<W>::from_le_bytes(P::MODULUS) };
    let a = FixedUint::<W>::from_words(x);
    let b = FixedUint::<W>::from_words(y);
    let value = match op {
        FieldOperation::Add => a.add_mod(b, modulus),
        FieldOperation::Sub => a.reduce(modulus).sub_mod(b.reduce(modulus), modulus),
        FieldOperation::Mul => a.mul_mod(b, modulus),
    };
    value.write_words(x);
}

fn fp2<P: FpOpField, const W: usize>(x: &mut [u32], y: &[u32], op: FieldOperation) -> Option<()> {
    const { assert!(P::NB_LIMBS == W * 8) };
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    match P::FIELD_TYPE {
        curves::weierstrass::FieldType::Bn254 => {
            if let Some(words) =
                super::fptower::bn_fp2((&*x).try_into().unwrap(), y.try_into().unwrap(), op)
            {
                x.copy_from_slice(&words);
                return Some(());
            }
        }
        curves::weierstrass::FieldType::Bls12381 => {
            if let Some(words) = super::fp381::fp2(x, y, op) {
                x.copy_from_slice(&words);
                return Some(());
            }
        }
    }

    let modulus = const { FixedUint::<W>::from_le_bytes(P::MODULUS) };
    let n = 2 * W;
    let (a, b) = x.split_at_mut(n);
    let (c, d) = y.split_at(n);
    let [a0, a1, b0, b1] = [&*a, &*b, c, d].map(FixedUint::<W>::from_words);
    let (c0, c1) = match op {
        FieldOperation::Add => {
            (a0.checked_add_mod_1bit(b0, modulus)?, a1.checked_add_mod_1bit(b1, modulus)?)
        }
        FieldOperation::Sub => {
            (a0.checked_sub_mod_1bit(b0, modulus)?, a1.checked_sub_mod_1bit(b1, modulus)?)
        }
        FieldOperation::Mul => {
            let real = a0.mul_mod(b0, modulus).sub_mod(a1.mul_mod(b1, modulus), modulus);
            let imag = a0.mul_mod(b1, modulus).add_mod(a1.mul_mod(b0, modulus), modulus);
            (real, imag)
        }
    };
    c0.write_words(a);
    c1.write_words(b);
    Some(())
}
