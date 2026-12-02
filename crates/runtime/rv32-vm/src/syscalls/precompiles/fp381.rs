//! Fixed-width BLS12-381 arithmetic for the synchronous AOT syscall edge.

use blst::{self, blst_fp, blst_fp2};
use curves::{params::FieldParameters, weierstrass::bls12_381::Bls12381BaseField};

const LIMBS: usize = 12;
type PointWords = [u32; 2 * LIMBS];

const MODULUS: [u32; LIMBS] = {
    let bytes = Bls12381BaseField::MODULUS;
    let mut words = [0; LIMBS];
    let mut i = 0;
    while i < LIMBS {
        words[i] = u32::from_le_bytes([
            bytes[4 * i],
            bytes[4 * i + 1],
            bytes[4 * i + 2],
            bytes[4 * i + 3],
        ]);
        i += 1;
    }
    words
};

fn read(words: &[u32]) -> Option<blst_fp> {
    let words: &[u32; LIMBS] = words.try_into().ok()?;
    // The generic guest formulas also define behavior at some noncanonical
    // inputs. Preserve their raw-coordinate and subtraction semantics there.
    if words.iter().rev().cmp(MODULUS.iter().rev()).is_ge() {
        return None;
    }
    let mut value = blst_fp::default();
    unsafe { blst::blst_fp_from_uint32(&mut value, words.as_ptr()) };
    Some(value)
}

fn write(fields: [blst_fp; 2]) -> PointWords {
    let mut words = [0; 2 * LIMBS];
    for (field, target) in fields.iter().zip(words.chunks_exact_mut(LIMBS)) {
        unsafe { blst::blst_uint32_from_fp(target.as_mut_ptr(), field) };
    }
    words
}

fn pair(words: &[u32]) -> Option<[blst_fp; 2]> {
    let (first, last) = words.split_at_checked(LIMBS)?;
    Some([read(first)?, read(last)?])
}

pub(crate) fn fp2(
    lhs: &[u32],
    rhs: &[u32],
    operation: rv32::field_op::FieldOperation,
) -> Option<PointWords> {
    use rv32::field_op::FieldOperation::{Add, Mul, Sub};
    let a = blst_fp2 { fp: pair(lhs)? };
    let b = blst_fp2 { fp: pair(rhs)? };
    let mut result = blst_fp2::default();
    unsafe {
        match operation {
            Add => blst::blst_fp2_add(&mut result, &a, &b),
            Sub => blst::blst_fp2_sub(&mut result, &a, &b),
            Mul => blst::blst_fp2_mul(&mut result, &a, &b),
        }
    };
    Some(write(result.fp))
}

pub(super) fn affine(p: &[u32], q: Option<&[u32]>) -> Option<PointWords> {
    let [px, py] = pair(p)?;
    let (other_x, numerator, denominator) = if let Some(q) = q {
        let [qx, qy] = pair(q)?;
        if p == q {
            return None;
        }
        let mut numerator = blst_fp::default();
        let mut denominator = blst_fp::default();
        unsafe {
            blst::blst_fp_sub(&mut numerator, &qy, &py);
            blst::blst_fp_sub(&mut denominator, &qx, &px);
        }
        (qx, numerator, denominator)
    } else {
        let mut square = blst_fp::default();
        let mut numerator = blst_fp::default();
        let mut denominator = blst_fp::default();
        unsafe {
            blst::blst_fp_sqr(&mut square, &px);
            blst::blst_fp_mul_by_3(&mut numerator, &square);
            blst::blst_fp_add(&mut denominator, &py, &py);
        }
        (px, numerator, denominator)
    };
    let mut inverse = blst_fp::default();
    let mut slope = blst_fp::default();
    let mut square = blst_fp::default();
    let mut tmp = blst_fp::default();
    let mut x = blst_fp::default();
    let mut y = blst_fp::default();
    if denominator == blst_fp::default() {
        return None;
    }
    unsafe {
        blst::blst_fp_eucl_inverse(&mut inverse, &denominator);
        blst::blst_fp_mul(&mut slope, &numerator, &inverse);
        blst::blst_fp_sqr(&mut square, &slope);
        blst::blst_fp_sub(&mut tmp, &square, &px);
        blst::blst_fp_sub(&mut x, &tmp, &other_x);
        blst::blst_fp_sub(&mut tmp, &px, &x);
        blst::blst_fp_mul(&mut square, &tmp, &slope);
        blst::blst_fp_sub(&mut y, &square, &py);
    }
    Some(write([x, y]))
}
