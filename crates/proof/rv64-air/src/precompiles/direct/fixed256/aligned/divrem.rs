//! Exact integer division and modular addition on aligned 256-bit words.
use super::{c, F};
use p3_field::AbstractField;
use prover_core::ir::air::NativeAirBuilder;
use rv64::byte::ByteRecord;
pub(crate) fn eval_product<AB: NativeAirBuilder>(
    b: &mut AB,
    active: AB::VarMaybeExt,
    modulus: &[AB::VarMaybeExt; 32],
    expected: &[AB::VarMaybeExt; 16],
    quotient: &[AB::VarMaybeExt; 32],
    remainder: &[AB::VarMaybeExt; 32],
    carries: &[AB::VarMaybeExt],
) {
    assert!(matches!(carries.len(), 16 | 31));
    let limb = |values: &[AB::VarMaybeExt; 32], i: usize| {
        values[2 * i].clone() + c::<AB>(256) * values[2 * i + 1].clone()
    };
    // Fold pairs of byte diagonals into radix-65536 limbs. Factor each
    // quotient byte once across the two diagonals to bound live field values.
    // Each diagonal has at most 32 byte products and each carry is 13 bits.
    // The combined equality therefore cannot wrap the field.
    let mut previous = active.clone();
    for i in 0usize..if carries.len() == 16 { 16 } else { 32 } {
        let byte = 2 * i;
        let product = (byte.saturating_sub(31)..=(byte + 1).min(31))
            .map(|j| {
                let lower = byte.checked_sub(j).map_or_else(AB::zero_maybe, |k| modulus[k].clone());
                let upper = modulus.get(byte + 1 - j).cloned().unwrap_or_else(AB::zero_maybe);
                quotient[j].clone() * (lower + c::<AB>(256) * upper)
            })
            .sum::<AB::VarMaybeExt>();
        let (addend, expected) = if i < 16 {
            (limb(remainder, i), expected[i].clone())
        } else {
            (AB::zero_maybe(), AB::zero_maybe())
        };
        let carry = carries.get(i).cloned().unwrap_or_else(|| active.clone());
        b.assert_eq(
            product + addend + previous - active.clone(),
            expected + c::<AB>(65536) * (carry.clone() - active.clone()),
        );
        previous = carry;
    }

    if carries.len() == 16 {
        // The true carry after byte 31 is >= -1. Higher byte products
        // are nonnegative. Giving each diagonal above 32 weight two
        // already forces all of them to vanish. The sum is below 2^26.
        let mut residual = previous - active;
        let mut suffix = AB::zero_maybe();
        for i in 1..32 {
            let m = modulus[32 - i].clone();
            residual += quotient[i].clone() * (m.clone() + suffix.double());
            suffix += m;
        }
        b.assert_zero(residual);
    }
}

pub(crate) fn split(words: &[u32; 8]) -> [u8; 32] {
    std::array::from_fn(|i| (words[i / 4] >> (8 * (i % 4))) as u8)
}

pub(crate) fn populate_carries(
    q: &[u8; 32],
    rem: &[u8; 32],
    modulus: &[u8; 32],
    expected: &[i32; 16],
    carries: &mut [F],
    bytes: &mut impl ByteRecord,
) {
    let limb = |values: &[u8; 32], i: usize| u16::from_le_bytes([values[2 * i], values[2 * i + 1]]);
    let mut carry = 0i32;
    let diagonal = |i: usize| {
        (i.saturating_sub(31)..=i.min(31))
            .map(|j| i32::from(q[j]) * i32::from(modulus[i - j]))
            .sum::<i32>()
    };
    for (i, out) in carries.iter_mut().enumerate() {
        let product = diagonal(2 * i) + 256 * diagonal(2 * i + 1);
        let (addend, expected) =
            if i < 16 { (i32::from(limb(rem, i)), expected[i]) } else { (0, 0) };
        carry = (product + addend + carry - expected) >> 16;
        *out = F::from_canonical_u16((carry + 1) as u16);
        bytes.add_bit_range_check((carry + 1) as u16, 13);
    }
}
