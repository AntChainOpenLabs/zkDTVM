use crate::relations;
use p3_field::AbstractField;
use protocol::InteractionKind;
use prover_core::{ir::air::NativeAirBuilder, KoalaBear as F};
use rv64::ByteOpcode;
pub(crate) mod aligned;
fn c<AB: NativeAirBuilder>(value: u32) -> AB::VarMaybeExt {
    AB::F::from_canonical_u32(value).into()
}

fn range_bytes<AB: NativeAirBuilder>(b: &mut AB, bytes: &[AB::VarMaybeExt]) {
    let z = AB::zero_maybe();
    for pair in bytes.chunks_exact(2) {
        b.retain_precomputed(b.lookup_denominator(
            c::<AB>(InteractionKind::Byte as u32),
            [
                c::<AB>(ByteOpcode::U8Range as u32),
                z.clone(),
                z.clone(),
                pair[0].clone(),
                pair[1].clone(),
            ],
        ));
    }
}

pub(crate) fn eval_mul<AB: NativeAirBuilder>(
    b: &mut AB,
    lhs: &[AB::VarMaybeExt; 32],
    rhs: &[AB::VarMaybeExt; 32],
    product: &[AB::VarMaybeExt; 16],
    carries: &[AB::VarMaybeExt; 16],
) {
    // Same byte convolution as Mul. Only the low 256 bits are observable.
    let mut previous = AB::zero_maybe();
    for i in 0..16 {
        let pair = |v: &[AB::VarMaybeExt; 32], j: usize| {
            v[2 * j].clone() + c::<AB>(256) * v[2 * j + 1].clone()
        };
        let mut total = previous;
        let mut high = AB::zero_maybe();
        for j in 0..=i {
            total = total + pair(lhs, j) * pair(rhs, i - j);
            high = high + lhs[2 * j + 1].clone() * rhs[2 * (i - j) + 1].clone();
        }
        previous = carries[i].clone() + high;
        b.assert_eq(total, product[i].clone() + c::<AB>(65536) * previous.clone());
    }
}
pub(crate) fn mul_output(words: &[u32; 17]) -> ([u16; 16], [u16; 16]) {
    let (mut product, mut carry) = ([0; 16], [0; 16]);
    let mut coefficients = [0u32; 32];
    let lhs: [u8; 32] = std::array::from_fn(|i| words[9 + i / 4].to_le_bytes()[i % 4]);
    let rhs: [u8; 32] = std::array::from_fn(|i| words[i / 4].to_le_bytes()[i % 4]);
    for i in 0..32 {
        for j in 0..32 - i {
            coefficients[i + j] += u32::from(lhs[i]) * u32::from(rhs[j]);
        }
    }
    let mut previous = 0;
    for i in 0..16 {
        let total = coefficients[2 * i] + 256 * coefficients[2 * i + 1] + previous;
        previous = total >> 16;
        product[i] = total as u16;
        carry[i] = previous as u16;
    }
    (product, carry)
}
