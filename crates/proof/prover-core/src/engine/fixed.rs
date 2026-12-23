//! Complete fixed P definitions for the finite native profiles. Source names
//! here come from the trusted setup directory, never the proof's active A set.
use crate::{
    engine::arithmetic::VerifierArithmetic,
    protocol::blake3::{self, CONSTANT_HEIGHT, CONSTANT_PREP_WIDTH},
};
use ::protocol::chip::{ChipIdentity, HartChip, StaticChip};
use p3_field::PrimeField32;
use p3_matrix::Dimensions;

const BYTE_XOR_SPLITS: usize = protocol::ByteOpcode::XOR_SPLITS.len();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Table {
    Byte,
    Register,
    BlakeConstants,
    JumpdestFsm,
    K1Comb,
}
pub const JUMPDEST_FSM_NAME: &str = StaticChip::JumpdestFsm.name();
pub const JUMPDEST_FSM_HEIGHT: usize = 14;
impl Table {
    pub fn dimensions(self) -> Dimensions {
        match self {
            Self::Byte => Dimensions {
                width: 24 + BYTE_XOR_SPLITS,
                height: ::protocol::native_request::BYTE_ROWS,
            },
            Self::Register => Dimensions { width: 1, height: 32 },
            Self::BlakeConstants => {
                Dimensions { width: CONSTANT_PREP_WIDTH, height: CONSTANT_HEIGHT }
            }
            Self::JumpdestFsm => Dimensions { width: 4, height: 1 << JUMPDEST_FSM_HEIGHT },
            Self::K1Comb => {
                Dimensions { width: ::protocol::k1_comb::WIDTH, height: ::protocol::k1_comb::ROWS }
            }
        }
    }
    pub fn evaluate<T: VerifierArithmetic>(self, point: &[T]) -> Result<Vec<T>, &'static str> {
        let height = self.dimensions().height.ilog2() as usize;
        if point.len() < height {
            return Err("analytic P point prefix");
        }
        let bits = (0..height).map(|i| point[height - 1 - i]).collect::<Vec<_>>();
        let power = |i| T::from_canonical_u32(1u32 << i);
        match self {
            Self::Register => return Ok(vec![(0..5).map(|i| power(i) * bits[i]).sum()]),
            Self::BlakeConstants => {
                let mut columns = vec![T::zero(); CONSTANT_PREP_WIDTH];
                for row in 0..CONSTANT_HEIGHT {
                    let weight = bits
                        .iter()
                        .enumerate()
                        .map(|(i, &bit)| if row >> i & 1 == 0 { T::one() - bit } else { bit })
                        .product::<T>();
                    for (column, value) in
                        columns.iter_mut().zip(blake3::constant_row::<crate::protocol::Val>(row))
                    {
                        *column += weight * T::from_canonical_u32(value.as_canonical_u32());
                    }
                }
                return Ok(columns);
            }
            Self::JumpdestFsm => {
                let one = T::one();
                let sum_bits = |values: &[T]| {
                    values.iter().enumerate().map(|(i, &bit)| power(i) * bit).sum::<T>()
                };
                let (byte, skip) = bits.split_at(8);
                let low_zero = skip[..5].iter().map(|&bit| one - bit).product::<T>();
                let low_skip = sum_bits(&skip[..5]);
                let small = one - skip[5];
                let skip_zero = small * low_zero;
                let skip_max = skip[5] * low_zero;
                let push = (one - byte[7]) * byte[6] * byte[5];
                let jumpdest = byte
                    .iter()
                    .enumerate()
                    .map(|(i, &bit)| if (0x5b >> i) & 1 == 1 { bit } else { one - bit })
                    .product::<T>();
                return Ok(vec![
                    small * low_skip + T::from_canonical_u32(32) * skip_max,
                    (small + skip_max) * sum_bits(byte),
                    small * (low_skip + low_zero - one)
                        + T::from_canonical_u32(31) * skip_max
                        + skip_zero * push * (one + sum_bits(&byte[..5])),
                    skip_zero * jumpdest,
                ]);
            }
            Self::K1Comb => {
                let mut weights = vec![T::one()];
                for &bit in &bits {
                    let old = weights.len();
                    for i in 0..old {
                        let right = weights[i] * bit;
                        weights.push(right);
                        weights[i] -= right;
                    }
                }
                let mut output = vec![T::zero(); ::protocol::k1_comb::WIDTH];
                for (i, weight) in weights.into_iter().enumerate() {
                    for (result, value) in output.iter_mut().zip(::protocol::k1_comb::row(i)) {
                        *result += weight * T::from_canonical_u32(u32::from(value));
                    }
                }
                return Ok(output);
            }
            Self::Byte => {}
        }
        let (gamma, beta) = bits.split_at(8);
        let and = (0..8).map(|i| power(i) * beta[i] * gamma[i]).sum::<T>();
        let xor = (0..8).map(|i| power(i) * (beta[i] + gamma[i])).sum::<T>() - and.double();
        let mut shr = T::zero();
        let mut carry = T::zero();
        for shift in 0..8 {
            let selector = (0..3)
                .map(|j| if shift >> j & 1 == 1 { gamma[j] } else { T::one() - gamma[j] })
                .product::<T>();
            shr += selector * (shift..8).map(|i| power(i - shift) * beta[i]).sum::<T>();
            carry += selector * (0..shift).map(|i| power(i) * beta[i]).sum::<T>();
        }
        let u16 = (0..16).map(|i| power(i) * bits[i]).sum::<T>();
        let mut high = T::one();
        let mut width = T::zero();
        let mut highest = T::zero();
        for i in (0..16).rev() {
            let h = bits[i] * high;
            width += T::from_canonical_usize(i) * h;
            highest += power(i) * h;
            high *= T::one() - bits[i];
        }
        let mut columns = vec![and, xor, shr, carry, u16 - highest, width];
        columns.extend_from_slice(beta);
        columns.extend_from_slice(gamma);
        let mut xor_low = T::zero();
        for i in 0..BYTE_XOR_SPLITS {
            xor_low += power(i) * (beta[i] + gamma[i] - (beta[i] * gamma[i]).double());
            columns.push(xor_low);
        }
        // Chi on three distinct address axes is multilinear, so this is
        // its exact extension from the Boolean address cube.
        for (first, count) in [(0, 3), (3, 2)] {
            let mut packed = T::zero();
            for i in 0..count {
                let lane = first + i;
                for z in 0..3 {
                    let a = bits[3 * lane + z];
                    let b = bits[3 * ((lane + 1) % 5) + z];
                    let c = bits[3 * ((lane + 2) % 5) + z];
                    let mask = (T::one() - b) * c;
                    packed += power(9 * i + z) * (a + mask - (a * mask).double());
                }
            }
            columns.push(packed);
        }
        Ok(columns)
    }
}

/// Recipes in trusted setup order. Static's selected catalog sources are
/// separate from this inventory and must still be authenticated.
pub fn directory(
    inventory: &[(ChipIdentity, Dimensions)],
) -> Result<Option<Vec<Table>>, &'static str> {
    let [(name, dimensions)] = inventory else {
        return Ok(inventory.is_empty().then(Vec::new));
    };
    let table = match name {
        ChipIdentity::Hart(HartChip::RequestByte) => Table::Byte,
        ChipIdentity::Static(StaticChip::JumpdestFsm) => Table::JumpdestFsm,
        ChipIdentity::Static(StaticChip::K1Comb) => Table::K1Comb,
        _ => return Ok(None),
    };
    if table.dimensions() != *dimensions {
        return Err("trusted analytic P geometry");
    }
    Ok(Some(vec![table]))
}
pub fn evaluate<T: VerifierArithmetic>(
    inventory: &[(ChipIdentity, Dimensions)],
    point: &[T],
) -> Result<Option<Vec<Vec<T>>>, &'static str> {
    directory(inventory)?
        .map(|tables| tables.into_iter().map(|table| table.evaluate(point)).collect())
        .transpose()
}
