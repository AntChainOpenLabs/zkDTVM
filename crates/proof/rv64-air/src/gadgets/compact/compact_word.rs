use std::ops::{Index, IndexMut};

use derive::AlignedBorrow;
use p3_field::AbstractField;
use prover_core::{ir::air::NativeAirBuilder, Word};
use serde::{Deserialize, Serialize};

#[derive(
    AlignedBorrow, Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize,
)]
#[repr(C)]
pub struct CompactWord<T>(pub [T; 2]);

impl<T> Index<usize> for CompactWord<T> {
    type Output = T;

    fn index(&self, index: usize) -> &Self::Output {
        &self.0[index]
    }
}

impl<T> IndexMut<usize> for CompactWord<T> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.0[index]
    }
}

impl<F: AbstractField> From<u32> for CompactWord<F> {
    fn from(value: u32) -> Self {
        CompactWord([
            F::from_canonical_u32(value & 0xFFFFu32),
            F::from_canonical_u32((value >> 16) & 0xFFFFu32),
        ])
    }
}

impl<F: AbstractField, T: Into<F>> From<Word<T>> for CompactWord<F> {
    fn from(value: Word<T>) -> Self {
        let [value0, value1, value2, value3] = value.0;
        let multiplier = F::from_canonical_u32(1u32 << 8);
        CompactWord([
            value0.into() + value1.into() * multiplier.clone(),
            value2.into() + value3.into() * multiplier,
        ])
    }
}

#[derive(
    AlignedBorrow, Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize,
)]
#[repr(C)]
pub struct CompactWordToWordWitness<T>(pub [T; 2]);

impl<T> Index<usize> for CompactWordToWordWitness<T> {
    type Output = T;

    fn index(&self, index: usize) -> &Self::Output {
        &self.0[index]
    }
}

impl<T> IndexMut<usize> for CompactWordToWordWitness<T> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.0[index]
    }
}

impl<F: AbstractField> From<u32> for CompactWordToWordWitness<F> {
    fn from(value: u32) -> Self {
        Self([
            F::from_canonical_u32((value >> 8) & 0xFFu32),
            F::from_canonical_u32((value >> 24) & 0xFFu32),
        ])
    }
}

pub fn compact_word_to_arr<AB: NativeAirBuilder>(
    compact: &CompactWord<AB::VarMaybeExt>,
    witness: &CompactWordToWordWitness<AB::VarMaybeExt>,
) -> [AB::VarMaybeExt; 4] {
    let byte_shift = AB::VarMaybeExt::from(AB::F::from_canonical_u32(1 << 8));
    let low0 = compact.0[0].clone() - witness.0[0].clone() * byte_shift.clone();
    let low1 = compact.0[1].clone() - witness.0[1].clone() * byte_shift;
    [low0, witness.0[0].clone(), low1, witness.0[1].clone()]
}

pub fn word_to_compact<AB: NativeAirBuilder>(
    word: &Word<AB::VarMaybeExt>,
) -> CompactWord<AB::VarMaybeExt> {
    let byte_shift = AB::VarMaybeExt::from(AB::F::from_canonical_u32(1 << 8));
    CompactWord([
        word[0].clone() + word[1].clone() * byte_shift.clone(),
        word[2].clone() + word[3].clone() * byte_shift,
    ])
}
