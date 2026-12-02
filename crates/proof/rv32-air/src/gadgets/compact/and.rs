use derive::AlignedBorrow;
use p3_field::Field;
use prover_core::Word;
use rv32::byte::ByteRecord;

#[derive(AlignedBorrow, Debug, Clone, Copy)]
#[repr(C)]
pub struct AndNOperation<T, const STEPS: usize> {
    pub value: [Word<T>; STEPS],
}

impl<T: Default, const STEPS: usize> Default for AndNOperation<T, STEPS> {
    fn default() -> Self {
        Self { value: std::array::from_fn(|_| Word::default()) }
    }
}

impl<F: Field, const STEPS: usize> AndNOperation<F, STEPS> {
    pub fn populate(
        &mut self,
        record: &mut impl ByteRecord,
        input: impl IntoIterator<Item = u32>,
    ) -> u32 {
        input.into_iter().enumerate().fold(0u32, |acc, (i, input)| {
            if i == 0 {
                input
            } else {
                let b_bytes = acc.to_le_bytes();
                let c_bytes = input.to_le_bytes();
                for i in 0..4 {
                    record.lookup_and(b_bytes[i], c_bytes[i]);
                }

                let result = acc & input;
                self.value[i - 1] = result.into();
                result
            }
        })
    }
}

use crate::bytes::air::{and_lookup, and_precompute_lc};

pub const fn and_n_num_interactions(n: usize) -> usize {
    (n - 1) * 4
}

pub fn and_n_precompute_lc<AB: prover_core::ir::air::NativeAirBuilder>(
    builder: &mut AB,
    result_words: &[[AB::VarMaybeExt; 4]],
    acc_words: &[[AB::VarMaybeExt; 4]],
    input_words: &[[AB::VarMaybeExt; 4]],
) {
    debug_assert_eq!(result_words.len(), acc_words.len());
    debug_assert_eq!(result_words.len(), input_words.len());

    for (result, (acc, input)) in result_words.iter().zip(acc_words.iter().zip(input_words.iter()))
    {
        for j in 0..4 {
            and_precompute_lc(builder, result[j].clone(), acc[j].clone(), input[j].clone());
        }
    }
}

pub fn and_n_lookup<AB: prover_core::ir::air::NativeAirBuilder>(
    builder: &mut AB,
    is_real: AB::VarMaybeExt,
    n: usize,
) {
    let count = and_n_num_interactions(n);
    for _ in 0..count {
        and_lookup(builder, is_real.clone());
    }
}
