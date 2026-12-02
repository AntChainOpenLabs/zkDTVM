use ruint::Uint;

pub fn from_words<const BITS: usize, const LIMBS: usize>(words: &[u32]) -> Uint<BITS, LIMBS> {
    assert_eq!(words.len(), 2 * LIMBS);
    Uint::from_limbs(core::array::from_fn(|i| {
        u64::from(words[2 * i]) | (u64::from(words[2 * i + 1]) << 32)
    }))
}

pub fn to_words<const BITS: usize, const LIMBS: usize, const WORDS: usize>(
    value: Uint<BITS, LIMBS>,
) -> [u32; WORDS] {
    assert_eq!(WORDS, 2 * LIMBS);
    core::array::from_fn(|i| (value.as_limbs()[i / 2] >> (32 * (i % 2))) as u32)
}
