use alloc::vec::Vec;

/// Maximum frame length in bytes for `HINT_LEN` and `HINT_READ`, before padding.
pub const MAX_HINT_FRAME_BYTES: u64 = (1 << 31) - 4;

/// Bytes per instruction or serialized word. An RV64 RAM cell holds two words.
pub const WORD_BYTES: usize = 4;

/// BLS12-381 base-field modulus in little-endian byte order.
pub const BLS12381_BASE_FIELD_MODULUS: [u8; 48] = [
    171, 170, 255, 255, 255, 255, 254, 185, 255, 255, 83, 177, 254, 255, 171, 30, 36, 246, 176,
    246, 160, 210, 48, 103, 191, 18, 133, 243, 132, 75, 119, 100, 215, 172, 75, 67, 182, 167, 27,
    75, 154, 230, 127, 57, 234, 17, 1, 26,
];

/// The KoalaBear prime.
pub const KOALABEAR_PRIME: u32 = 0x7F00_0001;

/// Exclusive upper address for allocations in the default guest linker layout.
/// The runtime checks instruction fetches and data accesses separately.
pub const GUEST_MEMORY_LIMIT: usize = 0x7F00_0000;

/// Initial guest stack-pointer slot.
pub const GUEST_STACK_TOP: u32 = 0x0020_0400;

/// ELF image base used by the guest linker.
pub const GUEST_IMAGE_BASE: u32 = 0x0020_0800;

pub fn words_to_bytes_le_vec(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

pub fn words_to_bytes_le<const B: usize>(words: &[u32]) -> [u8; B] {
    debug_assert_eq!(words.len() * WORD_BYTES, B);
    let mut iter = words.iter().flat_map(|word| word.to_le_bytes());
    core::array::from_fn(|_| iter.next().unwrap())
}

pub fn bytes_to_words_le<const W: usize>(bytes: &[u8]) -> [u32; W] {
    debug_assert_eq!(bytes.len(), W * WORD_BYTES);
    let mut iter = bytes.as_chunks::<WORD_BYTES>().0.iter().copied().map(u32::from_le_bytes);
    core::array::from_fn(|_| iter.next().unwrap())
}
