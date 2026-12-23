//! Shared semantics of the byte-oriented memory precompiles.

/// EVM bytecode analysis uses a countdown to skip the payload of PUSH1–PUSH32.
pub fn jumpdest_transition(skip: u8, byte: u8) -> (u8, bool) {
    if skip != 0 {
        (skip - 1, false)
    } else if (0x60..=0x7f).contains(&byte) {
        (byte - 0x5f, false)
    } else {
        (0, byte == 0x5b)
    }
}

pub fn jumpdest_bitmap(words: &[u32], skip: &mut u8) -> u32 {
    let mut bitmap = 0;
    for (i, byte) in words.iter().flat_map(|word| word.to_le_bytes()).enumerate() {
        let (next, bit) = jumpdest_transition(*skip, byte);
        *skip = next;
        bitmap |= u32::from(bit) << i;
    }
    bitmap
}

pub const MEMORY_STREAM_BYTES: u32 = 256;
// Reserved source sites fix the first write at site 67, independent of RAM cell width.
pub const MEMORY_STREAM_SOURCE_WORDS: usize = 65;
pub const MEMORY_STREAM_WRITE_SITE: usize = 2 + MEMORY_STREAM_SOURCE_WORDS;
pub const SLOT_WORDS: usize = 8;

/// A 256-bit guest RAM slot with least significant limb first.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Aligned256Slot(pub [u32; 8]);

const _: () = {
    assert!(size_of::<Aligned256Slot>() == 32);
    assert!(align_of::<Aligned256Slot>() == 32);
};

pub fn zext256(value: u32) -> [u32; SLOT_WORDS] {
    [value, 0, 0, 0, 0, 0, 0, 0]
}
