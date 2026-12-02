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

pub fn is_aligned_copy32(dst: u32, src: u32, immediate: u16) -> bool {
    immediate == 31 && (dst | src).is_multiple_of(8)
}

pub fn zext256(value: u32) -> [u32; SLOT_WORDS] {
    [value, 0, 0, 0, 0, 0, 0, 0]
}

/// Reverse the selected big-endian byte sequence into a zero-extended slot.
pub fn reverse_to_slot(source: &[u32], alignment: u32, len: u32) -> [u32; SLOT_WORDS] {
    let mut output = [0; SLOT_WORDS];
    for i in 0..len as usize {
        let j = alignment as usize + len as usize - 1 - i;
        let byte = (source[j / 4] >> (8 * (j % 4))) & 255;
        output[i / 4] |= byte << (8 * (i % 4));
    }
    output
}

pub fn covered_words(address: u32, len: u32) -> usize {
    ((address & 3) + len).div_ceil(4) as usize
}

/// A bounded snapshot of the copied bytes and the only destination words
/// that can retain old bytes. An empty source denotes a zero fill.
pub struct MemoryStream<'a> {
    pub dst: u32,
    pub src: u32,
    pub len: u32,
    pub old: [u32; 2],
    pub source: &'a [u32],
}

impl MemoryStream<'_> {
    pub fn kept(&self, word: usize) -> Option<u32> {
        let left = self.dst as usize & 3;
        let end = left + self.len as usize;
        if 4 * word < left {
            Some(self.old[0])
        } else if 4 * (word + 1) > end {
            Some(self.old[1])
        } else {
            None
        }
    }

    pub fn overwrite(&self, word: usize, old: u32) -> u32 {
        let left = self.dst as usize & 3;
        let end = left + self.len as usize;
        let source_offset = self.src as usize & 3;
        let mut out = old.to_le_bytes();
        for (lane, value) in out.iter_mut().enumerate() {
            let position = 4 * word + lane;
            if (left..end).contains(&position) {
                let input = position - left + source_offset;
                *value = if self.source.is_empty() {
                    0
                } else {
                    (self.source[input / 4] >> (8 * (input % 4))) as u8
                };
            }
        }
        u32::from_le_bytes(out)
    }
}
