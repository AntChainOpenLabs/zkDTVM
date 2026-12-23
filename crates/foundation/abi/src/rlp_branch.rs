//! The bounded RLP branch recognized by the scan syscall.

pub const CHILDREN: usize = 16;
/// Each child and the trailing value have one RLP prefix.
pub const PREFIXES: usize = CHILDREN + 1;
/// One offset per prefix followed by the exclusive end of the payload.
pub const OFFSETS: usize = PREFIXES + 1;

/// Three RV64 RAM cells hold the node address, the range `begin..end` in
/// bytes relative to that address, and the result with its reserved word.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Descriptor {
    pub node: u64,
    pub begin: u32,
    pub end: u32,
    /// The syscall writes one on a match and zero otherwise.
    pub matched: u32,
    /// The guest initializes this word to zero. The syscall leaves it unchanged.
    pub reserved: u32,
}

const _: () = {
    assert!(size_of::<Descriptor>() == 24);
    assert!(align_of::<Descriptor>() == 8);
};

/// Accept a list payload consisting of empty children or 32-byte references
/// followed by an empty value. Offsets are relative to the outer RLP node.
pub fn scan(begin: u32, end: u32, mut read: impl FnMut(u32) -> u8) -> Option<[u32; OFFSETS]> {
    let mut offsets = [0; OFFSETS];
    let mut pos = begin;
    for (i, offset) in offsets[..PREFIXES].iter_mut().enumerate() {
        let rest = end.checked_sub(pos)?;
        if rest == 0 {
            return None;
        }
        let length = match read(pos) {
            0x80 => 1,
            0xa0 if i < CHILDREN => 33,
            _ => return None,
        };
        if length > rest {
            return None;
        }
        *offset = pos;
        pos += length;
    }
    offsets[PREFIXES] = pos;
    (pos == end).then_some(offsets)
}
