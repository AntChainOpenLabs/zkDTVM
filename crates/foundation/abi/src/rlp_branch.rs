//! The bounded RLP branch recognized by the scan syscall.

pub const CHILDREN: usize = 16;
pub const PREFIXES: usize = CHILDREN + 1;
pub const OFFSETS: usize = PREFIXES + 1;

/// Guest RAM descriptor for a branch payload within an RLP node.
#[repr(C, align(4))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Descriptor {
    pub node: u32,
    pub begin: u32,
    pub end: u32,
    pub matched: u32,
}

const _: () = {
    assert!(size_of::<Descriptor>() == 16);
    assert!(align_of::<Descriptor>() == 4);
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
