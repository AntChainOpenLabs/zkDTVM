//! Host/device record layouts for the native proof pipeline.

pub const RAM_BUCKETS: usize = 128;
pub const RAM_SITE_LIMIT: usize = 1 << u8::BITS;

/// Sorted RAM trace packing shared by the AIR and native witness layout.
pub const RAM_ACCESS_EVENTS_PER_ROW: usize = 4;

/// The low bit of an aligned byte PC identifies a U256 continuation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct CpuStepRecord {
    pub pc_and_micro: u32,
    pub step: u32,
    pub lhs: u64,
    /// Loads and stores take the signed offset from ROM. This slot then holds
    /// the whole predecessor cell (zero for SD). ECALL continuations keep x13.
    pub rhs_or_before: u64,
    /// Original rd value. For ECALL, x5 is a checked u32 selector. HINT_LEN
    /// uses the upper half to carry a signed length (-1 means no frame).
    pub old: u64,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct CpuRomRecord {
    pub b: u64,
    pub c: u64,
    pub target: u32,
    pub ports: u32,
    pub flags: u32,
    pub bus: u32,
}

const _: () = {
    assert!(std::mem::size_of::<CpuStepRecord>() == 32);
    assert!(std::mem::size_of::<CpuRomRecord>() == 32);
};

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct KeccakPermRecord {
    pub step: u32,
    /// Reserved in round records. The controller carries the guest address.
    pub addr: u32,
    pub state_in: [u64; 25],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum WriteKind {
    Read = 0,
    SubWrite = 1,
    FullOverwrite = 2,
}

impl WriteKind {
    pub const fn from_write(write: bool) -> Self {
        if write {
            Self::SubWrite
        } else {
            Self::Read
        }
    }
}

/// A point has equal bounds. A gap excludes both bounds and carries value zero.
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct RamImageEntry {
    pub lower: u64,
    pub upper: u64,
    pub value: u64,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct RamCutRecord {
    pub addr: u64,
    pub step: u32,
    pub after: u64,
    pub upper: u64,
    pub site: u32,
    pub flags: u32,
}

impl RamCutRecord {
    pub const HAS_PREV: u32 = 1;
    pub const IN_GAP: u32 = 2;
    pub const HAS_IMPORT: u32 = 4;
    pub const ACCESSED: u32 = 8;
}

const _: () = {
    assert!(size_of::<KeccakPermRecord>() == 208);
    assert!(std::mem::offset_of!(KeccakPermRecord, state_in) == 8);
    assert!(size_of::<RamImageEntry>() == 24);
    assert!(size_of::<RamCutRecord>() == 40);
};

/// A completed permutation captured by the interpreter for witness generation.
pub struct CapturedPermutation {
    pub input: [u64; 25],
    pub output: [u64; 25],
}
