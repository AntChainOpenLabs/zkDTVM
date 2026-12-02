//! Host/device record layouts for the native proof pipeline.

pub const RAM_BUCKETS: usize = 128;
pub const RAM_SITE_LIMIT: usize = 1 << u8::BITS;

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct CpuStepRecord {
    pub pc_idx: u32,
    pub r0: u32,
    pub r1: u32,
    pub r2_before: u32,
    pub mem_or_res: u32,
    pub flags: u32,
}

impl CpuStepRecord {
    pub const MICRO: u32 = 1;
    pub const U256_HEAD: u32 = 2;
    pub const ECALL_KIND_SHIFT: usize = 2;

    pub fn is_micro(self) -> bool {
        self.flags & Self::MICRO != 0
    }

    /// The U256 head and following synthetic row share the guest step.
    pub fn advances_step(self) -> bool {
        self.flags & Self::U256_HEAD == 0
    }
}

/// Prepared decoder result indexed by the same pc index in both proof passes.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct CpuRomRecord {
    pub op_b: u32,
    pub op_c: u32,
    pub static_value: u32,
    pub static_target: u32,
    pub flags: u32,
    pub opcode_and_rd: u32,
    pub ext_bus: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct AluRecord {
    pub step: u32,
    pub a: u32,
    pub b: u32,
    pub sub_op: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct Fixed256Record {
    pub step: u32,
    pub dst: u32,
    pub src: u32,
    pub code: u32,
    pub words: [u32; 17],
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct DivRem256Record {
    pub step: u32,
    pub dst: u32,
    pub src: u32,
    pub code: u32,
    pub words: [[u32; 8]; 5],
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct KeccakPermRecord {
    pub step: u32,
    pub addr: u32,
    pub state_in: [u64; 25],
}

impl AluRecord {
    pub fn opcode(self) -> crate::Opcode {
        crate::Opcode::from_u8(self.sub_op as u8).expect("trusted ALU sub-opcode")
    }

    pub fn result(self) -> u32 {
        use crate::Opcode::*;
        let (a, b) = (self.a, self.b);
        match self.opcode() {
            XOR => a ^ b,
            OR => a | b,
            AND => a & b,
            SLL => a.wrapping_shl(b),
            SRL => a.wrapping_shr(b),
            SRA => (a as i32).wrapping_shr(b) as u32,
            MUL => a.wrapping_mul(b),
            MULH => ((i64::from(a as i32) * i64::from(b as i32)) >> 32) as u32,
            MULHU => ((u64::from(a) * u64::from(b)) >> 32) as u32,
            MULHSU => ((i64::from(a as i32) * i64::from(b)) >> 32) as u32,
            op @ (DIV | DIVU | REM | REMU) => {
                let (quotient, remainder) = crate::get_quotient_and_remainder(a, b, op);
                if matches!(op, REM | REMU) {
                    remainder
                } else {
                    quotient
                }
            }
            _ => unreachable!("non-ALU opcode in native record"),
        }
    }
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

/// Within a bucket the key orders records by address, step, site and write kind.
/// A stable sort by address alone preserves the chronological producer's order.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct RamEffectRecord {
    pub key: u64,
    pub val: u64,
}

impl RamEffectRecord {
    pub fn new(
        address: u32,
        step: u32,
        site: u8,
        kind: WriteKind,
        before: u32,
        after: u32,
    ) -> Option<(usize, Self)> {
        if address & 3 != 0 || address >> 31 != 0 {
            return None;
        }
        let bucket = (address >> 24) as usize;
        let addr_rem = u64::from((address >> 2) & ((1 << 22) - 1));
        let key = (addr_rem << 42) | (u64::from(step) << 10) | (u64::from(site) << 2) | kind as u64;
        let val = (u64::from(after) << 32) | u64::from(before);
        Some((bucket, Self { key, val }))
    }

    pub fn address(self, bucket: usize) -> u32 {
        ((bucket as u32) << 24) | ((self.key >> 42) as u32) << 2
    }

    pub fn step(self) -> u32 {
        (self.key >> 10) as u32
    }
    pub fn site(self) -> u8 {
        (self.key >> 2) as u8
    }
    pub fn before(self) -> u32 {
        self.val as u32
    }
    pub fn after(self) -> u32 {
        (self.val >> 32) as u32
    }

    pub fn write_kind(self) -> WriteKind {
        match self.key & 3 {
            0 => WriteKind::Read,
            1 => WriteKind::SubWrite,
            2 => WriteKind::FullOverwrite,
            _ => unreachable!("invalid RAM write kind"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct HintImportRecord {
    pub addr_word: u32,
    pub import_step: u32,
    pub value: u32,
}

impl HintImportRecord {
    pub fn address(self) -> u32 {
        self.addr_word << 2
    }
}

/// Sorted RAM trace packing shared by the AIR and native witness layout.
pub const RAM_ACCESS_EVENTS_PER_ROW: usize = 4;

/// A point has equal bounds. A gap excludes both bounds and carries value zero.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct RamImageEntry {
    pub lower: u32,
    pub upper: u32,
    pub value: u32,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct RamCutRecord {
    pub addr: u32,
    pub step: u32,
    pub after: u32,
    pub upper: u32,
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
    assert!(size_of::<CpuStepRecord>() == 24);
    assert!(size_of::<CpuRomRecord>() == 28);
    assert!(size_of::<AluRecord>() == 16);
    assert!(size_of::<KeccakPermRecord>() == 208);
    assert!(size_of::<RamEffectRecord>() == 16);
    assert!(size_of::<HintImportRecord>() == 12);
    assert!(size_of::<RamImageEntry>() == 12);
    assert!(size_of::<RamCutRecord>() == 24);
};
