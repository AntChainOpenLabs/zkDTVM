//! Canonical physical packet order, fixed by the native application authority.

use serde::{Deserialize, Serialize};

pub const CPU_FULL_WIDTH: usize = 80;
pub const LOGICAL_COUNT: usize = 59;
pub const COUNT: usize = LOGICAL_COUNT + 1;
pub const TAIL_MEMBERS: usize = LOGICAL_COUNT - 14;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Profile {
    Cpu,
    U256,
    Uint256,
    BnFp,
    BlsFp,
    BnFp2AddSub,
    BlsFp2AddSub,
    BnFp2Mul,
    BlsFp2Mul,
    K1Add,
    K1Double,
    R1Add,
    R1Double,
    BnAdd,
    BnDouble,
    BlsAdd,
    BlsDouble,
    ReverseCopy32,
    Uint256MulLo,
    Jumpdest,
    MemsetZero,
    MemcpyStream,
    Swap256,
    AddSubCmp256,
    EqIsZero256,
    Uint256DivRem,
    KeccakSponge,
    Shift256,
    Copy32,
    StoreU32Zext256,
    ProjectedDivRem,
    ShortReverse,
    ShortMulLo,
    ShortShift,
    K1Recover,
    RlpBranchScan,
    Blake2f,
    Keccak,
    ShaExtend,
    ShaCompress,
    RamOrigin,
    SortedRam,
    Program,
    Image,
    Input,
    Byte,
    KeccakRounds,
    ShaExtendRounds,
    ShaCompressRounds,
    InputPrefix,
    InputFrame,
    InputWords,
    InputCompression,
    Bitwise,
    Shift,
    Mul,
    DivRem,
    WideHigh,
    ByteMem,
    TailBundle,
}

impl Profile {
    pub const ALU: [Self; 6] =
        [Self::Bitwise, Self::Shift, Self::Mul, Self::DivRem, Self::WideHigh, Self::ByteMem];

    pub const fn is_alu(self) -> bool {
        matches!(
            self,
            Self::Bitwise | Self::Shift | Self::Mul | Self::DivRem | Self::WideHigh | Self::ByteMem
        )
    }

    /// ALU transport lanes per trace row. Other profiles use a single lane.
    pub const fn lanes(self) -> usize {
        match self {
            Self::Bitwise | Self::Shift | Self::Mul => 4,
            Self::WideHigh => 8,
            Self::ByteMem => 2,
            _ => 1,
        }
    }

    pub const DICTIONARIES: [Self; 2] = [Self::Program, Self::Image];
    pub const INPUT: [Self; 5] = [
        Self::Input,
        Self::InputPrefix,
        Self::InputFrame,
        Self::InputWords,
        Self::InputCompression,
    ];

    pub const fn input_budget_endpoints(self) -> usize {
        match self {
            Self::Input => 4,
            p if p.input().is_some() => 2,
            _ => 0,
        }
    }

    pub const fn input(self) -> Option<usize> {
        match self {
            Self::Input => Some(0),
            Self::InputPrefix => Some(1),
            Self::InputFrame => Some(2),
            Self::InputWords => Some(3),
            Self::InputCompression => Some(4),
            _ => None,
        }
    }

    pub const fn dictionary(self) -> Option<usize> {
        match self {
            Self::Program => Some(0),
            Self::Image => Some(1),
            _ => None,
        }
    }

    pub const NUMERIC: [Self; 36] = [
        Self::U256,
        Self::Uint256,
        Self::BnFp,
        Self::BlsFp,
        Self::BnFp2AddSub,
        Self::BlsFp2AddSub,
        Self::BnFp2Mul,
        Self::BlsFp2Mul,
        Self::K1Add,
        Self::K1Double,
        Self::R1Add,
        Self::R1Double,
        Self::BnAdd,
        Self::BnDouble,
        Self::BlsAdd,
        Self::BlsDouble,
        Self::ReverseCopy32,
        Self::Uint256MulLo,
        Self::Jumpdest,
        Self::MemsetZero,
        Self::MemcpyStream,
        Self::Swap256,
        Self::AddSubCmp256,
        Self::EqIsZero256,
        Self::Uint256DivRem,
        Self::KeccakSponge,
        Self::Shift256,
        Self::Copy32,
        Self::StoreU32Zext256,
        Self::ProjectedDivRem,
        Self::ShortReverse,
        Self::ShortMulLo,
        Self::ShortShift,
        Self::K1Recover,
        Self::RlpBranchScan,
        Self::Blake2f,
    ];

    pub const ALL: [Self; LOGICAL_COUNT] = {
        let tail = [
            Self::Keccak,
            Self::ShaExtend,
            Self::ShaCompress,
            Self::RamOrigin,
            Self::SortedRam,
            Self::Program,
            Self::Image,
            Self::Input,
            Self::Byte,
            Self::KeccakRounds,
            Self::ShaExtendRounds,
            Self::ShaCompressRounds,
            Self::InputPrefix,
            Self::InputFrame,
            Self::InputWords,
            Self::InputCompression,
            Self::Bitwise,
            Self::Shift,
            Self::Mul,
            Self::DivRem,
            Self::WideHigh,
            Self::ByteMem,
        ];
        let mut profiles = [Self::Cpu; LOGICAL_COUNT];
        let mut index = 0;
        while index < Self::NUMERIC.len() {
            profiles[1 + index] = Self::NUMERIC[index];
            index += 1;
        }
        let mut rest = 0;
        while rest < tail.len() {
            profiles[1 + index + rest] = tail[rest];
            rest += 1;
        }
        profiles
    };

    pub const TAIL: [Self; TAIL_MEMBERS] = {
        let mut members = [Self::Cpu; TAIL_MEMBERS];
        let mut i = 0;
        let mut j = 0;
        while i < LOGICAL_COUNT {
            let profile = Self::ALL[i];
            if !matches!(
                profile,
                Self::Cpu
                    | Self::RamOrigin
                    | Self::SortedRam
                    | Self::Program
                    | Self::Image
                    | Self::Byte
                    | Self::WideHigh
                    | Self::ByteMem
                    | Self::Bitwise
                    | Self::Shift
                    | Self::Mul
                    | Self::Jumpdest
                    | Self::K1Recover
                    | Self::Blake2f
            ) {
                members[j] = profile;
                j += 1;
            }
            i += 1;
        }
        assert!(j == TAIL_MEMBERS);
        members
    };

    pub fn tail_slot(self) -> Option<usize> {
        Self::TAIL.iter().position(|&p| p == self)
    }

    pub const fn optional_tail(self) -> bool {
        matches!(
            self,
            Self::MemsetZero
                | Self::ReverseCopy32
                | Self::Uint256MulLo
                | Self::Swap256
                | Self::AddSubCmp256
                | Self::EqIsZero256
                | Self::InputWords
                | Self::MemcpyStream
                | Self::Uint256DivRem
                | Self::Shift256
                | Self::Copy32
                | Self::StoreU32Zext256
                | Self::ProjectedDivRem
                | Self::ShortReverse
                | Self::ShortMulLo
                | Self::ShortShift
                | Self::RlpBranchScan
        )
    }
}
