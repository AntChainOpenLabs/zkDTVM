use alloc::vec::Vec;
use core::fmt::{Display, Formatter, Result};
use p3_field::Field;

/// Stable interaction-bus identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
pub enum InteractionKind {
    Byte = 5,

    ShaExtend = 10,
    ShaCompress = 11,
    Keccak = 12,

    BitVec = 16,

    /// Recursion-only interaction domain.
    Recursion = 64,
}

/// Stable operations of the fixed Byte dictionary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[allow(clippy::upper_case_acronyms)]
#[repr(u8)]
pub enum ByteOpcode {
    AND = 0,
    OR = 1,
    XOR = 2,
    U8Range = 3,
    ShrCarry = 4,
    MSB = 5,
    BitRange = 6,
    U16Range = 7,
    BitVec = 8,
    XorSplit1 = 9,
    XorSplit2 = 10,
    XorSplit3 = 11,
    XorSplit4 = 12,
    XorSplit5 = 13,
    XorSplit6 = 14,
    XorSplit7 = 15,
    KeccakChi = 16,
}

impl ByteOpcode {
    pub const XOR_SPLITS: [Self; 7] = [
        Self::XorSplit1,
        Self::XorSplit2,
        Self::XorSplit3,
        Self::XorSplit4,
        Self::XorSplit5,
        Self::XorSplit6,
        Self::XorSplit7,
    ];

    #[must_use]
    pub fn all() -> Vec<Self> {
        Self::iter().collect()
    }

    pub fn iter() -> impl Iterator<Item = Self> {
        [
            Self::AND,
            Self::OR,
            Self::XOR,
            Self::U8Range,
            Self::ShrCarry,
            Self::MSB,
            Self::BitRange,
            Self::U16Range,
            Self::BitVec,
        ]
        .into_iter()
        .chain(Self::XOR_SPLITS)
        .chain([Self::KeccakChi])
    }

    #[must_use]
    pub fn as_field<F: Field>(self) -> F {
        F::from_canonical_u8(self as u8)
    }
}

/// Native tuple namespaces. The nonzero coefficient after the last tuple
/// element fixes the tuple length and distinguishes the encodings.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum NativeLookupKey {
    MemberBase = 1,
    Request = 3,
    RequestByte = 4,
}

/// Bound on the unscoped native key polynomial, including its tuple marker.
pub const NATIVE_LOOKUP_DEGREE_LIMIT: usize = 1024;

/// Private MemberBase lookup label within a Jumpdest member.
pub const JUMPDEST_FSM_BUS: u32 = 30;

/// Private links between the BLAKE2F head and round sources.
pub const BLAKE2F_STATE_BUS: u32 = 40;
pub const BLAKE2F_MSG_BUS: u32 = 41;

/// Request-wide native lookup relations.
pub mod native_request {
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    #[repr(u16)]
    pub enum Relation {
        Rom = 3,
        HintFrame = 6,
        HintQueueEdge = 7,
        HintImport = 8,
        HintFrameEdge = 9,
        Image = 10,
        NumericCall = 14,
        KeccakRound = 16,
        ShaExtendRound = 17,
        ShaCompressRound = 18,
        RamEffect = 22,
        BitwiseEffect = 24,
        ShiftEffect = 25,
        MulDivEffect = 26,
        InputCall = 27,
        U256ExtraCall = 28,
        RamFirst = 29,
        WideHigh = 30,
        ByteMem = 23,
        InputBudgetEdge = 31,
    }

    use Relation::*;

    impl Relation {
        pub const ALL: [Self; 20] = [
            Rom,
            HintFrame,
            HintQueueEdge,
            HintImport,
            HintFrameEdge,
            Image,
            NumericCall,
            KeccakRound,
            ShaExtendRound,
            ShaCompressRound,
            RamEffect,
            BitwiseEffect,
            ShiftEffect,
            MulDivEffect,
            InputCall,
            U256ExtraCall,
            RamFirst,
            WideHigh,
            ByteMem,
            InputBudgetEdge,
        ];
    }

    pub const fn relation_bit(relation: Relation) -> u32 {
        1 << relation as u16
    }

    pub const BYTE_LOG_HEIGHT: usize = 16;
    pub const BYTE_ROWS: usize = 1 << BYTE_LOG_HEIGHT;

    macro_rules! budget_slots {
        ($($id:ident),+ $(,)?) => {
            /// Relation IDs in budget-slot order, before CPU rows and the RAM ledger.
            pub const BOUNDED: [usize; 10] = [$($id as usize),+];
            pub const RELATION_BUDGET_NAMES: [&str; NATIVE_RELATION_BUDGETS] =
                [$(stringify!($id)),+, "CPU_ROWS", "RAM_LEDGER"];
        };
    }
    budget_slots!(
        NumericCall,
        KeccakRound,
        ShaExtendRound,
        ShaCompressRound,
        BitwiseEffect,
        ShiftEffect,
        MulDivEffect,
        U256ExtraCall,
        WideHigh,
        ByteMem
    );
    pub const BOUNDED_COUNT: usize = BOUNDED.len();
    pub const CPU_ROWS_SLOT: usize = BOUNDED_COUNT;
    pub const RAM_LEDGER_SLOT: usize = BOUNDED_COUNT + 1;
    pub const NATIVE_RELATION_BUDGETS: usize = BOUNDED_COUNT + 2;

    pub const CPU_SENT_BOUNDED_MASK: u32 = relation_bit(NumericCall)
        | relation_bit(BitwiseEffect)
        | relation_bit(ShiftEffect)
        | relation_bit(MulDivEffect)
        | relation_bit(U256ExtraCall)
        | relation_bit(WideHigh)
        | relation_bit(ByteMem);
    pub const CPU_ROOTED_SEND_MASK: u32 = CPU_SENT_BOUNDED_MASK | relation_bit(InputCall);
    pub const CPU_EFFECT_MASK: u32 = CPU_ROOTED_SEND_MASK | relation_bit(RamEffect);
    pub const HASH_ROUND_MASK: u32 =
        relation_bit(KeccakRound) | relation_bit(ShaExtendRound) | relation_bit(ShaCompressRound);
    pub const RAM_RECV_MASK: u32 =
        relation_bit(RamEffect) | relation_bit(RamFirst) | relation_bit(HintImport);
    pub const RAM_INIT_SEND_MASK: u32 = relation_bit(Image) | relation_bit(RamFirst);
    pub const UNIT_REQUEST_MASK: u32 =
        CPU_ROOTED_SEND_MASK | HASH_ROUND_MASK | RAM_RECV_MASK | RAM_INIT_SEND_MASK;
}

impl Display for InteractionKind {
    fn fmt(&self, f: &mut Formatter<'_>) -> Result {
        write!(f, "{self:?}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_bus_allocations_do_not_overlap() {
        let kinds = [
            (InteractionKind::Byte, 5),
            (InteractionKind::ShaExtend, 10),
            (InteractionKind::ShaCompress, 11),
            (InteractionKind::Keccak, 12),
            (InteractionKind::BitVec, 16),
            (InteractionKind::Recursion, 64),
        ];
        for (index, &(kind, id)) in kinds.iter().enumerate() {
            assert_eq!(kind as u8, id);
            assert!(!kinds[..index].iter().any(|&(_, previous)| previous == id));
        }
    }
}
