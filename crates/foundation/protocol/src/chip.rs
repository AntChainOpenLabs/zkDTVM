//! Canonical identity for a proof chip and the roles consumed across machines.

use alloc::{borrow::Cow, boxed::Box, format, string::String, vec::Vec};

/// Static catalog row limit shared by ELF admission, commitment and recursive opening.
/// The Image catalog counts occupied 8-byte cells plus gaps, up to `2^29` rows.
pub const MAX_STATIC_CATALOG_ROWS: usize = 1 << 29;
/// Base-two logarithm of the maximum row count for the program dictionary.
pub const PROGRAM_DICTIONARY_LOG_CAPACITY: usize = 23;

#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RetiredVariant {}

#[cfg(feature = "serde")]
impl serde::Serialize for RetiredVariant {
    fn serialize<S: serde::Serializer>(&self, _: S) -> Result<S::Ok, S::Error> {
        match *self {}
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for RetiredVariant {
    fn deserialize<D: serde::Deserializer<'de>>(_: D) -> Result<Self, D::Error> {
        Err(serde::de::Error::custom("retired enum variant"))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum StaticChip {
    // Serialized chip identities retain their original variant ordinals.
    #[doc(hidden)]
    Reserved0(RetiredVariant),
    Blake3Compression,
    #[doc(hidden)]
    Reserved2(RetiredVariant),
    #[doc(hidden)]
    Reserved3(RetiredVariant),
    JumpdestFsm,
    PublicStatement,
    Blake3CompressHead,
    Blake3CompressTail,
    Blake3CompressRemainder,
    Blake3Merge,
    Blake3MerklePath,
    Blake3TranscriptInput,
    Blake3TranscriptState,
    Blake3Block,
    WhirLeafBase,
    WhirRosterLeafBase,
    WhirLeafExt,
    WhirRosterLeafExt,
    WhirInput,
    WhirRosterInput,
    WhirMerkle,
    WhirColumn,
    PrepProjection,
    WhirCoefficient,
    WhirBatchEq,
    WhirSource,
    WhirHartSource,
    WhirPool,
    WhirChildPrefix,
    WhirHartPool,
    WhirRound,
    WhirPrelude,
    WhirBundlePrefix,
    WhirBundlePool,
    WhirBundleRound,
    WhirBundlePrelude,
    WhirRosterSource,
    WhirRosterPool,
    WhirRosterRound,
    WhirPrefix,
    WhirGroupFold,
    WhirRosterGroupFold,
    WhirTerminal,
    WhirQuery,
    Range8,
    WhirRosterPrelude,
    Blake3Xor,
    Blake3Mask,
    Blake3Constants,
    WhirTerminalGeometry,
    BridgeTerminalGeometry,
    CircuitAffine,
    CircuitMultiply,
    CircuitScaleBase,
    CircuitBaseMul,
    CircuitBaseExtMul,
    CircuitBaseAffine,
    WhirTwiddleTable,
    PrepCatalog,
    K1Comb,
}

impl StaticChip {
    pub const fn name(self) -> &'static str {
        use StaticChip::*;
        match self {
            Blake3Compression => "Blake3Compression",
            JumpdestFsm => "JumpdestFsmPrep",
            K1Comb => "K1CombPrep",
            PublicStatement => "PublicStatement",
            Blake3CompressHead => "Blake3CompressHead",
            Blake3CompressTail => "Blake3CompressTail",
            Blake3CompressRemainder => "Blake3CompressRemainder",
            Blake3Merge => "Blake3Merge",
            Blake3MerklePath => "Blake3MerklePath",
            Blake3TranscriptInput => "Blake3TranscriptInput",
            Blake3TranscriptState => "Blake3TranscriptState",
            Blake3Block => "Blake3Block",
            WhirLeafBase => "WhirLeafBase",
            WhirRosterLeafBase => "WhirRosterLeafBase",
            WhirLeafExt => "WhirLeafExt",
            WhirRosterLeafExt => "WhirRosterLeafExt",
            WhirInput => "WhirInput",
            WhirRosterInput => "WhirRosterInput",
            WhirMerkle => "WhirMerkle",
            WhirColumn => "WhirColumn",
            PrepProjection => "PrepProjection",
            WhirCoefficient => "WhirCoefficient",
            WhirBatchEq => "WhirBatchEq",
            WhirSource => "WhirSource",
            WhirHartSource => "WhirHartSource",
            WhirPool => "WhirPool",
            WhirChildPrefix => "WhirChildPrefix",
            WhirHartPool => "WhirHartPool",
            WhirRound => "WhirRound",
            WhirPrelude => "WhirPrelude",
            WhirBundlePrefix => "WhirBundlePrefix",
            WhirBundlePool => "WhirBundlePool",
            WhirBundleRound => "WhirBundleRound",
            WhirBundlePrelude => "WhirBundlePrelude",
            WhirRosterSource => "WhirRosterSource",
            WhirRosterPool => "WhirRosterPool",
            WhirRosterRound => "WhirRosterRound",
            WhirPrefix => "WhirPrefix",
            WhirGroupFold => "WhirGroupFold",
            WhirRosterGroupFold => "WhirRosterGroupFold",
            WhirTerminal => "WhirTerminal",
            WhirQuery => "WhirQuery",
            Range8 => "Range8",
            WhirRosterPrelude => "WhirRosterPrelude",
            Blake3Xor => "Blake3Xor",
            Blake3Mask => "Blake3Mask",
            Blake3Constants => "Blake3Constants",
            WhirTerminalGeometry => "WhirTerminalGeometry",
            BridgeTerminalGeometry => "BridgeTerminalGeometry",
            CircuitAffine => "CircuitAffine",
            CircuitMultiply => "CircuitMultiply",
            CircuitScaleBase => "CircuitScaleBase",
            CircuitBaseMul => "CircuitBaseMul",
            CircuitBaseExtMul => "CircuitBaseExtMul",
            CircuitBaseAffine => "CircuitBaseAffine",
            WhirTwiddleTable => "WhirTwiddleTable",
            PrepCatalog => "PrepCatalog",
        }
    }

    pub const fn compression_index(self) -> Option<usize> {
        use StaticChip::*;
        match self {
            Blake3CompressHead => Some(0),
            Blake3CompressTail => Some(1),
            Blake3CompressRemainder => Some(2),
            _ => None,
        }
    }

    pub const fn bundle_geometry(self) -> Option<bool> {
        use StaticChip::*;
        match self {
            WhirChildPrefix | WhirHartPool | WhirRound | WhirPrelude => Some(false),
            WhirBundlePrefix | WhirBundlePool | WhirBundleRound | WhirBundlePrelude => Some(true),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BindingChip {
    Base,
    Whole,
    Transcript,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BridgeGeometry {
    Shared,
    Original,
    Bundle,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum HartChip {
    Cpu,
    CpuFull,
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
    KeccakController,
    ShaExtendController,
    ShaCompressController,
    KeccakRounds,
    ShaExtendRounds,
    ShaCompressRounds,
    RamOrigin,
    SortedRam,
    ProgramDictionary,
    ImageDictionary,
    InputCalls,
    InputPrefix,
    InputFrame,
    InputWords,
    InputBlake3Compression,
    RequestByte,
    Bitwise,
    Shift,
    Mul,
    DivRem,
    K1Recover,
    K1RecoverGroup,
    K1RecoverRound,
    RlpBranchScan,
    WideHigh,
    ByteMem,
    Blake2fHead,
    Blake2fRound,
}

impl HartChip {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cpu => "Cpu",
            Self::CpuFull => "CpuFull",
            Self::U256 => "U256Arithmetic",
            Self::Uint256 => "Uint256Arithmetic",
            Self::BnFp => "BnFpArithmetic",
            Self::BlsFp => "BlsFpArithmetic",
            Self::BnFp2AddSub => "BnFp2AddSubArithmetic",
            Self::BlsFp2AddSub => "BlsFp2AddSubArithmetic",
            Self::BnFp2Mul => "BnFp2MulArithmetic",
            Self::BlsFp2Mul => "BlsFp2MulArithmetic",
            Self::K1Add => "K1AddArithmetic",
            Self::K1Double => "K1DoubleArithmetic",
            Self::K1Recover => "K1Recover",
            Self::K1RecoverGroup => "K1RecoverGroup",
            Self::K1RecoverRound => "K1RecoverRound",
            Self::Blake2fHead => "Blake2fHead",
            Self::Blake2fRound => "Blake2fRound",
            Self::RlpBranchScan => "RlpBranchScan",
            Self::R1Add => "R1AddArithmetic",
            Self::R1Double => "R1DoubleArithmetic",
            Self::BnAdd => "BnAddArithmetic",
            Self::BnDouble => "BnDoubleArithmetic",
            Self::BlsAdd => "BlsAddArithmetic",
            Self::BlsDouble => "BlsDoubleArithmetic",
            Self::ReverseCopy32 => "ReverseCopy32Arithmetic",
            Self::Uint256MulLo => "Uint256MulLoArithmetic",
            Self::Jumpdest => "Jumpdest",
            Self::MemsetZero => "MemsetZero",
            Self::MemcpyStream => "MemcpyStream",
            Self::Swap256 => "Swap256Arithmetic",
            Self::AddSubCmp256 => "AddSubCmp256Arithmetic",
            Self::EqIsZero256 => "EqIsZero256Arithmetic",
            Self::Uint256DivRem => "Uint256DivRemArithmetic",
            Self::KeccakSponge => "KeccakSponge",
            Self::Shift256 => "Shift256Arithmetic",
            Self::Copy32 => "Copy32",
            Self::StoreU32Zext256 => "StoreU32Zext256",
            Self::ProjectedDivRem => "ProjectedDivRem",
            Self::ShortReverse => "ShortReverse",
            Self::ShortMulLo => "ShortMulLo",
            Self::ShortShift => "ShortShift",
            Self::KeccakController => "KeccakController",
            Self::ShaExtendController => "ShaExtendController",
            Self::ShaCompressController => "ShaCompressController",
            Self::KeccakRounds => "KeccakRounds",
            Self::ShaExtendRounds => "ShaExtendRounds",
            Self::ShaCompressRounds => "ShaCompressRounds",
            Self::RamOrigin => "RamOrigin",
            Self::SortedRam => "SortedRam",
            Self::ProgramDictionary => "ProgramDictionary",
            Self::ImageDictionary => "ImageDictionary",
            Self::InputCalls => "InputCalls",
            Self::InputPrefix => "InputPrefix",
            Self::InputFrame => "InputFrame",
            Self::InputWords => "InputWords",
            Self::InputBlake3Compression => "InputBlake3Compression",
            Self::RequestByte => "RequestByte",
            Self::Bitwise => "Bitwise",
            Self::WideHigh => "WideHigh",
            Self::ByteMem => "ByteMem",
            Self::Shift => "Shift",
            Self::Mul => "Mul",
            Self::DivRem => "DivRem",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ChipIdentity {
    Static(StaticChip),
    Hart(HartChip),
    Range(usize),
    Binding { kind: BindingChip, schemas: Vec<u32>, slots: u8, scope: u8 },
    Scoped(Box<ChipIdentity>),
    PrepPool(u8),
}

impl ChipIdentity {
    /// Heap storage held by this identity beyond its inline enum.
    pub fn owned_bytes(&self) -> usize {
        match self {
            Self::Binding { schemas, .. } => schemas.capacity() * core::mem::size_of::<u32>(),
            Self::Scoped(inner) => core::mem::size_of::<Self>() + inner.owned_bytes(),
            _ => 0,
        }
    }

    pub fn name(&self) -> Cow<'_, str> {
        match self {
            Self::Hart(chip) => Cow::Borrowed(chip.name()),
            Self::Static(chip) => Cow::Borrowed(chip.name()),
            Self::Binding { kind: BindingChip::Transcript, .. } => {
                Cow::Borrowed("TranscriptBinding")
            }
            other => {
                let mut label = String::new();
                other.write_label(&mut label).expect("String writer");
                Cow::Owned(label)
            }
        }
    }

    pub fn write_label(&self, out: &mut impl core::fmt::Write) -> core::fmt::Result {
        match self {
            Self::Hart(chip) => out.write_str(chip.name()),
            Self::Static(chip) => out.write_str(chip.name()),
            Self::Range(bits) => write!(out, "Range{bits}"),
            Self::Binding { kind, schemas, .. } => match kind {
                BindingChip::Base => write!(out, "BaseBinding{}", schemas[0]),
                BindingChip::Whole => write!(out, "WholeBinding{}", schemas[0]),
                BindingChip::Transcript => out.write_str("TranscriptBinding"),
            },
            Self::Scoped(chip) => {
                out.write_str("Bridge:")?;
                chip.write_label(out)
            }
            Self::PrepPool(height) => write!(out, "PrepPoolHeight{height}"),
        }
    }

    pub fn scoped_name(name: &str) -> String {
        format!("Bridge:{name}")
    }

    pub fn bridge_geometry(&self) -> Option<BridgeGeometry> {
        let Self::Scoped(chip) = self else {
            return None;
        };
        Some(match chip.as_ref() {
            Self::Static(chip) => match chip.bundle_geometry() {
                Some(true) => BridgeGeometry::Bundle,
                Some(false) => BridgeGeometry::Original,
                None => BridgeGeometry::Shared,
            },
            _ => BridgeGeometry::Shared,
        })
    }
}
