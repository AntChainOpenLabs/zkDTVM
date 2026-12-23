//! Typed numerical rows authenticate arithmetic, its authorized call and its RAM accesses.
//!
//! Constraint specification
//! An active row receives the CPU syscall and its original argument limbs.
//! Wide multiplication additionally receives the two output pointers from its microstep.
//! The retained affine differences bind the arithmetic operands to that call.
//! Pointer high limbs and per-site carries bind canonical RAM addresses.
//! Read data and both sides of a write balance with the sorted RAM ledger.
//! Each arithmetic owner checks its arithmetic result and range certificate.
//! Stream operations constrain each chunk within the selected call.
//! Padding carries zero multiplicities for the arithmetic and memory relations.

use crate::{
    bytes::air::bit_range_precompute_lc,
    precompiles::{
        direct::jumpdest as dictionary,
        fptower::{Fp2AddSubAir, Fp2MulAir, FpOpAir},
        k1_recover,
        u256x2048_mul::{U256x2048MulAir, WORDS_FIELD_ELEMENT},
        uint256::Uint256MulAir,
        weierstrass::{WeierstrassAddAir, WeierstrassDoubleAir},
    },
    ram::CellEffect,
    relations::Relation,
};
use ::curves::weierstrass::{
    bls12_381::{Bls12381 as BlsCurve, Bls12381BaseField as Bls},
    bn254::{Bn254 as BnCurve, Bn254BaseField as Bn},
    secp256k1::Secp256k1 as K1Curve,
    secp256r1::Secp256r1 as R1Curve,
};
use ::protocol::{
    bus::{BusTuple, EffectTuple, RamEffectTuple},
    chip::{ChipIdentity, HartChip, StaticChip},
};
use abi::memory_precompile::MEMORY_STREAM_WRITE_SITE;
use core::{
    borrow::{Borrow, BorrowMut},
    mem::size_of,
};
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field};
use p3_matrix::dense::RowMajorMatrix;
use prover_core::{
    engine::{
        raw::HostTrace,
        trace::{CompressedMatrix, PaddingRow},
    },
    ir::air::{AirSchema, NativeAir, NativeAirBuilder},
    KoalaBear as F,
};
use rv64::{
    byte::{ByteCounts, ByteRecord},
    native_record::WriteKind,
    precompile_layout::InPlace,
    syscalls::SyscallCode,
};
use std::{collections::BTreeMap, sync::OnceLock};

const U256_SHORT_WORDS: usize = WORDS_FIELD_ELEMENT;
const U256_LONG_WORDS: usize = 8 * WORDS_FIELD_ELEMENT;
pub const U256_SITES: usize = 2 * (U256_SHORT_WORDS + U256_LONG_WORDS);
const _: () = assert!(U256_SITES <= rv64::native_record::RAM_SITE_LIMIT);
// The padded lookup inventory covers the kernel, its export, and the fixed Byte
// dictionary. At height 21 the combined inventory exceeds the base-field order.
pub const U256_MAX_HEIGHT: usize = 20;

macro_rules! numerical_air {
    ($kind:expr, $air:ident => $body:expr) => {
        match $kind {
            Kind::U256 => {
                let $air = U256x2048MulAir::default();
                $body
            }
            Kind::Uint256 => {
                let $air = Uint256MulAir::default();
                $body
            }
            Kind::BnFp => {
                let $air = FpOpAir::<Bn>::new();
                $body
            }
            Kind::BlsFp => {
                let $air = FpOpAir::<Bls>::new();
                $body
            }
            Kind::BnFp2AddSub => {
                let $air = Fp2AddSubAir::<Bn>::new();
                $body
            }
            Kind::BlsFp2AddSub => {
                let $air = Fp2AddSubAir::<Bls>::new();
                $body
            }
            Kind::BnFp2Mul => {
                let $air = Fp2MulAir::<Bn>::new();
                $body
            }
            Kind::BlsFp2Mul => {
                let $air = Fp2MulAir::<Bls>::new();
                $body
            }
            Kind::K1Add => {
                let $air = WeierstrassAddAir::<K1Curve>::new();
                $body
            }
            Kind::K1Double => {
                let $air = WeierstrassDoubleAir::<K1Curve>::new();
                $body
            }
            Kind::R1Add => {
                let $air = WeierstrassAddAir::<R1Curve>::new();
                $body
            }
            Kind::R1Double => {
                let $air = WeierstrassDoubleAir::<R1Curve>::new();
                $body
            }
            Kind::BnAdd => {
                let $air = WeierstrassAddAir::<BnCurve>::new();
                $body
            }
            Kind::BnDouble => {
                let $air = WeierstrassDoubleAir::<BnCurve>::new();
                $body
            }
            Kind::BlsAdd => {
                let $air = WeierstrassAddAir::<BlsCurve>::new();
                $body
            }
            Kind::BlsDouble => {
                let $air = WeierstrassDoubleAir::<BlsCurve>::new();
                $body
            }
            _ => unreachable!("non-compact numerical evaluator"),
        }
    };
}

macro_rules! adjacent_columns {
    ($row:ty, $($i:expr),+ $(,)?) => {
        &[
            AdjacentRelation {
                outgoing: &[(offset_of!($row, more), 1)],
                incoming: &[(0, 1), (offset_of!($row, first), -1)],
                incoming_constant: 0,
                terminal_zero: true,
            },
            $(AdjacentRelation {
                outgoing: &[(offset_of!($row, outgoing) + $i, 1)],
                incoming: &[(offset_of!($row, incoming) + $i, 1)],
                incoming_constant: 0,
                terminal_zero: true,
            }),+
        ]
    };
}

pub mod blake2f;
pub mod fixed;
pub mod jumpdest;
pub mod keccak_controller;
mod mul_lo;
#[path = "numeric/rlp_branch.rs"]
pub mod rlp;
mod shift_div;
pub(crate) mod span;
#[path = "numeric/keccak_sponge.rs"]
pub mod sponge;
pub mod standard;
mod stream;
#[path = "numeric/zero_fill.rs"]
mod zero;

include!("numeric/writer.rs");

/// Each variant selects one actual numerical evaluator and one RAM recipe.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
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
}

#[derive(Clone, Copy, Debug)]
pub struct Site {
    pub phase: u32,
    pub pointer: usize,
    pub word: usize,
    pub write_kind: WriteKind,
}

struct Layout {
    segments: Vec<standard::Segment>,
    evaluator_sites: Vec<usize>,
}

impl Layout {
    fn new(sites: Vec<Site>, evaluator_sites: Vec<usize>) -> Self {
        assert_eq!(sites.len(), evaluator_sites.len());
        let segments = standard::Segment::from_sites(&sites);
        Self { evaluator_sites, segments }
    }
}

impl Kind {
    pub fn uses_standard_layout(self) -> bool {
        !self.is_fixed_256() && !self.is_stream()
    }

    pub fn is_stream(self) -> bool {
        matches!(
            self,
            Self::Copy32
                | Self::StoreU32Zext256
                | Self::MemsetZero
                | Self::MemcpyStream
                | Self::KeccakSponge
                | Self::Jumpdest
                | Self::ProjectedDivRem
                | Self::ShortReverse
                | Self::ShortMulLo
                | Self::ShortShift
                | Self::K1Recover
                | Self::RlpBranchScan
                | Self::Blake2f
        )
    }

    pub fn is_fixed_256(self) -> bool {
        matches!(
            self,
            Self::ReverseCopy32
                | Self::Uint256MulLo
                | Self::Swap256
                | Self::AddSubCmp256
                | Self::EqIsZero256
                | Self::Uint256DivRem
                | Self::Shift256
        )
    }

    fn check_ram_before_bytes(self) -> bool {
        // These AIRs constrain their own operand limbs before emitting RAM claims.
        !matches!(self, Self::BnFp2Mul | Self::BlsFp2Mul | Self::BnFp2AddSub | Self::BlsFp2AddSub)
    }

    fn single_argument(self) -> bool {
        matches!(self, Self::K1Double | Self::R1Double | Self::BnDouble | Self::BlsDouble)
    }

    pub fn of_event_code(code: u32) -> Option<Self> {
        use SyscallCode::*;
        Some(match SyscallCode::from_u32(code) {
            U256XU2048_MUL => Self::U256,
            UINT256_MUL => Self::Uint256,
            BN254_FP_ADD | BN254_FP_SUB | BN254_FP_MUL => Self::BnFp,
            BLS12381_FP_ADD | BLS12381_FP_SUB | BLS12381_FP_MUL => Self::BlsFp,
            BN254_FP2_ADD | BN254_FP2_SUB => Self::BnFp2AddSub,
            BLS12381_FP2_ADD | BLS12381_FP2_SUB => Self::BlsFp2AddSub,
            BN254_FP2_MUL => Self::BnFp2Mul,
            BLS12381_FP2_MUL => Self::BlsFp2Mul,
            SECP256K1_ADD => Self::K1Add,
            SECP256K1_DOUBLE => Self::K1Double,
            SECP256K1_RECOVER => Self::K1Recover,
            RLP_BRANCH_SCAN => Self::RlpBranchScan,
            BLAKE2B_ROUNDS => Self::Blake2f,
            SECP256R1_ADD => Self::R1Add,
            SECP256R1_DOUBLE => Self::R1Double,
            BN254_ADD => Self::BnAdd,
            BN254_DOUBLE => Self::BnDouble,
            BLS12381_ADD => Self::BlsAdd,
            BLS12381_DOUBLE => Self::BlsDouble,
            REVERSE_COPY32 => Self::ReverseCopy32,
            UINT256_MUL_LO => Self::Uint256MulLo,
            JUMPDEST_SCAN => Self::Jumpdest,
            MEMSET_ZERO => Self::MemsetZero,
            MEMCPY_STREAM_IMM => Self::MemcpyStream,
            STORE_U32_ZEXT256 => Self::StoreU32Zext256,
            UINT256_SWAP => Self::Swap256,
            UINT256_ADD | UINT256_REVERSE_SUB | UINT256_LT | UINT256_GT | UINT256_SLT
            | UINT256_SGT => Self::AddSubCmp256,
            UINT256_EQ | UINT256_IS_ZERO => Self::EqIsZero256,
            UINT256_DIVREM | UINT256_ADDMOD => Self::Uint256DivRem,
            KECCAK256_SHORT | KECCAK256_INIT | KECCAK256_MID | KECCAK256_FINAL => {
                Self::KeccakSponge
            }
            UINT256_SHL | UINT256_SHR | UINT256_SAR | UINT256_SHL_IMM | UINT256_SHR_IMM => {
                Self::Shift256
            }
            _ => return None,
        })
    }
    pub const ALL: [Self; 36] = [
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
    fn raw_width(self) -> usize {
        numerical_air!(self, air => BaseAir::<F>::width(&air))
    }
    pub fn hart_chip(self) -> HartChip {
        match self {
            Self::U256 => HartChip::U256,
            Self::Uint256 => HartChip::Uint256,
            Self::BnFp => HartChip::BnFp,
            Self::BlsFp => HartChip::BlsFp,
            Self::BnFp2AddSub => HartChip::BnFp2AddSub,
            Self::BlsFp2AddSub => HartChip::BlsFp2AddSub,
            Self::BnFp2Mul => HartChip::BnFp2Mul,
            Self::BlsFp2Mul => HartChip::BlsFp2Mul,
            Self::K1Add => HartChip::K1Add,
            Self::K1Double => HartChip::K1Double,
            Self::R1Add => HartChip::R1Add,
            Self::R1Double => HartChip::R1Double,
            Self::BnAdd => HartChip::BnAdd,
            Self::BnDouble => HartChip::BnDouble,
            Self::BlsAdd => HartChip::BlsAdd,
            Self::BlsDouble => HartChip::BlsDouble,
            Self::ReverseCopy32 => HartChip::ReverseCopy32,
            Self::Uint256MulLo => HartChip::Uint256MulLo,
            Self::Jumpdest => HartChip::Jumpdest,
            Self::MemsetZero => HartChip::MemsetZero,
            Self::MemcpyStream => HartChip::MemcpyStream,
            Self::Swap256 => HartChip::Swap256,
            Self::AddSubCmp256 => HartChip::AddSubCmp256,
            Self::EqIsZero256 => HartChip::EqIsZero256,
            Self::Uint256DivRem => HartChip::Uint256DivRem,
            Self::KeccakSponge => HartChip::KeccakSponge,
            Self::Shift256 => HartChip::Shift256,
            Self::Copy32 => HartChip::Copy32,
            Self::StoreU32Zext256 => HartChip::StoreU32Zext256,
            Self::ProjectedDivRem => HartChip::ProjectedDivRem,
            Self::ShortReverse => HartChip::ShortReverse,
            Self::ShortMulLo => HartChip::ShortMulLo,
            Self::ShortShift => HartChip::ShortShift,
            Self::K1Recover => HartChip::K1Recover,
            Self::RlpBranchScan => HartChip::RlpBranchScan,
            Self::Blake2f => HartChip::Blake2fHead,
        }
    }
    pub fn source_name(self) -> String {
        self.hart_chip().name().into()
    }

    fn operands(self, words: &[u32]) -> InPlace<'_> {
        let before = match self {
            Self::Uint256 | Self::BnFp => 8,
            Self::BlsFp => 12,
            Self::BnFp2AddSub
            | Self::BnFp2Mul
            | Self::K1Add
            | Self::K1Double
            | Self::R1Add
            | Self::R1Double
            | Self::BnAdd
            | Self::BnDouble => 16,
            Self::BlsFp2AddSub | Self::BlsFp2Mul | Self::BlsAdd | Self::BlsDouble => 24,
            _ => unreachable!("in-place numerical call"),
        };
        InPlace::new(words, before)
    }

    fn layout(self) -> &'static Layout {
        static LAYOUTS: OnceLock<BTreeMap<Kind, Layout>> = OnceLock::new();
        &LAYOUTS.get_or_init(|| {
            Self::ALL
                .into_iter()
                .filter(|kind| kind.uses_standard_layout())
                .map(|kind| {
                    let mut sites = Vec::new();
                    let mut append = |count, pointer, word, write| {
                        for i in 0..count {
                            let write_kind = if kind == Self::U256 && write {
                                WriteKind::FullOverwrite
                            } else {
                                WriteKind::from_write(write)
                            };
                            let phase = u32::from(write && !kind.single_argument());
                            sites.push(Site { pointer, word: word + i, write_kind, phase });
                        }
                    };
                    match kind {
                        Self::U256 => {
                            for (count, pointer, write) in [
                                (U256_SHORT_WORDS, 0, false),
                                (U256_LONG_WORDS, 1, false),
                                (U256_LONG_WORDS, 2, true),
                                (U256_SHORT_WORDS, 3, true),
                            ] {
                                append(count, pointer, 0, write);
                            }
                        }
                        Self::Uint256 => {
                            append(8, 1, 0, false);
                            append(8, 1, 8, false);
                            append(8, 0, 0, true);
                        }
                        Self::K1Add => {
                            append(16, 1, 0, false);
                            append(16, 0, 0, true);
                        }
                        Self::K1Double => append(16, 0, 0, true),
                        Self::R1Add => {
                            append(16, 1, 0, false);
                            append(16, 0, 0, true);
                        }
                        Self::R1Double => append(16, 0, 0, true),
                        Self::BnAdd => {
                            append(16, 1, 0, false);
                            append(16, 0, 0, true);
                        }
                        Self::BnDouble => append(16, 0, 0, true),
                        Self::BlsAdd => {
                            append(24, 1, 0, false);
                            append(24, 0, 0, true);
                        }
                        Self::BlsDouble => append(24, 0, 0, true),
                        _ => {
                            let words = match kind {
                                Self::BnFp => 8,
                                Self::BlsFp => 12,
                                Self::BnFp2AddSub | Self::BnFp2Mul => 16,
                                Self::BlsFp2AddSub | Self::BlsFp2Mul => 24,
                                _ => unreachable!(),
                            };
                            append(words, 1, 0, false);
                            append(words, 0, 0, true);
                        }
                    }
                    let evaluator_sites = if kind == Self::Uint256 {
                        (16..24).chain(0..16).collect()
                    } else {
                        (0..sites.len()).collect()
                    };
                    (kind, Layout::new(sites, evaluator_sites))
                })
                .collect()
        })[&self]
    }
    fn populate(
        self,
        row: &mut [F],
        code: SyscallCode,
        words: &[u32],
        bytes: &mut impl rv64::byte::ByteRecord,
    ) -> Result<(), &'static str> {
        if self == Self::U256 {
            U256x2048MulAir::populate_numeric_call(row.borrow_mut(), words, bytes);
            return Ok(());
        }
        let values = self.operands(words);
        match self {
            Self::Uint256 => Uint256MulAir::populate_call(row, values, bytes)?,
            Self::BnFp => FpOpAir::<Bn>::populate(row, values, code.field_operation(), bytes),
            Self::BlsFp => FpOpAir::<Bls>::populate(row, values, code.field_operation(), bytes),
            Self::BnFp2AddSub => {
                Fp2AddSubAir::<Bn>::populate_call(row, values, code.field_operation(), bytes)
            }
            Self::BlsFp2AddSub => {
                Fp2AddSubAir::<Bls>::populate_call(row, values, code.field_operation(), bytes)
            }
            Self::BnFp2Mul => Fp2MulAir::<Bn>::populate_call::<F>(values, row.borrow_mut(), bytes),
            Self::BlsFp2Mul => {
                Fp2MulAir::<Bls>::populate_call::<F>(values, row.borrow_mut(), bytes)
            }
            Self::K1Add => {
                WeierstrassAddAir::<K1Curve>::populate_row::<F>(values, row.borrow_mut(), bytes)
            }
            Self::R1Add => {
                WeierstrassAddAir::<R1Curve>::populate_row::<F>(values, row.borrow_mut(), bytes)
            }
            Self::BnAdd => {
                WeierstrassAddAir::<BnCurve>::populate_row::<F>(values, row.borrow_mut(), bytes)
            }
            Self::BlsAdd => {
                WeierstrassAddAir::<BlsCurve>::populate_row::<F>(values, row.borrow_mut(), bytes)
            }
            Self::K1Double => {
                WeierstrassDoubleAir::<K1Curve>::populate_row::<F>(values, row.borrow_mut(), bytes)
            }
            Self::R1Double => {
                WeierstrassDoubleAir::<R1Curve>::populate_row::<F>(values, row.borrow_mut(), bytes)
            }
            Self::BnDouble => {
                WeierstrassDoubleAir::<BnCurve>::populate_row::<F>(values, row.borrow_mut(), bytes)
            }
            Self::BlsDouble => {
                WeierstrassDoubleAir::<BlsCurve>::populate_row::<F>(values, row.borrow_mut(), bytes)
            }
            _ => unreachable!("numerical RAM layout"),
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub struct Kernel(pub Kind);
impl BaseAir<F> for Kernel {
    fn width(&self) -> usize {
        width(self.0)
    }
}

impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for Kernel {
    fn width(&self) -> usize {
        BaseAir::<F>::width(self)
    }

    fn required_max_beta_power(&self) -> usize {
        match self.0 {
            Kind::K1Recover => 72,
            Kind::Blake2f => blake2f::KEY_WIDTH + 3,
            Kind::KeccakSponge => 34,
            kind if kind.uses_standard_layout() => {
                numerical_air!(kind, air => air.required_max_beta_power()).max(18)
            }
            _ => 18,
        }
    }

    fn build(&self, b: &mut AB) {
        build(b, self.0);
    }
}

/// Permutation reuse and session order are independent of the guest RAM effects.
#[derive(Clone, Copy, Default)]
pub struct SpongeLink {
    pub previous: Option<u32>,
    pub feeds_next: bool,
    /// Destination and step of the preceding closed session in address order.
    pub closed: (u64, u32),
    pub has_successor: bool,
}

pub type SpongeLinks = std::collections::HashMap<u32, SpongeLink>;
#[derive(Clone)]
pub enum NumericAir {
    Kernel(Kernel),
    JumpdestDictionary,
    K1Group,
    K1Round,
    K1Dictionary,
    Blake2fRound,
}

impl NumericAir {
    pub fn all(kind: Kind) -> Vec<Self> {
        let mut airs = vec![Self::Kernel(Kernel(kind))];
        match kind {
            Kind::Jumpdest => airs.push(Self::JumpdestDictionary),
            Kind::K1Recover => airs.extend([Self::K1Group, Self::K1Round, Self::K1Dictionary]),
            Kind::Blake2f => airs.push(Self::Blake2fRound),
            _ => {}
        }
        airs
    }

    pub fn source_profile(&self) -> super::SourceProfile {
        super::SourceProfile {
            mandatory: true,
            maximum_height: self.max_trace_log_height(),
            exact_height: match self {
                Self::JumpdestDictionary => Some(dictionary::DICTIONARY_LOG_HEIGHT),
                Self::K1Dictionary => Some(k1_recover::DICTIONARY_LOG_HEIGHT),
                _ => None,
            },
        }
    }
}

impl BaseAir<F> for NumericAir {
    fn width(&self) -> usize {
        match self {
            Self::Kernel(k) => BaseAir::<F>::width(k),
            Self::JumpdestDictionary | Self::K1Dictionary => 1,
            Self::K1Group => k1_recover::GROUP_WIDTH,
            Self::K1Round => k1_recover::FUSED_WIDTH,
            Self::Blake2fRound => blake2f::ROUND_WIDTH,
        }
    }
}

impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for NumericAir {
    fn width(&self) -> usize {
        BaseAir::<F>::width(self)
    }
    fn required_max_beta_power(&self) -> usize {
        match self {
            Self::Kernel(k) => NativeAir::<AB>::required_max_beta_power(k),
            Self::JumpdestDictionary => 7,
            Self::K1Group | Self::K1Round => 72,
            Self::K1Dictionary => ::protocol::k1_comb::WIDTH + 3,
            Self::Blake2fRound => blake2f::KEY_WIDTH + 3,
        }
    }
    fn build(&self, b: &mut AB) {
        match self {
            Self::Kernel(kernel) => kernel.build(b),
            Self::K1Group => k1_recover::build_group(b),
            Self::K1Round => k1_recover::build_fused(b),
            Self::K1Dictionary => k1_recover::build_dictionary(b),
            Self::Blake2fRound => blake2f::build_round(b),
            Self::JumpdestDictionary => {
                let frequency = b.main()[0].clone();
                dictionary::dictionary_precompute(b);
                b.recv(frequency);
            }
        }
    }
}

impl AirSchema<F> for NumericAir {
    fn native_lookup_keys(&self) -> bool {
        true
    }

    fn identity(&self) -> ChipIdentity {
        match self {
            Self::Kernel(Kernel(kind)) => ChipIdentity::Hart(kind.hart_chip()),
            Self::JumpdestDictionary => ChipIdentity::Static(StaticChip::JumpdestFsm),
            Self::K1Group => ChipIdentity::Hart(HartChip::K1RecoverGroup),
            Self::K1Round => ChipIdentity::Hart(HartChip::K1RecoverRound),
            Self::K1Dictionary => ChipIdentity::Static(StaticChip::K1Comb),
            Self::Blake2fRound => ChipIdentity::Hart(HartChip::Blake2fRound),
        }
    }
    fn max_trace_log_height(&self) -> usize {
        match self {
            Self::Kernel(Kernel(Kind::U256)) => U256_MAX_HEIGHT,
            // Split packed copies at call boundaries before padding a wide source.
            Self::Kernel(Kernel(Kind::MemcpyStream | Kind::Copy32 | Kind::StoreU32Zext256)) => 19,
            Self::Kernel(Kernel(Kind::KeccakSponge)) => 19,
            Self::Kernel(Kernel(Kind::RlpBranchScan)) => 19,
            Self::Kernel(Kernel(
                Kind::ProjectedDivRem | Kind::ShortReverse | Kind::ShortMulLo | Kind::ShortShift,
            )) => 19,
            Self::JumpdestDictionary => dictionary::DICTIONARY_LOG_HEIGHT,
            Self::Kernel(Kernel(Kind::K1Recover)) => k1_recover::HEAD_LOG_HEIGHT,
            Self::K1Group => k1_recover::GROUP_LOG_HEIGHT,
            Self::K1Round => k1_recover::FUSED_LOG_HEIGHT,
            Self::K1Dictionary => k1_recover::DICTIONARY_LOG_HEIGHT,
            Self::Kernel(Kernel(Kind::Blake2f)) => blake2f::HEAD_LOG_HEIGHT,
            Self::Blake2fRound => blake2f::ROUND_LOG_HEIGHT,
            _ => 23,
        }
    }
    fn preprocessed_width(&self) -> usize {
        match self {
            Self::JumpdestDictionary => 4,
            Self::K1Dictionary => ::protocol::k1_comb::WIDTH,
            _ => 0,
        }
    }
}

fn main_row<T: Clone>(cols: &[T], width: usize) -> Vec<T> {
    assert_eq!(cols.len(), width, "numeric column binding");
    cols.to_vec()
}

fn constant<AB: NativeAirBuilder>(n: u32) -> AB::VarMaybeExt {
    AB::VarMaybeExt::from(AB::F::from_canonical_u32(n))
}

fn register<AB: NativeAirBuilder>([lo, mid, hi]: [AB::VarMaybeExt; 3]) -> [AB::VarMaybeExt; 4] {
    [lo, mid, hi, AB::zero_maybe()]
}

pub(crate) fn receive<AB: NativeAirBuilder>(
    b: &mut AB,
    step: [AB::VarMaybeExt; 2],
    code: SyscallCode,
    imm: AB::VarMaybeExt,
    dst: [AB::VarMaybeExt; 4],
    src: [AB::VarMaybeExt; 4],
    active: AB::VarMaybeExt,
) {
    let selector = constant::<AB>(code as u32);
    let after = [selector.clone(), imm, AB::zero_maybe(), AB::zero_maybe()];
    let effect = EffectTuple::rv64(step, selector, dst, src, after);
    b.request_lookup(constant::<AB>(Relation::NumericCall as u32), effect.fields(), active, false);
}

pub(crate) fn send_cell<AB: NativeAirBuilder>(
    b: &mut AB,
    step: [AB::VarMaybeExt; 2],
    site: AB::VarMaybeExt,
    address: [AB::VarMaybeExt; 3],
    kind: WriteKind,
    before: [AB::VarMaybeExt; 4],
    after: [AB::VarMaybeExt; 4],
    active: AB::VarMaybeExt,
) {
    let operation = constant::<AB>(kind as u32);
    let effect = RamEffectTuple { step, site, address, operation, before, after };
    b.request_lookup(constant::<AB>(Relation::RamEffect as u32), effect.fields(), active, true);
}

fn width(kind: Kind) -> usize {
    match kind {
        Kind::Blake2f => blake2f::HEAD_WIDTH,
        Kind::K1Recover => k1_recover::HEAD_WIDTH,
        Kind::KeccakSponge => sponge::WIDTH,
        Kind::Jumpdest => jumpdest::WIDTH,
        Kind::RlpBranchScan => rlp::WIDTH,
        Kind::MemcpyStream => stream::STREAM_WIDTH,
        Kind::MemsetZero => zero::WIDTH,
        Kind::ReverseCopy32 => stream::reverse::WIDTH,
        Kind::ShortReverse => stream::short::WIDTH,
        Kind::Copy32 => COPY_WIDTH,
        Kind::Swap256 => size_of::<SwapRow<u8>>(),
        Kind::StoreU32Zext256 => size_of::<StoreRow<u8>>(),
        k if k.uses_standard_layout() => standard::width(k),
        k => fixed::width(k).expect("missing fixed RV64 profile"),
    }
}

fn build<AB: NativeAirBuilder<F = F>>(b: &mut AB, kind: Kind) {
    match kind {
        Kind::Blake2f => blake2f::build_head(b),
        Kind::K1Recover => k1_recover::build_head(b),
        Kind::KeccakSponge => sponge::build(b),
        Kind::Jumpdest => jumpdest::build(b),
        Kind::RlpBranchScan => rlp::build(b),
        Kind::MemcpyStream => stream::build(b),
        Kind::MemsetZero => zero::build(b),
        Kind::ReverseCopy32 => stream::reverse::build(b),
        Kind::ShortReverse => stream::short::build(b),
        Kind::Copy32 => build_copy(b),
        Kind::Swap256 => build_swap(b),
        Kind::StoreU32Zext256 => build_store(b),
        k if k.uses_standard_layout() => standard::build(b, k),
        k => fixed::build(b, k),
    }
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct CopyRow<T> {
    active: T,
    step: [T; 2],
    src: span::Address<T, 3>,
    dst: span::Address<T, 3>,
    cells: [[T; 4]; 4],
}

const COPY_WIDTH: usize = size_of::<CopyRow<u8>>();

fn build_copy<AB: NativeAirBuilder>(b: &mut AB) {
    let main = b.main().to_vec();
    let row: &CopyRow<_> = main.as_slice().borrow();
    let active = row.active.clone();
    span::boolean(b, active.clone());
    receive(
        b,
        row.step.clone(),
        SyscallCode::MEMCPY_STREAM_IMM,
        constant::<AB>(31),
        register::<AB>(row.dst.cell::<AB>(0)),
        register::<AB>(row.src.cell::<AB>(0)),
        active.clone(),
    );
    for addr in [&row.src, &row.dst] {
        addr.eval(b, active.clone());
    }
    for (i, cell) in row.cells.iter().enumerate() {
        send_cell(
            b,
            row.step.clone(),
            constant::<AB>(i as u32),
            row.src.cell::<AB>(i),
            WriteKind::Read,
            cell.clone(),
            cell.clone(),
            active.clone(),
        );
        send_cell(
            b,
            row.step.clone(),
            constant::<AB>((MEMORY_STREAM_WRITE_SITE + i) as u32),
            row.dst.cell::<AB>(i),
            WriteKind::FullOverwrite,
            core::array::from_fn(|_| AB::zero_maybe()),
            cell.clone(),
            active.clone(),
        );
    }
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct BlockAddress<T> {
    block_lo: T,
    upper: [T; 2],
}

impl<T: AbstractField> BlockAddress<T> {
    fn cell<AB: NativeAirBuilder<VarMaybeExt = T>>(&self, i: usize) -> [T; 3] {
        [
            constant::<AB>(32) * self.block_lo.clone() + constant::<AB>((8 * i) as u32),
            self.upper[0].clone(),
            self.upper[1].clone(),
        ]
    }
    fn eval<AB: NativeAirBuilder<VarMaybeExt = T>>(&self, b: &mut AB, active: T) {
        bit_range_precompute_lc(b, self.block_lo.clone(), constant::<AB>(11));
        b.send(active);
    }
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct SwapRow<T> {
    active: T,
    step: [T; 2],
    dst: BlockAddress<T>,
    src: BlockAddress<T>,
    different: [T; 3],
    left: [[T; 4]; 4],
    right: [[T; 4]; 4],
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct StoreRow<T> {
    active: T,
    step: [T; 2],
    dst: BlockAddress<T>,
    value: [T; 2],
}

fn build_store<AB: NativeAirBuilder>(b: &mut AB) {
    let main = b.main().to_vec();
    let r: &StoreRow<_> = main.as_slice().borrow();
    let active = r.active.clone();
    span::boolean(b, active.clone());
    r.dst.eval(b, active.clone());
    // Only a zero-extended u32 is a valid raw argument. Both high limbs
    // participate in the CPU message as constants.
    let word = [r.value[0].clone(), r.value[1].clone(), AB::zero_maybe(), AB::zero_maybe()];
    receive(
        b,
        r.step.clone(),
        SyscallCode::STORE_U32_ZEXT256,
        AB::zero_maybe(),
        register::<AB>(r.dst.cell::<AB>(0)),
        word.clone(),
        active.clone(),
    );
    for i in 0..4 {
        let zero = core::array::from_fn(|_| AB::zero_maybe());
        let after = if i == 0 { word.clone() } else { zero.clone() };
        send_cell(
            b,
            r.step.clone(),
            constant::<AB>(i as u32),
            r.dst.cell::<AB>(i),
            WriteKind::FullOverwrite,
            zero,
            after,
            active.clone(),
        );
    }
}

fn build_swap<AB: NativeAirBuilder>(b: &mut AB) {
    let main = b.main().to_vec();
    let r: &SwapRow<_> = main.as_slice().borrow();
    let active = r.active.clone();
    span::boolean(b, active.clone());
    for addr in [&r.dst, &r.src] {
        addr.eval(b, active.clone());
    }
    let dst = r.dst.cell::<AB>(0);
    let src = r.src.cell::<AB>(0);
    let diff = dst
        .iter()
        .zip(&src)
        .zip(&r.different)
        .map(|((d, s), x)| (d.clone() - s.clone()) * x.clone())
        .sum::<AB::VarMaybeExt>();
    b.assert_eq(diff, active.clone());
    receive(
        b,
        r.step.clone(),
        SyscallCode::UINT256_SWAP,
        AB::zero_maybe(),
        register::<AB>(dst),
        register::<AB>(src),
        active.clone(),
    );
    for i in 0..4 {
        send_cell(
            b,
            r.step.clone(),
            constant::<AB>(i as u32),
            r.src.cell::<AB>(i),
            WriteKind::SubWrite,
            r.right[i].clone(),
            r.left[i].clone(),
            active.clone(),
        );
        send_cell(
            b,
            r.step.clone(),
            constant::<AB>((8 + i) as u32),
            r.dst.cell::<AB>(i),
            WriteKind::SubWrite,
            r.left[i].clone(),
            r.right[i].clone(),
            active.clone(),
        );
    }
}
