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

use crate::precompiles::{
    direct::{
        fixed256::{self, projected_divrem, short_mul, short_reverse, short_shift, Fixed256},
        jumpdest, keccak_sponge, memory_stream,
        memory_stream::{aligned_slot::SlotOp, zero_fill},
    },
    k1_recover,
    ram::RamBindings,
    rlp_branch,
    u256x2048_mul::{U256x2048MulAir, WORDS_FIELD_ELEMENT},
};
use ::protocol::chip::{ChipIdentity, HartChip, StaticChip};
use core::borrow::BorrowMut;
use p3_air::BaseAir;
use p3_field::{AbstractField, PrimeField32};
use p3_matrix::{dense::RowMajorMatrix, Matrix};
use p3_maybe_rayon::prelude::*;
use prover_core::KoalaBear as F;
use prover_core::{
    engine::trace::{CompressedMatrix, PaddingRow},
    ir::air::{AirSchema, NativeAir, NativeAirBuilder, RowColumn},
};
use rv32::{
    byte::ByteRecord,
    native_record::WriteKind,
    precompile_layout::{CallHeader, CallRef},
    syscalls::SyscallCode,
};
use std::sync::OnceLock;

const U256_SHORT_WORDS: usize = WORDS_FIELD_ELEMENT;
const U256_LONG_WORDS: usize = 8 * WORDS_FIELD_ELEMENT;
pub const U256_SITES: usize = 2 * (U256_SHORT_WORDS + U256_LONG_WORDS);
const _: () = assert!(U256_SITES <= rv32::native_record::RAM_SITE_LIMIT);
// The padded lookup inventory covers the kernel, its export, and the fixed Byte
// dictionary. At height 21 the combined inventory exceeds the base-field order.
pub const U256_MAX_HEIGHT: usize = 20;

fn c<AB: NativeAirBuilder>(n: u32) -> AB::VarMaybeExt {
    AB::VarMaybeExt::from(AB::F::from_canonical_u32(n))
}
fn combine_u16<AB: NativeAirBuilder>(lo: AB::VarMaybeExt, hi: AB::VarMaybeExt) -> AB::VarMaybeExt {
    lo + c::<AB>(65536) * hi
}
fn limbs_f(v: u32) -> [F; 2] {
    [F::from_canonical_u16(v as u16), F::from_canonical_u16((v >> 16) as u16)]
}
use crate::precompiles::{
    fptower::{Fp2AddSubAir, Fp2MulAir, FpOpAir},
    uint256::Uint256MulAir,
};
use curves::weierstrass::{bls12_381::Bls12381BaseField as Bls, bn254::Bn254BaseField as Bn};
use std::collections::BTreeMap;

use crate::precompiles::weierstrass::{WeierstrassAddAir, WeierstrassDoubleAir};
use curves::weierstrass::{
    bls12_381::Bls12381 as BlsCurve, bn254::Bn254 as BnCurve, secp256k1::Secp256k1 as K1Curve,
    secp256r1::Secp256r1 as R1Curve,
};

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
}
#[derive(Clone, Copy, Debug)]
pub struct Site {
    pub pointer: usize,
    pub word: usize,
    pub write_kind: WriteKind,
}
struct Layout {
    sites: Vec<Site>,
    writes: Vec<WriteKind>,
    evaluator_sites: Vec<usize>,
}
impl Layout {
    fn new(sites: Vec<Site>, evaluator_sites: Vec<usize>) -> Self {
        let writes = sites.iter().map(|s| s.write_kind).collect();
        Self { sites, writes, evaluator_sites }
    }
}

impl Kind {
    pub fn uses_standard_layout(self) -> bool {
        !self.is_fixed_256() && !self.is_stream()
    }

    pub fn is_stream(self) -> bool {
        self.slot_op().is_some()
            || matches!(
                self,
                Self::MemsetZero
                    | Self::MemcpyStream
                    | Self::KeccakSponge
                    | Self::Jumpdest
                    | Self::ProjectedDivRem
                    | Self::ShortReverse
                    | Self::ShortMulLo
                    | Self::ShortShift
                    | Self::K1Recover
                    | Self::RlpBranchScan
            )
    }

    fn slot_op(self) -> Option<SlotOp> {
        match self {
            Self::Copy32 => Some(SlotOp::Copy),
            Self::StoreU32Zext256 => Some(SlotOp::Store),
            _ => None,
        }
    }

    fn specialized_width(self) -> Option<usize> {
        match self {
            Self::RlpBranchScan => Some(rlp_branch::WIDTH),
            Self::ShortShift => Some(short_shift::WIDTH),
            Self::K1Recover => Some(k1_recover::HEAD_WIDTH),
            Self::ShortMulLo => Some(short_mul::WIDTH),
            Self::ShortReverse => Some(short_reverse::WIDTH),
            Self::ProjectedDivRem => Some(projected_divrem::WIDTH),
            _ => self.slot_op().map(SlotOp::width),
        }
    }

    pub fn of_event(event: &Event) -> Option<Self> {
        if let Some(op) = abi::syscalls::Shift256::from_code(event.code as u32) {
            if short_shift::eligible(op, event) {
                return Some(Self::ShortShift);
            }
        }
        if event.code == SyscallCode::UINT256_MUL_LO && short_mul::operands(event).is_some() {
            return Some(Self::ShortMulLo);
        }
        if event.code == SyscallCode::UINT256_DIVREM && event.imm16 != 0 {
            return Some(Self::ProjectedDivRem);
        }
        if event.code == SyscallCode::REVERSE_COPY32 && event.imm16 != 0 {
            return Some(Self::ShortReverse);
        }
        if event.code == SyscallCode::MEMCPY_STREAM_IMM
            && abi::memory_precompile::is_aligned_copy32(event.arg0, event.arg1, event.imm16)
        {
            return Some(Self::Copy32);
        }
        Self::of_event_code(event.code as u32)
    }

    pub fn packed_host_rows(
        self,
        chunks: &[CallBatch<'_>],
        owner: Option<&std::sync::Arc<prover_core::engine::working_set::Lease>>,
    ) -> Result<
        (Vec<(String, prover_core::engine::raw::HostTrace)>, rv32::byte::ByteCounts),
        &'static str,
    > {
        let maximum_height = NumericAir::Kernel(Kernel(self)).max_trace_log_height();
        if self == Self::K1Recover {
            let (traces, bytes) = Record::from_chunks(self, chunks)?.into_traces();
            return Ok((
                traces.into_iter().map(|(name, matrix)| (name, matrix.into())).collect(),
                bytes,
            ));
        }
        let (trace, bytes) = match self {
            Self::RlpBranchScan => memory_stream::packed_rows(
                chunks,
                rlp_branch::widths(),
                maximum_height,
                owner,
                |main, event, bytes| rlp_branch::populate(main, event, bytes),
            ),
            Self::ShortShift => memory_stream::packed_rows(
                chunks,
                short_shift::widths(),
                maximum_height,
                owner,
                |rows, event, bytes| short_shift::populate_packed(rows, event, bytes),
            ),
            Self::ShortMulLo => memory_stream::packed_rows(
                chunks,
                short_mul::widths(),
                maximum_height,
                owner,
                |rows, event, bytes| short_mul::populate_packed(rows, event, bytes),
            ),
            Self::ShortReverse => memory_stream::packed_rows(
                chunks,
                short_reverse::widths(),
                maximum_height,
                owner,
                |rows, event, bytes| short_reverse::populate_packed(rows, event, bytes),
            ),
            Self::ProjectedDivRem => memory_stream::packed_rows(
                chunks,
                projected_divrem::widths(),
                maximum_height,
                owner,
                |rows, event, bytes| projected_divrem::populate_packed(rows, event, bytes),
            ),
            Self::Copy32 | Self::StoreU32Zext256 => {
                let op = self.slot_op().unwrap();
                memory_stream::packed_rows(
                    chunks,
                    op.storage_widths(),
                    maximum_height,
                    owner,
                    |rows, event, bytes| op.populate(rows, event, bytes),
                )
            }
            Self::MemcpyStream => memory_stream::packed_rows(
                chunks,
                memory_stream::copy_widths(),
                maximum_height,
                owner,
                |rows, event, bytes| memory_stream::populate(rows, event, bytes),
            ),
            Self::MemsetZero => memory_stream::packed_rows(
                chunks,
                zero_fill::storage_widths(),
                maximum_height,
                owner,
                |rows, event, bytes| zero_fill::populate(rows, event, bytes),
            ),
            Self::KeccakSponge => memory_stream::packed_rows(
                chunks,
                keccak_sponge::widths(),
                maximum_height,
                owner,
                |rows, event, bytes| keccak_sponge::populate(rows, event, bytes),
            ),
            Self::Jumpdest => {
                use std::sync::atomic::{AtomicU32, Ordering};
                let counts =
                    (0..jumpdest::DICTIONARY_ROWS).map(|_| AtomicU32::new(0)).collect::<Vec<_>>();
                let (trace, bytes) = memory_stream::packed_rows(
                    chunks,
                    jumpdest::storage_widths(),
                    maximum_height,
                    owner,
                    |rows, event, bytes| {
                        jumpdest::populate(rows, event, bytes, |slot| {
                            counts[slot].fetch_add(1, Ordering::Relaxed);
                        })
                    },
                )?;
                let dictionary = jumpdest::trace(
                    counts
                        .into_iter()
                        .map(|count| F::from_canonical_u32(count.into_inner()))
                        .collect(),
                );
                return Ok((
                    vec![
                        (self.source_name(), trace),
                        (jumpdest::DICTIONARY.into(), dictionary.into()),
                    ],
                    bytes,
                ));
            }
            _ => unreachable!("packed host numerical operation"),
        }?;
        Ok((vec![(self.source_name(), trace)], bytes))
    }

    pub fn is_fixed_256(self) -> bool {
        self.fixed().is_some()
    }

    pub fn fixed_storage_widths(self) -> Option<Vec<u8>> {
        self.fixed().map(Fixed256::widths)
    }

    pub fn fixed_code(self) -> Option<SyscallCode> {
        self.fixed().map(Fixed256::code)
    }

    fn fixed(self) -> Option<Fixed256> {
        match self {
            Self::ReverseCopy32 => Some(Fixed256::ReverseCopy),
            Self::Uint256MulLo => Some(Fixed256::MultiplyLow),
            Self::Swap256 => Some(Fixed256::Swap),
            Self::AddSubCmp256 => Some(Fixed256::AddSubCmp),
            Self::EqIsZero256 => Some(Fixed256::EqIsZero),
            Self::Uint256DivRem => Some(Fixed256::DivRem),
            Self::Shift256 => Some(Fixed256::Shift),
            _ => None,
        }
    }

    fn check_ram_before_bytes(self) -> bool {
        // These AIRs constrain their own operand limbs before emitting RAM claims.
        !matches!(self, Self::BnFp2Mul | Self::BlsFp2Mul | Self::BnFp2AddSub | Self::BlsFp2AddSub)
    }

    pub(super) fn call_metadata(self) -> [usize; 3] {
        [0, 1, 2]
    }

    fn reserved_layout(self) -> (Vec<RowColumn>, usize, usize) {
        let mut reserved: Vec<RowColumn> = numerical_air!(self, air =>
            air.projection_columns()
        );
        let prefix = reserved.len();
        let active_col = RowColumn::Main(self.call_metadata()[0]);
        let active_pos = match reserved.iter().position(|&c| c == active_col) {
            Some(pos) => pos,
            None => {
                let pos = reserved.len();
                reserved.push(active_col);
                pos
            }
        };
        let call_start = self.call_start();
        reserved.extend((self.addr_hi_start()..call_start).map(RowColumn::Main));
        reserved.extend(
            self.pointer_high_slots().iter().map(|slot| RowColumn::Main(call_start + slot)),
        );
        (reserved, prefix, active_pos)
    }
    fn single_argument(self) -> bool {
        matches!(self, Self::K1Double | Self::R1Double | Self::BnDouble | Self::BlsDouble)
    }

    fn pointer_high_slots(self) -> &'static [usize] {
        match self {
            Self::U256 => &[1, 3, 5, 7],
            kind if kind.single_argument() => &[1],
            _ => &[1, 3],
        }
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
    pub const ALL: [Self; 35] = [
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
    ];
    fn raw_width(self) -> usize {
        numerical_air!(self, air => BaseAir::<F>::width(&air))
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::U256 => "U256",
            Self::Uint256 => "Uint256",
            Self::BnFp => "BnFp",
            Self::BlsFp => "BlsFp",
            Self::BnFp2AddSub => "BnFp2AddSub",
            Self::BlsFp2AddSub => "BlsFp2AddSub",
            Self::BnFp2Mul => "BnFp2Mul",
            Self::BlsFp2Mul => "BlsFp2Mul",
            Self::K1Add => "K1Add",
            Self::K1Double => "K1Double",
            Self::R1Add => "R1Add",
            Self::R1Double => "R1Double",
            Self::BnAdd => "BnAdd",
            Self::BnDouble => "BnDouble",
            Self::BlsAdd => "BlsAdd",
            Self::BlsDouble => "BlsDouble",
            Self::ReverseCopy32 => "ReverseCopy32",
            Self::Uint256MulLo => "Uint256MulLo",
            Self::Jumpdest => "Jumpdest",
            Self::MemsetZero => "MemsetZero",
            Self::MemcpyStream => "MemcpyStream",
            Self::Swap256 => "Swap256",
            Self::AddSubCmp256 => "AddSubCmp256",
            Self::EqIsZero256 => "EqIsZero256",
            Self::Uint256DivRem => "Uint256DivRem",
            Self::KeccakSponge => "KeccakSponge",
            Self::Shift256 => "Shift256",
            Self::Copy32 => "Copy32",
            Self::StoreU32Zext256 => "StoreU32Zext256",
            Self::ProjectedDivRem => "ProjectedDivRem",
            Self::ShortReverse => "ShortReverse",
            Self::ShortMulLo => "ShortMulLo",
            Self::ShortShift => "ShortShift",
            Self::K1Recover => "K1Recover",
            Self::RlpBranchScan => "RlpBranchScan",
        }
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
        }
    }
    pub fn source_name(self) -> String {
        self.hart_chip().name().into()
    }

    fn call_width(self) -> usize {
        match self {
            Self::U256 => 8,
            kind if kind.single_argument() => 2,
            _ => 4,
        }
    }
    fn addr_hi_start(self) -> usize {
        self.raw_width()
    }
    pub fn call_start(self) -> usize {
        self.addr_hi_start() + self.sites().iter().filter(|site| site.word != 0).count()
    }
    fn code_hi(self) -> u32 {
        use SyscallCode::*;
        let sample = match self {
            Self::U256 => U256XU2048_MUL,
            Self::Uint256 => UINT256_MUL,
            Self::BnFp => BN254_FP_ADD,
            Self::BlsFp => BLS12381_FP_ADD,
            Self::BnFp2AddSub => BN254_FP2_ADD,
            Self::BlsFp2AddSub => BLS12381_FP2_ADD,
            Self::BnFp2Mul => BN254_FP2_MUL,
            Self::BlsFp2Mul => BLS12381_FP2_MUL,
            Self::K1Add => SECP256K1_ADD,
            Self::K1Double => SECP256K1_DOUBLE,
            Self::R1Add => SECP256R1_ADD,
            Self::R1Double => SECP256R1_DOUBLE,
            Self::BnAdd => BN254_ADD,
            Self::BnDouble => BN254_DOUBLE,
            Self::BlsAdd => BLS12381_ADD,
            Self::BlsDouble => BLS12381_DOUBLE,
            Self::ReverseCopy32 => REVERSE_COPY32,
            Self::Uint256MulLo => UINT256_MUL_LO,
            Self::Jumpdest => JUMPDEST_SCAN,
            Self::MemsetZero => MEMSET_ZERO,
            Self::MemcpyStream => MEMCPY_STREAM_IMM,
            Self::Swap256 => UINT256_SWAP,
            Self::AddSubCmp256 => UINT256_ADD,
            Self::EqIsZero256 => UINT256_EQ,
            Self::Uint256DivRem => UINT256_DIVREM,
            Self::KeccakSponge => KECCAK256_SHORT,
            Self::Shift256 => UINT256_SHL,
            Self::Copy32 => MEMCPY_STREAM_IMM,
            Self::StoreU32Zext256 => STORE_U32_ZEXT256,
            Self::ProjectedDivRem => UINT256_DIVREM,
            Self::ShortReverse => REVERSE_COPY32,
            Self::ShortMulLo => UINT256_MUL_LO,
            Self::ShortShift => UINT256_SHL,
            Self::K1Recover => SECP256K1_RECOVER,
            Self::RlpBranchScan => RLP_BRANCH_SCAN,
        };
        (sample as u32) >> 16
    }
    pub fn sites(self) -> &'static [Site] {
        &self.layout().sites
    }
    fn operands<'a>(self, call: CallRef<'a>) -> rv32::precompile_layout::InPlace<'a> {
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
        call.in_place(before)
    }

    fn access_record(self, call: CallRef<'_>, site: &Site) -> [u32; 2] {
        let i = site.word;
        if self == Self::U256 {
            let value = call.words[[0, 8, 72, 136][site.pointer] + i];
            return [value, value];
        }
        let values = self.operands(call);
        if site.write_kind == WriteKind::Read {
            let value = values.rhs[i];
            [value, value]
        } else {
            [values.before[i], values.after[i]]
        }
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
                            sites.push(Site { pointer, word: word + i, write_kind });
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
        call: CallRef<'_>,
        bytes: &mut impl rv32::byte::ByteRecord,
    ) -> Result<(), &'static str> {
        if self == Self::U256 {
            U256x2048MulAir::populate_numeric_call(row.borrow_mut(), call.words, bytes);
            return Ok(());
        }
        let values = self.operands(call);
        match self {
            Self::Uint256 => Uint256MulAir::populate_call(row, values, bytes)?,
            Self::BnFp => FpOpAir::<Bn>::populate(row, values, call.field_operation(), bytes),
            Self::BlsFp => FpOpAir::<Bls>::populate(row, values, call.field_operation(), bytes),
            Self::BnFp2AddSub => {
                Fp2AddSubAir::<Bn>::populate_call(row, values, call.field_operation(), bytes)
            }
            Self::BlsFp2AddSub => {
                Fp2AddSubAir::<Bls>::populate_call(row, values, call.field_operation(), bytes)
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
        if let Some(width) = self.0.specialized_width() {
            return width;
        }
        if self.0 == Kind::Jumpdest {
            return jumpdest::WIDTH;
        }
        if self.0 == Kind::MemcpyStream {
            return memory_stream::WIDTH;
        }
        if self.0 == Kind::MemsetZero {
            return zero_fill::WIDTH;
        }
        if self.0 == Kind::KeccakSponge {
            return keccak_sponge::WIDTH;
        }
        self.0.fixed().map_or_else(|| self.0.call_start() + self.0.call_width(), Fixed256::width)
    }
}
impl Kernel {
    fn projection_columns(&self) -> Vec<RowColumn> {
        if let Some(width) = self.0.specialized_width() {
            return (0..width).map(RowColumn::Main).collect();
        }
        if self.0 == Kind::Jumpdest {
            return jumpdest::reserved();
        }
        if self.0 == Kind::MemcpyStream {
            return memory_stream::reserved();
        }
        if self.0 == Kind::MemsetZero {
            return zero_fill::reserved();
        }
        if self.0 == Kind::KeccakSponge {
            return keccak_sponge::reserved();
        }
        if let Some(fixed) = self.0.fixed() {
            return fixed.reserved();
        }
        self.0.reserved_layout().0
    }
}
impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for Kernel {
    fn width(&self) -> usize {
        BaseAir::<F>::width(self)
    }
    fn required_max_beta_power(&self) -> usize {
        if self.0 == Kind::K1Recover {
            return 72;
        }
        if self.0 == Kind::KeccakSponge {
            return 33;
        }
        if self.0.fixed().is_some() || self.0.is_stream() {
            return 13;
        }
        numerical_air!(self.0, air =>
            air.required_max_beta_power()
        )
        .max(18)
    }
    fn build(&self, b: &mut AB) {
        if self.0 == Kind::RlpBranchScan {
            return rlp_branch::build(b);
        }
        if self.0 == Kind::K1Recover {
            return k1_recover::build_head(b);
        }
        if self.0 == Kind::ShortShift {
            return short_shift::build(b);
        }
        if self.0 == Kind::ShortMulLo {
            return short_mul::build(b);
        }
        if self.0 == Kind::ShortReverse {
            return short_reverse::build(b);
        }
        if self.0 == Kind::ProjectedDivRem {
            return projected_divrem::build(b);
        }
        if let Some(slot) = self.0.slot_op() {
            slot.build(b);
            return;
        }
        (|| {
            if self.0 == Kind::Jumpdest {
                return jumpdest::precompute(b);
            }
            if self.0 == Kind::MemcpyStream {
                return memory_stream::precompute(b);
            }
            if self.0 == Kind::MemsetZero {
                return zero_fill::precompute(b);
            }
            if self.0 == Kind::KeccakSponge {
                return keccak_sponge::precompute(b);
            }
            if let Some(fixed) = self.0.fixed() {
                return fixed.precompute(b);
            }
            let [_, step_lo_col, step_hi_col] = self.0.call_metadata();
            let addr_hi_start = self.0.addr_hi_start();
            let call_start = self.0.call_start();
            let main = b.main().to_vec();
            let step_lo = main[step_lo_col].clone();
            let step_hi = main[step_hi_col].clone();
            let call = &main[call_start..];
            let z = AB::zero_maybe();
            for &slot in self.0.pointer_high_slots() {
                crate::precompiles::ram::precompute_pointer_high(b, call[slot].clone());
            }

            // The inner call tuple is checked pointwise against the native ABI.
            // The only call lookups are the requests linking this row to Cpu.
            let mut argument_high = main[addr_hi_start..call_start].iter().cloned();
            let layout = self.0.layout();
            let addresses = layout
                .sites
                .iter()
                .map(|site| {
                    if site.word == 0 {
                        call[2 * site.pointer + 1].clone()
                    } else {
                        argument_high.next().unwrap()
                    }
                })
                .collect::<Vec<_>>();
            let mut ram =
                RamBindings::new([step_lo.clone(), step_hi.clone()], &addresses, &layout.writes)
                    .sites(&layout.evaluator_sites, self.0.check_ram_before_bytes());
            let expected = if self.0 == Kind::U256 {
                let a = combine_u16::<AB>(call[0].clone(), call[1].clone());
                let bv = combine_u16::<AB>(call[2].clone(), call[3].clone());
                let lo = combine_u16::<AB>(call[4].clone(), call[5].clone());
                let hi = combine_u16::<AB>(call[6].clone(), call[7].clone());
                ram.arguments = [a.clone(), bv.clone(), lo.clone(), hi.clone()];
                let u256_lo = c::<AB>(SyscallCode::U256XU2048_MUL as u32 & 0xffff);
                let u256_hi = c::<AB>((SyscallCode::U256XU2048_MUL as u32) >> 16);
                b.retain_request_lookup(
                    c::<AB>(super::relations::Relation::NumericCall as u32),
                    [
                        step_lo.clone(),
                        step_hi.clone(),
                        u256_lo.clone(),
                        u256_hi.clone(),
                        call[0].clone(),
                        call[1].clone(),
                        call[2].clone(),
                        call[3].clone(),
                        u256_lo,
                        u256_hi,
                    ],
                );
                b.retain_request_lookup(
                    c::<AB>(super::relations::Relation::U256ExtraCall as u32),
                    [
                        step_lo.clone(),
                        step_hi.clone(),
                        call[4].clone(),
                        call[5].clone(),
                        call[6].clone(),
                        call[7].clone(),
                        z.clone(),
                        z.clone(),
                        z.clone(),
                        z,
                    ],
                );
                vec![
                    c::<AB>(3),
                    step_lo.clone(),
                    step_hi.clone(),
                    c::<AB>(SyscallCode::U256XU2048_MUL.syscall_id()),
                    a,
                    bv,
                    lo,
                    hi,
                ]
            } else {
                let arg0 = combine_u16::<AB>(call[0].clone(), call[1].clone());
                let (arg1_lo, arg1_hi) = if self.0.single_argument() {
                    (z.clone(), z.clone())
                } else {
                    (call[2].clone(), call[3].clone())
                };
                let arg1 = combine_u16::<AB>(arg1_lo.clone(), arg1_hi.clone());
                ram.arguments = [arg0.clone(), arg1.clone(), z.clone(), z.clone()];
                numerical_air!(self.0, air => air.precompute_lc(b, &main[..addr_hi_start], &mut ram));
                let code_lo = ram.call[2].clone() + c::<AB>(256);
                let code_hi = c::<AB>(self.0.code_hi());
                b.retain_request_lookup(
                    c::<AB>(super::relations::Relation::NumericCall as u32),
                    [
                        step_lo.clone(),
                        step_hi.clone(),
                        code_lo.clone(),
                        code_hi.clone(),
                        call[0].clone(),
                        call[1].clone(),
                        arg1_lo,
                        arg1_hi,
                        code_lo,
                        code_hi,
                    ],
                );
                vec![step_lo, step_hi, ram.call[2].clone(), arg0, arg1]
            };
            if self.0 == Kind::U256 {
                numerical_air!(self.0, air => air.precompute_lc(b, &main[..addr_hi_start], &mut ram));
            }
            for value in ram.arithmetic {
                b.retain_precomputed(value);
            }
            assert_eq!(ram.call.len(), expected.len(), "native numerical call tuple");
            for (actual, expected) in ram.call.into_iter().zip(expected) {
                b.retain_base_affine(actual - expected);
            }
        })();
        (|| {
            if self.0.is_stream() {
                let row =
                    b.project_columns(self.projection_columns()).row_slice(0).as_ref().to_vec();
                return match self.0 {
                    Kind::Jumpdest => jumpdest::lookup(b, &row),
                    Kind::MemcpyStream => memory_stream::lookup(b, &row),
                    Kind::MemsetZero => zero_fill::lookup(b, &row),
                    Kind::KeccakSponge => keccak_sponge::lookup(b, &row),
                    _ => unreachable!(),
                };
            }
            if let Some(fixed) = self.0.fixed() {
                let row =
                    b.project_columns(self.projection_columns()).row_slice(0).as_ref().to_vec();
                return fixed.lookup(b, &row);
            }
            let (_, prefix, active_pos) = self.0.reserved_layout();
            let reserved = b.project_columns(self.projection_columns());
            let row = reserved.row_slice(0);
            let active = row[active_pos].clone();
            crate::bytes::air::slice_u16_range_lookup(
                b,
                active.clone(),
                2 * self.0.pointer_high_slots().len(),
            );
            if self.0 == Kind::U256 {
                b.recv(active.clone());
                b.recv(active.clone());
            }
            numerical_air!(self.0, air => air.lookup(
                b, &row[..prefix], self.0.check_ram_before_bytes(),
            ));
            if self.0 != Kind::U256 {
                b.recv(active);
            }
        })();
        (|| {
            if self.0.is_stream() {
                let row =
                    b.project_columns(self.projection_columns()).row_slice(0).as_ref().to_vec();
                return match self.0 {
                    Kind::Jumpdest => jumpdest::eval(b, &row),
                    Kind::MemcpyStream => memory_stream::eval(b, &row),
                    Kind::MemsetZero => zero_fill::eval(b, &row),
                    Kind::KeccakSponge => keccak_sponge::eval(b, &row),
                    _ => unreachable!(),
                };
            }
            if let Some(fixed) = self.0.fixed() {
                let row =
                    b.project_columns(self.projection_columns()).row_slice(0).as_ref().to_vec();
                return fixed.eval(b, &row);
            }
            let (_, prefix, active_pos) = self.0.reserved_layout();
            let binding = if self.0 == Kind::U256 { 8 } else { 5 };
            let reserved = b.project_columns(self.projection_columns());
            let columns = reserved.row_slice(0);
            let precomputed = b.precomputed();
            let row = precomputed.row_slice(0);
            let row = &row[2 * self.0.pointer_high_slots().len()..];
            let (arithmetic, call_differences) = row.split_at(row.len() - binding);
            numerical_air!(self.0, air => air.eval(b, &columns[..prefix], arithmetic));
            let call_active = columns[active_pos].clone();
            b.assert_zero(call_active.clone() * (call_active.clone() - AB::one_maybe()));
            for difference in call_differences {
                b.assert_zero_ext(difference.clone() * call_active.clone());
            }
            let address_start = prefix + usize::from(active_pos == prefix);
            let carried = self.0.sites().iter().filter(|site| site.word != 0);
            let pointer_start = address_start + carried.clone().count();
            for (index, site) in carried.enumerate() {
                crate::precompiles::ram::constrain_address_carry(
                    b,
                    call_active.clone(),
                    columns[address_start + index].clone(),
                    columns[pointer_start + site.pointer].clone(),
                );
            }
        })();
    }
}

/// Prover routing for equal Keccak-f inputs. The guest snapshot and its RAM effects
/// always stay attached to the actual call.
#[derive(Clone, Copy, Default)]
pub struct SpongeLink {
    pub previous: Option<u32>,
    pub feeds_next: bool,
}

pub type SpongeLinks = std::collections::HashMap<u32, SpongeLink>;

#[derive(Clone, Copy)]
pub struct Event<'a>(pub CallRef<'a>, pub SpongeLink);

impl<'a> From<CallRef<'a>> for Event<'a> {
    fn from(call: CallRef<'a>) -> Self {
        Self(call, SpongeLink::default())
    }
}

impl<'a> std::ops::Deref for Event<'a> {
    type Target = CallRef<'a>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Event<'_> {
    fn hash_kind(&self) -> Option<super::hash::Kind> {
        super::hash::Kind::ALL.into_iter().find(|kind| kind.code() == self.code)
    }

    fn site_address(&self, pointer: usize, word: usize) -> u32 {
        let base = match pointer {
            0 => self.arg0,
            1 => self.arg1,
            2 | 3 => self.u256_ptrs.expect("wide multiply result pointers")[pointer - 2],
            _ => unreachable!("precompile memory site pointer"),
        };
        base.checked_add(4 * word as u32).expect("guest precompile validated the memory span")
    }

    fn typed_effect(
        &self,
        index: usize,
        address: u32,
        write_kind: WriteKind,
        [before, after]: [u32; 2],
    ) -> super::ram::Effect {
        super::ram::Effect {
            address,
            step: self.step,
            site: index as u16,
            write_kind,
            before: if write_kind == WriteKind::FullOverwrite { 0 } else { before },
            after,
        }
    }

    fn numeric_effects(&self, kind: Kind) -> impl Iterator<Item = super::ram::Effect> + '_ {
        kind.sites().iter().enumerate().map(move |(index, site)| {
            self.typed_effect(
                index,
                self.site_address(site.pointer, site.word),
                site.write_kind,
                kind.access_record(self.0, site),
            )
        })
    }

    pub(crate) fn hash_effects(
        &self,
        kind: super::hash::Kind,
    ) -> impl Iterator<Item = super::ram::Effect> + '_ {
        kind.sites().iter().enumerate().map(move |(index, site)| {
            self.typed_effect(
                index,
                self.site_address(site.pointer, site.word),
                site.write_kind,
                kind.access_record(self.0, site),
            )
        })
    }

    pub fn count_ram_sites(
        &self,
        counts: &mut [u32; rv32::native_record::RAM_BUCKETS],
    ) -> Result<(), &'static str> {
        let mut count = |address: u32| {
            if address & 3 != 0 || address >> 31 != 0 {
                return Err("native RAM address cannot be encoded");
            }
            counts[(address >> 24) as usize] += 1;
            Ok(())
        };
        if let Some(kind) =
            Kind::of_event_code(self.code as u32).filter(|kind| kind.uses_standard_layout())
        {
            for site in kind.sites() {
                count(self.site_address(site.pointer, site.word))?;
            }
        } else if let Some(kind) = self.hash_kind() {
            for site in kind.sites() {
                count(self.site_address(site.pointer, site.word))?;
            }
        } else {
            self.for_each_memory_effect(|effect| count(effect.address))?;
        }
        Ok(())
    }

    pub fn for_each_memory_effect<E>(
        &self,
        mut consume: impl FnMut(super::ram::Effect) -> Result<(), E>,
    ) -> Result<(), E> {
        if self.code == SyscallCode::JUMPDEST_SCAN {
            return jumpdest::effects(self, consume);
        }
        match Kind::of_event(self) {
            Some(Kind::K1Recover) => return k1_recover::effects(self, consume),
            Some(Kind::RlpBranchScan) => return rlp_branch::effects(self, consume),
            Some(Kind::ProjectedDivRem) => return projected_divrem::effects(self, consume),
            Some(Kind::ShortReverse) => return short_reverse::effects(self, consume),
            Some(Kind::ShortMulLo) => return short_mul::effects(self, consume),
            Some(kind) if kind.slot_op().is_some() => {
                return kind.slot_op().unwrap().effects(self, consume)
            }
            _ => {}
        }
        if matches!(self.code, SyscallCode::MEMCPY_STREAM_IMM | SyscallCode::MEMSET_ZERO) {
            return memory_stream::effects(self, consume);
        }
        if Kind::of_event_code(self.code as u32) == Some(Kind::KeccakSponge) {
            return keccak_sponge::effects(self, consume);
        }
        if Kind::of_event_code(self.code as u32).and_then(Kind::fixed).is_some() {
            let mut outcome = Ok(());
            fixed256::effects(self, |effect| {
                if outcome.is_ok() {
                    outcome = consume(effect);
                }
            });
            return outcome;
        }
        if let Some(kind) =
            Kind::of_event_code(self.code as u32).filter(|kind| kind.uses_standard_layout())
        {
            for effect in self.numeric_effects(kind) {
                consume(effect)?;
            }
        } else if let Some(kind) = self.hash_kind() {
            for effect in self.hash_effects(kind) {
                consume(effect)?;
            }
        } else {
            unreachable!("event constructor admits a known precompile");
        }
        Ok(())
    }

    pub fn rows(&self) -> usize {
        match self.code {
            SyscallCode::JUMPDEST_SCAN => (self.words.len() - 2) / 8,
            SyscallCode::MEMCPY_STREAM_IMM if Kind::of_event(self) != Some(Kind::Copy32) => {
                memory_stream::rows(self)
            }
            _ => 1,
        }
    }

    pub fn keccak_record(&self) -> Option<rv32::native_record::KeccakPermRecord> {
        let input = if self.code == SyscallCode::KECCAK_PERMUTE {
            &self.words[..50]
        } else {
            keccak_sponge::snapshot(self)?.input
        };
        Some(rv32::native_record::KeccakPermRecord {
            step: self.step,
            addr: self.arg0,
            state_in: std::array::from_fn(|i| {
                u64::from(input[2 * i]) | (u64::from(input[2 * i + 1]) << 32)
            }),
        })
    }
}

/// A borrowed chunk; word offsets remain relative to its owning arena.
#[derive(Clone, Copy)]
pub enum CallBatch<'a> {
    Fixed256(&'a [rv32::native_record::Fixed256Record]),
    DivRem256(&'a [rv32::native_record::DivRem256Record]),
    Flat {
        headers: &'a [CallHeader],
        offsets: &'a [u32],
        words: &'a [u32],
        links: Option<&'a SpongeLinks>,
    },
}

impl<'a> CallBatch<'a> {
    pub fn len(self) -> usize {
        match self {
            Self::Fixed256(rows) => rows.len(),
            Self::DivRem256(rows) => rows.len(),
            Self::Flat { headers, .. } => headers.len(),
        }
    }

    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    pub fn slice(self, span: std::ops::Range<usize>) -> Self {
        match self {
            Self::Fixed256(rows) => Self::Fixed256(&rows[span]),
            Self::DivRem256(rows) => Self::DivRem256(&rows[span]),
            Self::Flat { headers, offsets, words, links } => Self::Flat {
                headers: &headers[span.clone()],
                offsets: &offsets[span],
                words,
                links,
            },
        }
    }

    pub fn calls(self) -> impl ExactSizeIterator<Item = Event<'a>> {
        (0..self.len()).map(move |i| self.call(i))
    }

    pub(crate) fn groups(self, grain: usize) -> impl Iterator<Item = Self> {
        (0..self.len()).step_by(grain).map(move |i| self.slice(i..(i + grain).min(self.len())))
    }

    pub fn call(self, i: usize) -> Event<'a> {
        let fixed = |step, dst, src, code, words| {
            Event::from(CallRef {
                step,
                arg0: dst,
                arg1: src,
                code: SyscallCode::from_u32(code),
                imm16: 0,
                u256_ptrs: None,
                words,
            })
        };
        match self {
            Self::Fixed256(rows) => {
                let r = &rows[i];
                fixed(r.step, r.dst, r.src, r.code, &r.words)
            }
            Self::DivRem256(rows) => {
                let r = &rows[i];
                fixed(r.step, r.dst, r.src, r.code, r.words.as_flattened())
            }
            Self::Flat { headers, offsets, words, links } => {
                let start = offsets[i] as usize;
                let head = headers[i];
                let link = links
                    .and_then(|links| links.get(&head.guest_step))
                    .copied()
                    .unwrap_or_default();
                Event(CallRef::new(head, &words[start..start + head.words_len as usize]), link)
            }
        }
    }
}

pub struct Record {
    kind: Kind,
    rows: CompressedMatrix<F>,
    bytes: rv32::byte::ByteCounts,
    additional: Vec<(String, CompressedMatrix<F>)>,
}
impl Record {
    pub fn into_traces(self) -> (Vec<(String, CompressedMatrix<F>)>, rv32::byte::ByteCounts) {
        let mut rows = vec![(self.kind.source_name(), self.rows)];
        rows.extend(self.additional);
        (rows, self.bytes)
    }
    /// Prepare the reader shape from a row in the same AIR's padding domain.
    pub fn padding(kind: Kind) -> Self {
        let padding = padding_row(kind);
        let width = padding.len();
        let rows =
            CompressedMatrix::from_full_matrix_no_padding(RowMajorMatrix::new(padding, width));
        let mut bytes = rv32::byte::ByteCounts::default();
        let additional = match kind {
            Kind::Jumpdest => vec![(
                jumpdest::DICTIONARY.into(),
                jumpdest::trace(vec![F::zero(); jumpdest::DICTIONARY_ROWS]),
            )],
            Kind::K1Recover => {
                for _ in 0..k1_recover::DICTIONARY_ROWS {
                    bytes.add_u16_range_check(0);
                }
                let zeros = |width, height| {
                    CompressedMatrix::from_full_matrix_no_padding(RowMajorMatrix::new(
                        vec![F::zero(); width * height],
                        width,
                    ))
                };
                vec![
                    (HartChip::K1RecoverGroup.name().into(), zeros(k1_recover::GROUP_WIDTH, 1)),
                    (HartChip::K1RecoverRound.name().into(), zeros(k1_recover::FUSED_WIDTH, 1)),
                    (k1_recover::DICTIONARY.into(), zeros(1, k1_recover::DICTIONARY_ROWS)),
                ]
            }
            _ => Vec::new(),
        };
        Self { kind, rows, bytes, additional }
    }
    pub fn from_chunks(kind: Kind, chunks: &[CallBatch<'_>]) -> Result<Self, &'static str> {
        let events = || chunks.iter().copied().flat_map(CallBatch::calls);
        let total: usize = chunks.iter().map(|&chunk| chunk.len()).sum();
        if total == 0 {
            return Err("empty numerical packet");
        }
        debug_assert!(events().map(|call| call.step).is_sorted());
        if kind == Kind::K1Recover {
            let ([rows, group, fused, dictionary], bytes) = k1_recover::traces(chunks)?;
            let additional = vec![
                (HartChip::K1RecoverGroup.name().into(), group),
                (HartChip::K1RecoverRound.name().into(), fused),
                (k1_recover::DICTIONARY.into(), dictionary),
            ];
            return Ok(Self { kind, rows, bytes, additional });
        }
        if kind.is_stream() {
            let count = events().map(|event| event.rows()).sum::<usize>();
            let height = count.next_power_of_two();
            let maximum_height = NumericAir::Kernel(Kernel(kind)).max_trace_log_height();
            if height > 1 << maximum_height {
                return Err("numerical stream source capacity");
            }
            let width = BaseAir::<F>::width(&Kernel(kind));
            let mut values = vec![F::zero(); count * width];
            let mut bytes = rv32::byte::ByteCounts::default();
            let mut unfilled = values.as_mut_slice();
            let dictionary = if kind == Kind::Jumpdest {
                let mut counts = vec![F::zero(); jumpdest::DICTIONARY_ROWS];
                for event in events() {
                    let (rows, next) = unfilled.split_at_mut(event.rows() * width);
                    jumpdest::populate(rows, &event, &mut bytes, |slot| {
                        counts[slot] += F::one();
                    });
                    unfilled = next;
                }
                Some(jumpdest::trace(counts))
            } else {
                for event in events() {
                    let (rows, next) = unfilled.split_at_mut(event.rows() * width);
                    match kind {
                        Kind::Copy32 | Kind::StoreU32Zext256 => {
                            kind.slot_op().unwrap().populate(rows, &event, &mut bytes)
                        }
                        Kind::ProjectedDivRem => {
                            projected_divrem::populate(rows, &event, &mut bytes)
                        }
                        Kind::ShortReverse => short_reverse::populate(rows, &event, &mut bytes),
                        Kind::ShortMulLo => short_mul::populate(rows, &event, &mut bytes),
                        Kind::ShortShift => short_shift::populate(rows, &event, &mut bytes),
                        Kind::MemsetZero => zero_fill::populate(rows, &event, &mut bytes),
                        Kind::MemcpyStream => memory_stream::populate(rows, &event, &mut bytes),
                        Kind::KeccakSponge => keccak_sponge::populate(rows, &event, &mut bytes),
                        Kind::RlpBranchScan => rlp_branch::populate(rows, &event, &mut bytes),
                        _ => unreachable!("host numerical stream"),
                    }
                    unfilled = next;
                }
                None
            };
            let rows = CompressedMatrix::new(
                RowMajorMatrix::new(values, width),
                PaddingRow::Zero { width },
                height,
            );
            let additional =
                dictionary.into_iter().map(|m| (jumpdest::DICTIONARY.into(), m)).collect();
            return Ok(Self { kind, rows, bytes, additional });
        }
        let fixed = kind.fixed();
        if !events().all(|call| Kind::of_event_code(call.code as u32) == Some(kind)) {
            return Err("numerical chip/annotation mismatch");
        }
        let mut bytes = rv32::byte::ByteCounts::default();
        let height = total.next_power_of_two();
        if height > 1usize << 23 {
            return Err("numerical source capacity");
        }
        let metadata = fixed
            .is_none()
            .then(|| (kind.call_metadata(), kind.addr_hi_start(), kind.call_start()));
        let width = BaseAir::<F>::width(&Kernel(kind));
        let mut main = vec![F::zero(); total * width];
        const GRAIN: usize = 128;
        let mut remaining = main.as_mut_slice();
        let work = chunks
            .iter()
            .copied()
            .flat_map(|chunk| chunk.groups(GRAIN))
            .map(|chunk| {
                let rows = remaining.split_off_mut(..chunk.len() * width).unwrap();
                (rows, chunk)
            })
            .collect::<Vec<_>>();
        let fill = |delta: &mut crate::bytes::ByteBatch<'_, '_>,
                    _: &mut (),
                    (main, chunk): (&mut [F], CallBatch<'_>)| {
            for (row, ev) in main.chunks_exact_mut(width).zip(chunk.calls()) {
                let Some(([_, step_lo_col, step_hi_col], addr_hi_start, call_start)) = metadata
                else {
                    fixed256::populate(row, &ev, delta);
                    continue;
                };
                kind.populate(&mut row[..addr_hi_start], ev.0, delta)?;
                let [s0, s1] = limbs_f(ev.step);
                row[step_lo_col] = s0;
                row[step_hi_col] = s1;
                let mut address_columns = row[addr_hi_start..call_start].iter_mut();
                for (site, eff) in kind.sites().iter().zip(ev.numeric_effects(kind)) {
                    if site.word != 0 {
                        *address_columns.next().unwrap() =
                            F::from_canonical_u16((eff.address >> 16) as u16);
                    }
                    if kind.check_ram_before_bytes() && site.write_kind != WriteKind::FullOverwrite
                    {
                        delta.add_u8_range_checks(&eff.before.to_le_bytes());
                    }
                }
                let call_slice = &mut row[call_start..];
                if let Some([lo, hi]) = ev.u256_ptrs {
                    let [a0, a1] = limbs_f(ev.arg0);
                    let [b0, b1] = limbs_f(ev.arg1);
                    let [l0, l1] = limbs_f(lo);
                    let [h0, h1] = limbs_f(hi);
                    call_slice.copy_from_slice(&[a0, a1, b0, b1, l0, l1, h0, h1]);
                } else {
                    let [a0, a1] = limbs_f(ev.arg0);
                    let [b0, b1] = limbs_f(ev.arg1);
                    call_slice.copy_from_slice(&[a0, a1, b0, b1][..kind.call_width()]);
                }
                for &slot in kind.pointer_high_slots() {
                    crate::precompiles::ram::record_pointer_high(
                        delta,
                        call_slice[slot].as_canonical_u32() as u16,
                    );
                }
            }
            Ok::<_, &'static str>(())
        };
        if work.len() == 1 {
            fill(
                &mut crate::bytes::ByteBatch::Serial(&mut bytes),
                &mut (),
                work.into_iter().next().unwrap(),
            )?;
        } else {
            super::bytes::try_fill_parallel(&mut bytes, work.into_par_iter(), fill)?;
        }
        let rows = CompressedMatrix::new(
            RowMajorMatrix::new(main, width),
            PaddingRow::General(padding_row(kind)),
            height,
        );
        Ok(Self { kind, rows, bytes, additional: Vec::new() })
    }
}
fn padding_row(kind: Kind) -> Vec<F> {
    if kind.is_stream() {
        return vec![F::zero(); BaseAir::<F>::width(&Kernel(kind))];
    }
    if let Some(fixed) = kind.fixed() {
        return vec![F::zero(); fixed.width()];
    }
    let raw = numerical_air!(kind, air => air.padding_row::<F>());
    let mut row = raw;
    row.resize(BaseAir::<F>::width(&Kernel(kind)), F::zero());
    row
}
#[derive(Clone)]
pub enum NumericAir {
    Kernel(Kernel),
    JumpdestDictionary,
    K1Group,
    K1Round,
    K1Dictionary,
}
impl NumericAir {
    pub fn all(kind: Kind) -> Vec<Self> {
        let mut airs = vec![Self::Kernel(Kernel(kind))];
        match kind {
            Kind::Jumpdest => airs.push(Self::JumpdestDictionary),
            Kind::K1Recover => airs.extend([Self::K1Group, Self::K1Round, Self::K1Dictionary]),
            _ => {}
        }
        airs
    }

    pub fn source_profile(&self) -> super::SourceProfile {
        super::SourceProfile {
            mandatory: true,
            maximum_height: self.max_trace_log_height(),
            exact_height: match self {
                Self::JumpdestDictionary => Some(jumpdest::DICTIONARY_LOG_HEIGHT),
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
        }
    }
    fn build(&self, b: &mut AB) {
        match self {
            Self::Kernel(kernel) => kernel.build(b),
            Self::K1Group => k1_recover::build_group(b),
            Self::K1Round => k1_recover::build_fused(b),
            Self::K1Dictionary => k1_recover::build_dictionary(b),
            Self::JumpdestDictionary => {
                let frequency = b.main()[0].clone();
                jumpdest::dictionary_precompute(b);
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
            Self::JumpdestDictionary => jumpdest::DICTIONARY_LOG_HEIGHT,
            Self::Kernel(Kernel(Kind::K1Recover)) => k1_recover::HEAD_LOG_HEIGHT,
            Self::K1Group => k1_recover::GROUP_LOG_HEIGHT,
            Self::K1Round => k1_recover::FUSED_LOG_HEIGHT,
            Self::K1Dictionary => k1_recover::DICTIONARY_LOG_HEIGHT,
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
