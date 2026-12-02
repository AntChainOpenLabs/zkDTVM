//! The single source of truth for zkDTVM syscall numbers.
//!
//! From least to most significant byte, an encoded number carries the dispatch ID,
//! syscall-table send flag, and two zero bytes. For selectors carrying an immediate,
//! the high halfword carries that immediate. Guest ECALL selects the operation in
//! `t0` (x5), with arguments in `a0`/`a1`.
//! A returned value replaces `t0`; operations without a return preserve its selector.
//! Pointer lengths, input/output aliasing, and field representations belong to each
//! operation's guest API contract; these numbers do not validate guest memory.

/// Expands a callback macro with every syscall name and encoded number.
///
/// Host code uses this to define its rich enum while guest code consumes the
/// constants generated below. Keeping both expansions here prevents the two
/// tables from drifting.
#[macro_export]
macro_rules! for_each_syscall {
    ($callback:ident) => {
        $callback! {
            HALT = 0x00_00_00_00;
            PUBLIC_WRITE = 0x00_00_00_01;
            DEBUG_WRITE = 0x00_00_00_02;
            SHA_EXTEND = 0x00_00_01_05;
            SHA_COMPRESS = 0x00_00_01_06;
            KECCAK_PERMUTE = 0x00_00_01_09;
            SECP256K1_ADD = 0x00_00_01_0A;
            SECP256K1_DOUBLE = 0x00_00_01_0B;
            BN254_ADD = 0x00_00_01_0E;
            BN254_DOUBLE = 0x00_00_01_0F;
            COMMIT = 0x00_00_00_10;
            HINT_LEN = 0x00_00_00_F0;
            HINT_READ = 0x00_00_00_F1;
            HINT_ORACLE = 0x00_00_00_F2;
            UINT256_MUL = 0x00_00_01_1D;
            U256XU2048_MUL = 0x00_00_01_2F;
            BLS12381_ADD = 0x00_00_01_1E;
            BLS12381_DOUBLE = 0x00_00_01_1F;
            BLS12381_FP_ADD = 0x00_00_01_20;
            BLS12381_FP_SUB = 0x00_00_01_21;
            BLS12381_FP_MUL = 0x00_00_01_22;
            BLS12381_FP2_ADD = 0x00_00_01_23;
            BLS12381_FP2_SUB = 0x00_00_01_24;
            BLS12381_FP2_MUL = 0x00_00_01_25;
            BN254_FP_ADD = 0x00_00_01_26;
            BN254_FP_SUB = 0x00_00_01_27;
            BN254_FP_MUL = 0x00_00_01_28;
            BN254_FP2_ADD = 0x00_00_01_29;
            BN254_FP2_SUB = 0x00_00_01_2A;
            BN254_FP2_MUL = 0x00_00_01_2B;
            SECP256R1_ADD = 0x00_00_01_2C;
            SECP256R1_DOUBLE = 0x00_00_01_2D;
            REVERSE_COPY32 = 0x00_00_01_31;
            UINT256_MUL_LO = 0x0000_0132;
            JUMPDEST_SCAN = 0x00_00_01_33;
            MEMSET_ZERO = 0x00_00_01_34;
            UINT256_SWAP = 0x00_00_01_36;
            UINT256_ADD = 0x00_00_01_37;
            UINT256_REVERSE_SUB = 0x00_00_01_38;
            UINT256_LT = 0x00_00_01_39;
            UINT256_GT = 0x00_00_01_3A;
            UINT256_SLT = 0x00_00_01_3B;
            UINT256_SGT = 0x00_00_01_3C;
            UINT256_EQ = 0x00_00_01_3D;
            UINT256_IS_ZERO = 0x00_00_01_3E;
            UINT256_DIVREM = 0x00_00_01_3F;
            KECCAK256_SHORT = 0x00_00_01_40;
            KECCAK256_INIT = 0x00_00_01_41;
            KECCAK256_MID = 0x00_00_01_42;
            KECCAK256_FINAL = 0x00_00_01_43;
            UINT256_ADDMOD = 0x00_00_01_44;
            UINT256_SHL = 0x00_00_01_45;
            UINT256_SHR = 0x00_00_01_46;
            UINT256_SAR = 0x00_00_01_47;
            UINT256_SHL_IMM = 0x00_00_01_48;
            UINT256_SHR_IMM = 0x00_00_01_49;
            MEMCPY_STREAM_IMM = 0x00_00_01_4A;
            STORE_U32_ZEXT256 = 0x00_00_01_4B;
            SECP256K1_RECOVER = 0x00_00_01_4C;
            RLP_BRANCH_SCAN = 0x00_00_01_4D;
        }
    };
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Shift256 {
    Left = 0x0145,
    Right = 0x0146,
    Arithmetic = 0x0147,
    LeftImmediate = 0x0148,
    RightImmediate = 0x0149,
}

impl Shift256 {
    pub const fn from_code(code: u32) -> Option<Self> {
        Some(match code {
            0x0145 => Self::Left,
            0x0146 => Self::Right,
            0x0147 => Self::Arithmetic,
            0x0148 => Self::LeftImmediate,
            0x0149 => Self::RightImmediate,
            _ => return None,
        })
    }

    pub const fn scalar(self) -> bool {
        matches!(self, Self::LeftImmediate | Self::RightImmediate)
    }

    pub const fn left(self) -> bool {
        matches!(self, Self::Left | Self::LeftImmediate)
    }

    pub fn amount(self, arg: u32, words: &[u32; 8]) -> u32 {
        if self.scalar() {
            arg.min(256)
        } else if words[0] >= 256 || words[1..].iter().any(|&word| word != 0) {
            256
        } else {
            words[0]
        }
    }

    pub fn destination(self, value: &[u32; 8], amount: u32) -> [u32; 8] {
        let fill = if self == Self::Arithmetic && value[7] >> 31 != 0 { u32::MAX } else { 0 };
        if amount >= 256 {
            return [fill; 8];
        }
        let word = (amount >> 5) as usize;
        let bits = amount & 31;
        if self.left() {
            core::array::from_fn(|i| {
                let Some(index) = i.checked_sub(word) else {
                    return 0;
                };
                let part = value[index] << bits;
                if bits == 0 || index == 0 {
                    part
                } else {
                    part | (value[index - 1] >> (32 - bits))
                }
            })
        } else {
            let at = |i: usize| value.get(i).copied().unwrap_or(fill);
            core::array::from_fn(|i| {
                let index = i + word;
                let part = at(index) >> bits;
                if bits == 0 {
                    part
                } else {
                    part | (at(index + 1) << (32 - bits))
                }
            })
        }
    }
}

// Reserved dispatch bytes reserve every selector with that low byte.
const RESERVED_DISPATCH_IDS: [u8; 6] = [0x07, 0x08, 0x0c, 0x1c, 0x2e, 0x30];

/// Decode a guest selector and its separate immediate, when the syscall carries one.
pub fn decode_syscall(raw: u32) -> Option<(u32, u16)> {
    let base = raw & u16::MAX as u32;
    if matches!(base, SECP256K1_RECOVER | RLP_BRANCH_SCAN) {
        let immediate = (raw >> 16) as u16;
        return (immediate <= 1).then_some((base, immediate));
    }
    if base == UINT256_DIVREM {
        let immediate = (raw >> 16) as u16;
        return (immediate <= 4).then_some((base, immediate));
    }
    if base == REVERSE_COPY32 {
        let immediate = (raw >> 16) as u16;
        return (immediate <= 31).then_some((base, immediate));
    }
    if matches!(base, KECCAK256_SHORT | KECCAK256_FINAL | MEMCPY_STREAM_IMM) {
        return Some((base, (raw >> 16) as u16));
    }
    valid_selector(raw).then_some((raw, 0))
}

/// The projected DIVREM writes only the operation selected by the EVM caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DivRemProjection {
    pub dst_is_dividend: bool,
    pub remainder: bool,
}

impl DivRemProjection {
    pub const fn encode(self) -> u16 {
        1 + 2 * (self.dst_is_dividend as u16) + (self.remainder as u16)
    }

    pub fn decode(immediate: u16) -> Option<Self> {
        (1..=4).contains(&immediate).then(|| Self {
            dst_is_dividend: (immediate - 1) & 2 != 0,
            remainder: (immediate - 1) & 1 != 0,
        })
    }
}

#[test]
fn divrem_projection_round_trip() {
    for immediate in 1..=4 {
        assert_eq!(DivRemProjection::decode(immediate).unwrap().encode(), immediate);
    }
}

/// Return the side and value of a zero or one operand of MUL_LO.
pub fn short_mul_operand(lhs: &[u32], rhs: &[u32]) -> Option<(bool, u32)> {
    let scalar = |limbs: &[u32]| {
        (limbs[0] <= 1 && limbs[1..].iter().all(|&word| word == 0)).then_some(limbs[0])
    };
    scalar(rhs).map(|value| (false, value)).or_else(|| scalar(lhs).map(|value| (true, value)))
}

macro_rules! define_constants {
    ($($name:ident = $value:expr;)*) => {
        $(#[doc = concat!("Encoded `", stringify!($name), "` ECALL selector; see the module's register and byte-layout contract.")]
        pub const $name: u32 = $value;)*

        /// Ordered syscall table used by contract tests and tooling.
        pub const SYSCALL_TABLE: &[(&str, u32)] = &[
            $((stringify!($name), $value),)*
        ];

        fn valid_selector(code: u32) -> bool {
            matches!(code, $($name)|*)
        }
    };
}

crate::for_each_syscall!(define_constants);

/// Operations on two distinct aligned 32-byte objects, or one object for IsZero.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Aligned256 {
    Swap = UINT256_SWAP,
    Add = UINT256_ADD,
    ReverseSub = UINT256_REVERSE_SUB,
    Lt = UINT256_LT,
    Gt = UINT256_GT,
    Slt = UINT256_SLT,
    Sgt = UINT256_SGT,
    Eq = UINT256_EQ,
    IsZero = UINT256_IS_ZERO,
}

impl Aligned256 {
    pub const fn from_code(code: u32) -> Option<Self> {
        Some(match code {
            UINT256_SWAP => Self::Swap,
            UINT256_ADD => Self::Add,
            UINT256_REVERSE_SUB => Self::ReverseSub,
            UINT256_LT => Self::Lt,
            UINT256_GT => Self::Gt,
            UINT256_SLT => Self::Slt,
            UINT256_SGT => Self::Sgt,
            UINT256_EQ => Self::Eq,
            UINT256_IS_ZERO => Self::IsZero,
            _ => return None,
        })
    }

    pub fn destination(self, dst: &[u32; 8], src: &[u32; 8]) -> [u32; 8] {
        let mut result = [0; 8];
        match self {
            Self::Swap => return *src,
            Self::Add | Self::ReverseSub => {
                let mut carry = u64::from(self == Self::ReverseSub);
                for i in 0..8 {
                    let rhs = if self == Self::Add { dst[i] } else { !dst[i] };
                    let sum = u64::from(src[i]) + u64::from(rhs) + carry;
                    carry = sum >> 32;
                    result[i] = sum as u32;
                }
            }
            Self::Lt | Self::Gt | Self::Slt | Self::Sgt => {
                let order = if matches!(self, Self::Slt | Self::Sgt) {
                    (src[7] as i32)
                        .cmp(&(dst[7] as i32))
                        .then_with(|| src[..7].iter().rev().cmp(dst[..7].iter().rev()))
                } else {
                    src.iter().rev().cmp(dst.iter().rev())
                };
                result[0] = u32::from(if matches!(self, Self::Lt | Self::Slt) {
                    order.is_lt()
                } else {
                    order.is_gt()
                });
            }
            Self::Eq => result[0] = u32::from(dst == src),
            Self::IsZero => result[0] = u32::from(*dst == [0; 8]),
        }
        result
    }
}

const _: () = {
    let mut syscall = 0;
    while syscall < SYSCALL_TABLE.len() {
        let id = SYSCALL_TABLE[syscall].1 as u8;
        let mut reserved = 0;
        while reserved < RESERVED_DISPATCH_IDS.len() {
            assert!(id != RESERVED_DISPATCH_IDS[reserved], "reserved syscall dispatch ID");
            reserved += 1;
        }
        syscall += 1;
    }
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn syscall_numbers_are_unique() {
        for (index, (_, code)) in SYSCALL_TABLE.iter().enumerate() {
            assert!(!SYSCALL_TABLE[..index].iter().any(|(_, previous)| previous == code));
        }
    }
}
