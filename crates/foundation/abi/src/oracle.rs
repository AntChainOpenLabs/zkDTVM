//! Closed guest oracle selectors and their argument encoding.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum OracleId {
    FpInverse = 1,
    FpSqrt = 2,
    // Selector 3 is reserved.
    PairingFinalExp = 4,
    Bls12381FpSqrt = 5,
    Bls12381FpInverse = 6,
    Bn254FrInverse = 7,
    Bn254FqInverse = 8,
    Bn254FqSqrt = 9,
    Bn254Fq2Inverse = 10,
    Bn254Fq2Sqrt = 11,
}

impl OracleId {
    pub const fn pack_arg0(self, input_len: u16) -> u32 {
        ((input_len as u32) << 8) | self as u32
    }

    pub const fn unpack_arg0(arg0: u32) -> Option<(Self, u16)> {
        if arg0 >> 24 != 0 {
            return None;
        }
        let id = match arg0 as u8 {
            1 => Self::FpInverse,
            2 => Self::FpSqrt,
            4 => Self::PairingFinalExp,
            5 => Self::Bls12381FpSqrt,
            6 => Self::Bls12381FpInverse,
            7 => Self::Bn254FrInverse,
            8 => Self::Bn254FqInverse,
            9 => Self::Bn254FqSqrt,
            10 => Self::Bn254Fq2Inverse,
            11 => Self::Bn254Fq2Sqrt,
            _ => return None,
        };
        Some((id, (arg0 >> 8) as u16))
    }
}
