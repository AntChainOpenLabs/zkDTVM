use crate::{
    io::{hint_oracle, read_slice},
    syscall_bls12381_add, syscall_bls12381_double, syscall_bls12381_fp_addmod,
    syscall_bls12381_fp_mulmod, syscall_bls12381_fp_submod,
    utils::{AffinePoint, WeierstrassAffinePoint, WeierstrassPoint},
    OracleId,
};

/// The number of limbs in [Bls12381Point].
pub const N: usize = 24;

/// A point on the BLS12-381 curve.
#[derive(Copy, Clone, Debug)]
#[repr(align(4))]
pub struct Bls12381Point(pub WeierstrassPoint<N>);

impl WeierstrassAffinePoint<N> for Bls12381Point {
    fn infinity() -> Self {
        Self(WeierstrassPoint::Infinity)
    }

    fn is_infinity(&self) -> bool {
        matches!(self.0, WeierstrassPoint::Infinity)
    }
}

impl AffinePoint<N> for Bls12381Point {
    const GENERATOR: Self = Self(WeierstrassPoint::Affine([
        3676489403, 4214943754, 4185529071, 1817569343, 387689560, 2706258495, 2541009157,
        3278408783, 1336519695, 647324556, 832034708, 401724327, 1187375073, 212476713, 2726857444,
        3493644100, 738505709, 14358731, 3587181302, 4243972245, 1948093156, 2694721773,
        3819610353, 146011265,
    ]));

    fn new(limbs: [u32; N]) -> Self {
        Self(WeierstrassPoint::Affine(limbs))
    }

    fn identity() -> Self {
        Self::infinity()
    }

    fn is_identity(&self) -> bool {
        self.is_infinity()
    }

    fn limbs_ref(&self) -> &[u32; N] {
        match &self.0 {
            WeierstrassPoint::Infinity => panic!("Infinity point has no limbs"),
            WeierstrassPoint::Affine(limbs) => limbs,
        }
    }

    fn limbs_mut(&mut self) -> &mut [u32; N] {
        match &mut self.0 {
            WeierstrassPoint::Infinity => panic!("Infinity point has no limbs"),
            WeierstrassPoint::Affine(limbs) => limbs,
        }
    }

    fn add_assign(&mut self, other: &Self) {
        let a = self.limbs_mut();
        let b = other.limbs_ref();
        unsafe { syscall_bls12381_add(a, b) };
    }

    fn complete_add_assign(&mut self, other: &Self) {
        self.weierstrass_add_assign(other);
    }

    fn double(&mut self) {
        match &mut self.0 {
            WeierstrassPoint::Infinity => (),
            WeierstrassPoint::Affine(limbs) => unsafe { syscall_bls12381_double(limbs) },
        }
    }
}

/// Decode a compressed BE BLS12-381 key into x || y, each 48 bytes in BE order.
/// Bit 5 selects the lexicographically larger y root.
pub fn decompress_pubkey(compressed_key: &[u8; 48]) -> [u8; 96] {
    use abi::consts::{bytes_to_words_le, words_to_bytes_le, BLS12381_BASE_FIELD_MODULUS};

    fn decode(mut value: [u8; 48]) -> [u32; 12] {
        value.reverse();
        bytes_to_words_le(&value)
    }

    fn encode(words: &[u32; 12]) -> [u8; 48] {
        let mut bytes = words_to_bytes_le(words);
        bytes.reverse();
        bytes
    }

    let mut modulus = BLS12381_BASE_FIELD_MODULUS;
    modulus.reverse();
    let mut x = *compressed_key;
    assert_eq!(x[0] & 0xc0, 0x80, "expected finite compressed BLS12-381 G1 pubkey");
    let sign = x[0] & 0x20 != 0;
    x[0] &= 0x1f;
    assert!(x < modulus, "noncanonical BLS12-381 x coordinate");

    let x_words = decode(x);
    let mut rhs = x_words;
    unsafe { syscall_bls12381_fp_mulmod(rhs.as_mut_ptr(), x_words.as_ptr()) };
    unsafe { syscall_bls12381_fp_mulmod(rhs.as_mut_ptr(), x_words.as_ptr()) };
    let mut four = [0u32; 12];
    four[0] = 4;
    unsafe { syscall_bls12381_fp_addmod(rhs.as_mut_ptr(), four.as_ptr()) };

    hint_oracle(OracleId::Bls12381FpSqrt, &encode(&rhs));
    assert_eq!(read_slice(), [1], "invalid BLS12-381 square-root status");
    let mut y: [u8; 48] = read_slice().try_into().expect("BLS12-381 root length");
    assert!(y < modulus, "noncanonical BLS12-381 y coordinate");
    let y_words = decode(y);
    let mut squared = y_words;
    unsafe { syscall_bls12381_fp_mulmod(squared.as_mut_ptr(), y_words.as_ptr()) };
    assert_eq!(squared, rhs, "invalid BLS12-381 square root");
    if y_words == [0; 12] {
        assert!(!sign, "zero root has no sign");
    } else {
        let mut negative = [0u32; 12];
        unsafe { syscall_bls12381_fp_submod(negative.as_mut_ptr(), y_words.as_ptr()) };
        let negative = encode(&negative);
        if (y > negative) != sign {
            y = negative;
        }
    }
    let mut result = [0u8; 96];
    result[..48].copy_from_slice(&x);
    result[48..].copy_from_slice(&y);
    result
}
