//! Host evaluation of the closed guest oracle protocol.

use abi::OracleId;

type Frames = [Option<Vec<u8>>; 3];

/// At most three frames in guest read order.
pub type OracleFrames = core::iter::Flatten<core::array::IntoIter<Option<Vec<u8>>, 3>>;

fn frames<const N: usize>(items: [Vec<u8>; N]) -> Frames {
    const { assert!(N <= 3) };
    let mut items = items.into_iter();
    core::array::from_fn(|_| items.next())
}

pub fn eval_oracle(id: OracleId, payload: &[u8]) -> Result<OracleFrames, String> {
    use self::bn254::{base, extension, inverse, sqrt};
    use ark_bn254::{Fq, Fq2, Fr};

    let reply = match id {
        OracleId::FpInverse => fp_ops::inverse(payload),
        OracleId::FpSqrt => fp_ops::sqrt(payload),
        OracleId::PairingFinalExp => pairing::final_exp(payload),
        OracleId::Bls12381FpSqrt => bls::sqrt(payload),
        OracleId::Bls12381FpInverse => bls::inverse(payload),
        OracleId::Bn254FrInverse => [bn254::decode::<Fr>(payload).and_then(inverse), None, None],
        OracleId::Bn254FqInverse => [base(payload).and_then(inverse), None, None],
        OracleId::Bn254FqSqrt => [base(payload).and_then(|x| sqrt(x, Fq::from(3u64))), None, None],
        OracleId::Bn254Fq2Inverse => [extension(payload).and_then(inverse), None, None],
        OracleId::Bn254Fq2Sqrt => [
            extension(payload).and_then(|x| sqrt(x, Fq2::new(2u64.into(), 1u64.into()))),
            None,
            None,
        ],
    };
    if reply[0].is_none() {
        return Err(format!("invalid {id:?} oracle input"));
    }
    Ok(reply.into_iter().flatten())
}

mod bn254 {
    use ark_bn254::{Fq, Fq2};
    use ark_ff::{BigInt, BigInteger, Field, PrimeField};

    pub(super) fn decode<F: PrimeField<BigInt = BigInt<4>>>(payload: &[u8]) -> Option<F> {
        let (words, tail) = payload.as_chunks::<8>();
        let limbs: &[[u8; 8]; 4] = words.try_into().ok()?;
        if !tail.is_empty() {
            return None;
        }
        F::from_bigint(BigInt(limbs.map(u64::from_le_bytes)))
    }

    pub(super) fn base(payload: &[u8]) -> Option<Fq> {
        decode(payload)
    }

    pub(super) fn extension(payload: &[u8]) -> Option<Fq2> {
        let (c0, c1) = payload.split_at_checked(32)?;
        Some(Fq2::new(base(c0)?, base(c1)?))
    }

    pub(super) fn inverse<F: Field>(x: F) -> Option<Vec<u8>> {
        x.inverse().map(encode)
    }

    pub(super) fn sqrt<F: Field>(x: F, nqr: F) -> Option<Vec<u8>> {
        let (root, status) = match x.sqrt() {
            Some(root) => (root, 1),
            None => ((x * nqr).sqrt()?, 0),
        };
        let mut bytes = encode(root);
        bytes.push(status);
        Some(bytes)
    }

    fn encode<F: Field>(x: F) -> Vec<u8> {
        x.to_base_prime_field_elements()
            .flat_map(|coefficient| coefficient.into_bigint().to_bytes_le())
            .collect()
    }
}

mod fp_ops {
    use super::{frames, Frames};
    use crate::fixed_uint::FixedUint;

    fn fixed_inverse<const W: usize>(buf: &[u8], len: usize) -> Frames {
        let element = FixedUint::<W>::from_be_bytes(&buf[..len]);
        let modulus = FixedUint::from_be_bytes(&buf[len..]);
        if element == FixedUint::ZERO || modulus.cmp(&FixedUint::small(2)).is_lt() {
            return frames([]);
        }
        frames([element.pow_mod(modulus.sub_small(2), modulus).to_be_bytes(len)])
    }

    fn fixed_sqrt<const W: usize>(buf: &[u8], len: usize) -> Frames {
        let element = FixedUint::<W>::from_be_bytes(&buf[..len]);
        let modulus = FixedUint::from_be_bytes(&buf[len..2 * len]);
        let nqr = FixedUint::from_be_bytes(&buf[2 * len..]);
        if modulus.cmp(&FixedUint::small(2)).is_lt()
            || !element.cmp(&modulus).is_lt()
            || !nqr.cmp(&modulus).is_lt()
            || nqr == FixedUint::ZERO
        {
            return frames([]);
        }
        if element == FixedUint::ZERO {
            return frames([vec![1], vec![0; len]]);
        }
        if let Some(root) = fixed_root(element, modulus, nqr) {
            frames([vec![1], root.to_be_bytes(len)])
        } else if let Some(root) = fixed_root(element.mul_mod(nqr, modulus), modulus, nqr) {
            frames([vec![0], root.to_be_bytes(len)])
        } else {
            frames([])
        }
    }

    fn fixed_root<const W: usize>(
        element: FixedUint<W>,
        modulus: FixedUint<W>,
        nqr: FixedUint<W>,
    ) -> Option<FixedUint<W>> {
        let one = FixedUint::ONE;
        if modulus.0[0] % 4 == 3 {
            let exponent = modulus.shift_right(2).add_mod(one, modulus);
            let root = element.pow_mod(exponent, modulus);
            return (root.mul_mod(root, modulus) == element).then_some(root);
        }
        let mut q = modulus.sub_small(1);
        if element == FixedUint::ZERO || element.pow_mod(q.shift_right(1), modulus) != one {
            return None;
        }
        let mut m = 0;
        while q.0[0] & 1 == 0 {
            q = q.shift_right(1);
            m += 1;
        }
        let mut c = nqr.pow_mod(q, modulus);
        let mut root = element.pow_mod(q.shift_right(1).add_mod(one, modulus), modulus);
        let mut t = element.pow_mod(q, modulus);
        while t != one {
            let mut i = 0;
            let mut power = t;
            while power != one {
                power = power.mul_mod(power, modulus);
                i += 1;
                if i >= m {
                    return None;
                }
            }
            let mut b = c;
            for _ in 0..m - i - 1 {
                b = b.mul_mod(b, modulus);
            }
            root = root.mul_mod(b, modulus);
            c = b.mul_mod(b, modulus);
            t = t.mul_mod(c, modulus);
            m = i;
        }
        Some(root)
    }

    /// Compute the inverse of a field element.
    ///
    /// # Arguments:
    /// * `buf` - The buffer containing the data needed to compute the inverse.
    ///     - [ len || Element || Modulus ]
    ///     - len is the u32 length of the element and modulus in big endian.
    ///     - Element is the field element to compute the inverse of, interpreted as a big endian
    ///       integer of `len` bytes.
    ///
    /// # Returns:
    /// One `len`-byte big-endian chunk containing the inverse.
    ///
    /// An invalid input or noninvertible element returns an empty frame sequence.
    pub fn inverse(buf: &[u8]) -> Frames {
        if buf.len() < 4 {
            return frames([]);
        }
        let len: usize = u32::from_be_bytes(buf[0..4].try_into().unwrap()) as usize;
        if buf.len() != 4 + 2 * len {
            return frames([]);
        }

        let buf = &buf[4..];
        if len <= 32 {
            return fixed_inverse::<4>(buf, len);
        }
        if len <= 48 {
            return fixed_inverse::<6>(buf, len);
        }
        frames([])
    }

    /// Compute the square root of a field element.
    ///
    /// # Arguments:
    /// * `buf` - The buffer containing the data needed to compute the square root.
    ///     - [ len || Element || Modulus || NQR ]
    ///     - len is the length of the element, modulus, and nqr in big endian.
    ///     - Element is the field element to compute the square root of, interpreted as a big
    ///       endian integer of `len` bytes.
    ///     - Modulus is the modulus of the field, interpreted as a big endian integer of `len`
    ///       bytes.
    ///     - NQR is the non-quadratic residue of the field, interpreted as a big endian integer of
    ///       `len` bytes.
    ///
    /// # Assumptions
    /// - NQR is a non-quadratic residue of the field.
    ///
    /// # Returns:
    /// Two chunks: a one-byte status and `len` big-endian root bytes.
    ///
    /// If the status is 0, this is the root of NQR * element.
    /// If the status is 1, this is the root of element.
    ///
    /// An invalid length or noncanonical input returns an empty frame sequence.
    ///
    /// Zero is valid and returns status 1 followed by `len` zero bytes.
    pub fn sqrt(buf: &[u8]) -> Frames {
        if buf.len() < 4 {
            return frames([]);
        }
        let len: usize = u32::from_be_bytes(buf[0..4].try_into().unwrap()) as usize;
        if buf.len() != 4 + 3 * len {
            return frames([]);
        }

        let buf = &buf[4..];
        if len <= 32 {
            return fixed_sqrt::<4>(buf, len);
        }
        if len <= 48 {
            return fixed_sqrt::<6>(buf, len);
        }
        frames([])
    }

    #[cfg(test)]
    mod test {
        use super::*;
        use crate::BigUint;
        use std::str::FromStr;

        #[test]
        fn test_fixed_sqrt() {
            // The modulus of the secp256k1 base field.
            let p = BigUint::from_str(
                "115792089237316195423570985008687907853269984665640564039457584007908834671663",
            )
            .unwrap();
            let nqr = BigUint::from_str("3").unwrap();
            let large_element = &p - BigUint::from(u16::MAX);
            let square = &large_element * &large_element % &p;

            let fixed = |x: &BigUint| FixedUint::<4>::from_be_bytes(&x.to_bytes_be());
            for (element, expected) in [
                (BigUint::from(2u64), true),
                (BigUint::from(3u64), false),
                (BigUint::from(4u64), true),
                (square, true),
            ] {
                let result = fixed_root(fixed(&element), fixed(&p), fixed(&nqr))
                    .map(|root| BigUint::from_bytes_be(&root.to_be_bytes(32)));
                if expected {
                    let root = result.unwrap();
                    assert_eq!((&root * &root) % &p, element);
                } else {
                    assert!(result.is_none());
                }
            }

            let p17 = BigUint::from(17u64);
            for (x, expected) in [(4u64, true), (5u64, false), (9u64, true)] {
                let result =
                    fixed_root(FixedUint::<4>::small(x), FixedUint::small(17), FixedUint::small(3))
                        .map(|root| BigUint::from_bytes_be(&root.to_be_bytes(1)));
                if expected {
                    let root = result.unwrap();
                    assert_eq!((&root * &root) % &p17, BigUint::from(x));
                } else {
                    assert!(result.is_none());
                }
            }
        }
    }
}

mod bls {
    use super::{frames, Frames};
    use ark_bls12_381::Fq;
    use ark_ff::{BigInt, BigInteger, Field, PrimeField};

    /// Retain the oracle's exact square-root choice, x^((p + 1) / 4).
    const SQRT_EXPONENT: [u64; 6] = {
        let mut limbs = Fq::MODULUS.0;
        // The low limb ends in 0xAAAB, so incrementing it cannot carry.
        limbs[0] += 1;
        let mut i = 0;
        while i < 5 {
            limbs[i] = (limbs[i] >> 2) | (limbs[i + 1] << 62);
            i += 1;
        }
        limbs[5] >>= 2;
        limbs
    };

    fn encode(x: Fq) -> Vec<u8> {
        x.into_bigint().to_bytes_be()
    }

    pub fn sqrt(buf: &[u8]) -> Frames {
        if buf.len() != 48 {
            return frames([]);
        }
        let raw = BigInt(std::array::from_fn(|i| {
            let at = 8 * (5 - i);
            u64::from_be_bytes(buf[at..at + 8].try_into().unwrap())
        }));
        if let Some(element) = Fq::from_bigint(raw) {
            let root = element.pow(SQRT_EXPONENT);
            if root.square() == element {
                return frames([vec![1], encode(root)]);
            }
        }

        // The raw comparison reports noncanonical
        // inputs as status zero even when their reduction is a square.
        let qr = Fq::from(2u64) * Fq::from_be_bytes_mod_order(buf);
        frames([vec![0], encode(qr.pow(SQRT_EXPONENT))])
    }

    pub fn inverse(buf: &[u8]) -> Frames {
        if buf.len() != 48 || buf.iter().all(|&byte| byte == 0) {
            return frames([]);
        }
        let field = Fq::from_be_bytes_mod_order(buf);
        let inverse = field.inverse().unwrap_or_default();
        frames([encode(inverse)])
    }
}

mod pairing {
    use super::{frames, Frames};
    use ark_ff::{
        AdditiveGroup, BigInt, BigInteger, CyclotomicMultSubgroup, Field, Fp12, Fp12Config, Fp2,
        Fp2Config, Fp6, Fp6Config, PrimeField,
    };
    use num::{BigUint, One, Zero};
    use std::sync::LazyLock;

    struct Exponents {
        lambda: Vec<u64>,
        inverse: Vec<u64>,
    }

    impl Exponents {
        fn new<F: PrimeField, R: PrimeField>(lambda: impl FnOnce(&BigUint) -> BigUint) -> Self {
            let modulus = BigUint::from_bytes_le(&F::MODULUS.to_bytes_le());
            let order = BigUint::from_bytes_le(&R::MODULUS.to_bytes_le());
            let p2 = &modulus * &modulus;
            let subgroup = (&p2 * &p2 - &p2 + BigUint::one()) / order;
            let lambda = lambda(&modulus);
            let inverse = lambda.modinv(&subgroup).expect("pairing certificate exponent");
            Self { lambda: lambda.to_u64_digits(), inverse: inverse.to_u64_digits() }
        }
    }

    static BN: LazyLock<Exponents> = LazyLock::new(|| {
        Exponents::new::<ark_bn254::Fq, ark_bn254::Fr>(|p| {
            let p2 = p * p;
            &p2 * p - p2 + p + BigUint::from(6u128 * 4_965_661_367_192_848_881 + 2)
        })
    });
    static BLS: LazyLock<Exponents> = LazyLock::new(|| {
        Exponents::new::<ark_bls12_381::Fq, ark_bls12_381::Fr>(|p| {
            p + BigUint::from(0xd201_0000_0001_0000u64)
        })
    });

    type Base<P> = <<<P as Fp12Config>::Fp6Config as Fp6Config>::Fp2Config as Fp2Config>::Fp;

    fn certificate<P: Fp12Config, const LIMBS: usize>(
        bytes: &[u8],
        exponents: &Exponents,
    ) -> Option<Vec<u8>>
    where
        Base<P>: PrimeField<BigInt = BigInt<LIMBS>>,
    {
        let width = LIMBS * size_of::<u64>();
        if bytes.len() != 12 * width {
            return None;
        }
        let mut coefficients = [Base::<P>::ZERO; 12];
        for (value, bytes) in coefficients.iter_mut().zip(bytes.chunks_exact(width)) {
            let limbs = core::array::from_fn(|i| {
                let offset = i * size_of::<u64>();
                u64::from_le_bytes(bytes[offset..offset + size_of::<u64>()].try_into().unwrap())
            });
            *value = Base::<P>::from_bigint(BigInt(limbs))?;
        }
        let [a, b, c, d, e, f, g, h, i, j, k, l] = coefficients;
        let easy = Fp12::<P>::new(
            Fp6::new(Fp2::new(a, b), Fp2::new(c, d), Fp2::new(e, f)),
            Fp6::new(Fp2::new(g, h), Fp2::new(i, j), Fp2::new(k, l)),
        );
        if easy.is_zero() || easy.frobenius_map(4) * easy != easy.frobenius_map(2) {
            return None;
        }
        let root = easy.cyclotomic_exp(&exponents.inverse);
        if root.cyclotomic_exp(&exponents.lambda) != easy {
            return None;
        }

        let mut encoded = Vec::with_capacity(12 * width);
        for half in [root.c0, root.c1] {
            for pair in [half.c0, half.c1, half.c2] {
                for value in [pair.c0, pair.c1] {
                    for limb in value.into_bigint().0 {
                        encoded.extend_from_slice(&limb.to_le_bytes());
                    }
                }
            }
        }
        Some(encoded)
    }

    pub fn final_exp(request: &[u8]) -> Frames {
        let result = match request.split_first() {
            Some((&0, bytes)) => certificate::<ark_bn254::Fq12Config, 4>(bytes, &BN),
            Some((&1, bytes)) => certificate::<ark_bls12_381::Fq12Config, 6>(bytes, &BLS),
            _ => None,
        };
        match result {
            Some(root) => frames([vec![1], root]),
            None => frames([vec![0]]),
        }
    }
}
