/// Guest affine encoding with N total u32 words: x then y, each N/2 little-endian words.
/// Raw constructors do not validate canonical coordinates, curve membership, or subgroup order.
pub trait AffinePoint<const N: usize>: Clone + Sized {
    /// The generator.
    const GENERATOR: Self;

    /// Wrap raw limbs without validating coordinates or curve membership.
    fn new(limbs: [u32; N]) -> Self;

    /// Creates a new [`AffinePoint`] that corresponds to the identity point.
    fn identity() -> Self;

    /// Borrow coordinate limbs; the infinity representation has no limbs and panics.
    fn limbs_ref(&self) -> &[u32; N];

    /// Returns a mutable reference to the limbs. If the point is the infinity point, this will
    /// panic.
    fn limbs_mut(&mut self) -> &mut [u32; N];

    /// Test the point type's identity representation.
    fn is_identity(&self) -> bool;

    /// Creates a point from exactly `N * 4` little-endian bytes, x followed by y.
    fn from_le_bytes(bytes: &[u8]) -> Self {
        assert_eq!(bytes.len(), N * 4, "invalid point encoding width");
        Self::new(core::array::from_fn(|i| {
            u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
        }))
    }

    /// Encodes the coordinates as little-endian bytes, x followed by y.
    fn to_le_bytes(&self) -> Vec<u8> {
        abi::consts::words_to_bytes_le_vec(self.limbs_ref())
    }

    /// Raw finite-point addition; Weierstrass operands require distinct x coordinates modulo p.
    fn add_assign(&mut self, other: &Self);

    /// Adds the given [`AffinePoint`] to `self`. Can be optionally overridden to use a different
    /// implementation of addition in multi-scalar multiplication, which is used in secp256k1
    /// recovery.
    fn complete_add_assign(&mut self, other: &Self) {
        self.add_assign(other);
    }

    /// Doubles `self`.
    fn double(&mut self);

    /// Multiply by exactly N/2 little-endian u32 scalar words; panics on another width.
    fn mul_assign(&mut self, scalar: &[u32]) {
        assert_eq!(scalar.len(), N / 2, "invalid scalar width");
        if self.is_identity() {
            return;
        }

        let mut res: Self = Self::identity();
        let mut temp = self.clone();

        for &words in scalar.iter() {
            for i in 0..32 {
                if (words >> i) & 1 == 1 {
                    res.complete_add_assign(&temp);
                }
                temp.double();
            }
        }

        *self = res;
    }

    /// Compute a_scalar * a + b_scalar * b; each LE scalar must contain exactly N/2 words.
    fn double_scalar_mul(a_scalar: &[u32], a: Self, b_scalar: &[u32], b: Self) -> Self {
        assert_eq!(a_scalar.len(), N / 2, "invalid first scalar width");
        assert_eq!(b_scalar.len(), N / 2, "invalid second scalar width");
        let mut res = Self::identity();
        // A shared high-to-low accumulator needs at most one double per bit for both scalars.
        for (&a_word, &b_word) in a_scalar.iter().zip(b_scalar).rev() {
            for bit in (0..32).rev() {
                if !res.is_identity() {
                    res.double();
                }
                if (a_word >> bit) & 1 != 0 {
                    res.complete_add_assign(&a);
                }
                if (b_word >> bit) & 1 != 0 {
                    res.complete_add_assign(&b);
                }
            }
        }
        res
    }
}

#[derive(Copy, Clone, Debug)]
/// Infinity or raw affine coordinates, using N/2 little-endian u32 words per coordinate.
pub enum WeierstrassPoint<const N: usize> {
    /// Identity without an affine coordinate encoding.
    Infinity,
    /// Unvalidated x || y coordinate words.
    Affine([u32; N]),
}

impl<const N: usize> WeierstrassPoint<N> {
    pub(crate) fn limbs_ref(&self) -> &[u32; N] {
        match self {
            Self::Infinity => panic!("Infinity point has no limbs"),
            Self::Affine(limbs) => limbs,
        }
    }

    pub(crate) fn limbs_mut(&mut self) -> &mut [u32; N] {
        match self {
            Self::Infinity => panic!("Infinity point has no limbs"),
            Self::Affine(limbs) => limbs,
        }
    }
}

/// A trait for affine points on Weierstrass curves.
pub trait WeierstrassAffinePoint<const N: usize>: AffinePoint<N> {
    /// The infinity point representation of the Weierstrass curve. Typically an enum variant.
    fn infinity() -> Self;

    /// Returns true if the point is the infinity point.
    fn is_infinity(&self) -> bool;

    /// Performs the complete addition of two [`AffinePoint`]'s on a Weierstrass curve.
    /// For an addition of two points P1 and P2, the cases are:
    ///     1. P1 is infinity
    ///     2. P2 is infinity
    ///     3. P1 equals P2
    ///     4. P1 is the negation of P2
    ///     5. Default addition.
    ///
    /// Implements the complete addition cases according to the
    /// [Zcash complete addition spec](https://zcash.github.io/halo2/design/gadgets/ecc/addition.html#complete-addition).
    fn weierstrass_add_assign(&mut self, other: &Self) {
        // Case 1: p1 is infinity.
        if self.is_infinity() {
            *self = other.clone();
            return;
        }

        // Case 2: p2 is infinity.
        if other.is_infinity() {
            return;
        }

        // Once it's known the points are not infinity, their limbs can be safely used.
        let p1 = self.limbs_mut();
        let p2 = other.limbs_ref();

        // Case 3: p1 equals p2.
        if p1 == p2 {
            self.double();
            return;
        }

        // Case 4: p1 is the negation of p2.
        // Note: If p1 and p2 are valid elliptic curve points, and p1.x == p2.x, that means that
        // either p1.y == p2.y or p1.y + p2.y == p. Because we are past Case 3, we know that p1.y !=
        // p2.y, so we can just check if p1.x == p2.x. Therefore, this implicitly checks that
        // p1.x == p2.x AND p1.y + p2.y == p without modular negation.
        if p1[..N / 2] == p2[..N / 2] {
            *self = Self::infinity();
            return;
        }

        // Case 5: Default addition.
        self.add_assign(other);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{bls12381::Bls12381Point, secp256k1::Secp256k1Point};

    fn coordinate_round_trip<P: AffinePoint<N>, const N: usize>() {
        let bytes = P::GENERATOR.to_le_bytes();
        assert_eq!(P::from_le_bytes(&bytes).limbs_ref(), P::GENERATOR.limbs_ref());
        let mut trailing = bytes;
        trailing.push(0);
        assert!(std::panic::catch_unwind(|| P::from_le_bytes(&trailing)).is_err());
    }

    #[test]
    fn fixed_width_point_encodings() {
        coordinate_round_trip::<Secp256k1Point, 16>();
        coordinate_round_trip::<Bls12381Point, 24>();
    }
}
