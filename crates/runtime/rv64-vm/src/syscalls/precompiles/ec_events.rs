#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use curves::CurveType;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn affine_256(
    curve: CurveType,
    p: &[u32; 16],
    q: Option<&[u32; 16]>,
) -> Option<[u32; 16]> {
    use crypto_bigint::{
        impl_modulus,
        modular::constant_mod::{Residue, ResidueParams},
        U256,
    };

    impl_modulus!(Bn254, U256, "30644e72e131a029b85045b68181585d97816a916871ca8d3c208c16d87cfd47");
    impl_modulus!(
        Secp256k1,
        U256,
        "fffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2f"
    );

    fn evaluate<M: ResidueParams<4>>(p: &[u32; 16], q: Option<&[u32; 16]>) -> Option<[u32; 16]> {
        // Noncanonical coordinates retain the generic syscall's raw integer semantics.
        let read = |words: &[u32]| {
            let n = U256::from_words(std::array::from_fn(|i| {
                u64::from(words[2 * i]) | (u64::from(words[2 * i + 1]) << 32)
            }));
            (n < M::MODULUS).then(|| Residue::<M, 4>::new(&n))
        };
        let (px, py) = (read(&p[..8])?, read(&p[8..])?);
        let (other_x, numerator, denominator) = if let Some(q) = q {
            let (qx, qy) = (read(&q[..8])?, read(&q[8..])?);
            if p == q {
                return None;
            }
            (qx, qy - py, qx - px)
        } else {
            let square = px.square();
            (px, square + square + square, py + py)
        };
        // Witness generation uses variable-time four-limb extended GCD.
        let inverse = ruint::aliases::U256::from_limbs(denominator.retrieve().to_words())
            .inv_mod(ruint::aliases::U256::from_limbs(M::MODULUS.to_words()))?;
        let slope = numerator * Residue::new(&U256::from_words(inverse.into_limbs()));
        let x = slope.square() - px - other_x;
        let y = slope * (px - x) - py;
        let [x, y] = [x, y].map(|n| n.retrieve().to_words());
        Some(std::array::from_fn(|i| {
            let limb = if i < 8 { x[i / 2] } else { y[(i - 8) / 2] };
            (limb >> (32 * (i % 2))) as u32
        }))
    }

    match curve {
        CurveType::Bn254 => evaluate::<Bn254>(p, q),
        CurveType::Secp256k1 => evaluate::<Secp256k1>(p, q),
        _ => None,
    }
}

#[cfg(test)]
#[path = "ec_events_tests.rs"]
mod tests;
