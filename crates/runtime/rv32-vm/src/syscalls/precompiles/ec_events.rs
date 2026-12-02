use curves::{params::FieldParameters, AffinePoint, CurveType, EllipticCurve};

use crate::syscalls::GuestCallContext;

#[cfg(test)]
#[path = "ec_events_tests.rs"]
mod tests;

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

/// Perform affine addition. It takes two pointers to memory locations, reads the points
/// from memory, adds them together, and writes the result back to the first memory location.
pub fn ec_add<E: EllipticCurve, C: GuestCallContext>(
    rt: &mut C,
    arg1: u32,
    arg2: u32,
    syscall_code: crate::syscalls::SyscallCode,
) -> Result<(), crate::RunError> {
    let p_ptr = arg1;
    let q_ptr = arg2;

    let num_words = E::BaseField::NB_LIMBS / 2;
    crate::memory::check_word_span(p_ptr, num_words)?;
    crate::memory::check_word_span(q_ptr, num_words)?;

    let p = rt.read_words_untraced(p_ptr, num_words);

    let q = rt.mr_slice(q_ptr, num_words);

    if p == q {
        return Err(crate::RunError::InvalidSyscallUsage(u64::from(syscall_code.syscall_id())));
    }

    let (fast, fallback) = {
        let fast: Option<[u32; 24]> = None;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let fast = if C::FIXED_WINDOW && E::CURVE_TYPE == CurveType::Bls12381 {
            super::fp381::affine(&p, Some(&q))
        } else {
            fast
        };
        (fast, || {
            let p_affine = AffinePoint::<E>::from_words_le(&p);
            let q_affine = AffinePoint::<E>::from_words_le(&q);
            E::try_ec_add(&p_affine, &q_affine).map(|point| point.to_words_le())
        })
    };

    let slow;
    let result = if let Some(points) = &fast {
        points.as_slice()
    } else {
        slow = fallback().ok_or_else(|| {
            crate::RunError::InvalidSyscallUsage(u64::from(syscall_code.syscall_id()))
        })?;
        slow.as_slice()
    };
    rt.mw_slice(p_ptr, result);
    rt.record_words(&[&p, &q, result]);
    Ok(())
}

/// Perform affine doubling.
///
/// It takes a pointer to a memory location, reads the point from memory, doubles it, and writes the
/// result back to the memory location.
pub fn ec_double<E: EllipticCurve, C: GuestCallContext>(
    rt: &mut C,
    arg1: u32,
    _: u32,
    syscall_code: crate::syscalls::SyscallCode,
) -> Result<(), crate::RunError> {
    let p_ptr = arg1;

    let num_words = E::BaseField::NB_LIMBS / 2;
    crate::memory::check_word_span(p_ptr, num_words)?;

    let p = rt.read_words_untraced(p_ptr, num_words);

    let (fast, fallback) = {
        let fast: Option<[u32; 24]> = None;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let fast = if C::FIXED_WINDOW && E::CURVE_TYPE == CurveType::Bls12381 {
            super::fp381::affine(&p, None)
        } else {
            fast
        };
        (fast, || {
            E::try_ec_double(&AffinePoint::<E>::from_words_le(&p)).map(|point| point.to_words_le())
        })
    };

    let slow;
    let result = if let Some(points) = &fast {
        points.as_slice()
    } else {
        slow = fallback().ok_or_else(|| {
            crate::RunError::InvalidSyscallUsage(u64::from(syscall_code.syscall_id()))
        })?;
        slow.as_slice()
    };
    rt.mw_slice(p_ptr, result);
    rt.record_words(&[&p, result]);
    Ok(())
}
