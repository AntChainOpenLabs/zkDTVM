use curves::{
    params::FieldParameters,
    weierstrass::{
        bls12_381::Bls12381Parameters, bn254::Bn254Parameters, secp256k1::Secp256k1Parameters,
        secp256r1::Secp256r1Parameters, SwCurve, WeierstrassParameters,
    },
    AffinePoint, BigUint, One, Zero,
};

// Fermat inversion is a test oracle for the inherited affine arithmetic on canonical inputs.
fn reference<E: WeierstrassParameters>(
    p: &AffinePoint<SwCurve<E>>,
    q: Option<&AffinePoint<SwCurve<E>>>,
) -> AffinePoint<SwCurve<E>> {
    let m = E::BaseField::modulus();
    let (n, d, other_x) = match q {
        Some(q) => ((&m + &q.y - &p.y) % &m, (&m + &q.x - &p.x) % &m, &q.x),
        None => ((&p.x * &p.x * 3u32 + E::a_int()) % &m, (&p.y * 2u32) % &m, &p.x),
    };
    let slope = n * d.modpow(&(&m - 2u32), &m) % &m;
    let x = (&slope * &slope + &m + &m - &p.x - other_x) % &m;
    let y = (slope * (&m + &p.x - &x) + &m - &p.y) % &m;
    AffinePoint::new(x, y)
}

fn normal_and_raw<E: WeierstrassParameters>() {
    let p = SwCurve::<E>::generator();
    let doubled = reference(&p, None);
    assert_eq!(p.sw_double().to_words_le(), doubled.to_words_le());
    assert_eq!(p.sw_add(&doubled).to_words_le(), reference(&p, Some(&doubled)).to_words_le());
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| p.sw_add(&p))).is_err());

    let same_x = AffinePoint::new(p.x.clone(), &p.y + 1u32);
    assert_eq!(p.sw_add(&same_x).to_words_le(), reference(&p, Some(&same_x)).to_words_le());
    let y_zero = AffinePoint::<SwCurve<E>>::new(p.x.clone(), BigUint::zero());
    assert_eq!(y_zero.sw_double().to_words_le(), reference(&y_zero, None).to_words_le());

    let signed_p = AffinePoint::<SwCurve<E>>::new(BigUint::zero(), E::BaseField::modulus() + 1u32);
    let signed_q = AffinePoint::new(BigUint::one(), BigUint::zero());
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| signed_p.sw_add(&signed_q)))
        .is_err());

    let width = E::BaseField::NB_LIMBS / 4;
    let oversized = AffinePoint::<SwCurve<E>>::new(
        (BigUint::one() << (32 * width)) + 7u32,
        BigUint::from(9u32),
    );
    let words = oversized.to_words_le();
    assert_eq!(words.len(), 2 * width);
    assert_eq!(words[0], 7);
    assert_eq!(words[width], 9);
    assert!(words[1..width].iter().chain(&words[width + 1..]).all(|&word| word == 0));
    let decoded = AffinePoint::<SwCurve<E>>::from_words_le(&words);
    assert_eq!(decoded.x, BigUint::from(7u32));
    assert_eq!(decoded.y, BigUint::from(9u32));
}

#[test]
fn host_weierstrass_contracts() {
    normal_and_raw::<Secp256k1Parameters>();
    normal_and_raw::<Secp256r1Parameters>();
    normal_and_raw::<Bn254Parameters>();
    normal_and_raw::<Bls12381Parameters>();
}
