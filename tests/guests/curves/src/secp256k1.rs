use crate::word_array::from_words;
use ruint::aliases::U256;
use zkdtvm_guest::{
    secp256k1::Secp256k1Point,
    syscalls::{
        syscall_secp256k1_double, syscall_secp256k1_recover, RecoveryInput, RecoveryOutput,
    },
    utils::AffinePoint,
};

// Fixed G, 2G and 3G answers, encoded as LE coordinate limbs.
const G: [u32; 16] = [
    0x16f81798, 0x59f2815b, 0x2dce28d9, 0x29bfcdb, 0xce870b07, 0x55a06295, 0xf9dcbbac, 0x79be667e,
    0xfb10d4b8, 0x9c47d08f, 0xa6855419, 0xfd17b448, 0xe1108a8, 0x5da4fbfc, 0x26a3c465, 0x483ada77,
];
const TWO_G: [u32; 16] = [
    0x5c709ee5, 0xabac09b9, 0x8cef3ca7, 0x5c778e4b, 0x95c07cd8, 0x3045406e, 0x41ed7d6d, 0xc6047f94,
    0x50cfe52a, 0x236431a9, 0x3266d0e1, 0xf7f63265, 0x466ceaee, 0xa3c58419, 0xa63dc339, 0x1ae168fe,
];
const THREE_G: [u32; 16] = [
    0xbce036f9, 0x8601f113, 0x836f99b0, 0xb531c845, 0xf89d5229, 0x49344f85, 0x9258c310, 0xf9308a01,
    0x84b8e672, 0x6cb9fd75, 0x34c2231b, 0x6500a999, 0x2a37f356, 0xfe337e6, 0x632de814, 0x388f7b0f,
];

pub fn main() {
    let x: U256 = from_words(&G[..8]);
    let y: U256 = from_words(&G[8..]);
    let input = RecoveryInput {
        digest: U256::ONE.to_be_bytes::<32>(),
        r: x.to_le_bytes::<32>(),
        s: (x + U256::ONE).to_le_bytes::<32>(),
    };
    let mut output = RecoveryOutput { point: [0; 64], success: 0 };
    // For digest 1, r = G.x and s = r + 1 recover G using its even y.
    unsafe { syscall_secp256k1_recover(&mut output, &input, false) };
    assert_eq!(output.success, 1);
    assert_eq!(output.point[..32], x.to_be_bytes::<32>());
    assert_eq!(output.point[32..], y.to_be_bytes::<32>());

    let mut doubled = G;
    unsafe { syscall_secp256k1_double(&mut doubled) };
    assert_eq!(doubled, TWO_G);
    let generator =
        Secp256k1Point::from_le_bytes(&G.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
    let mut product = generator;
    let mut scalar = [0; 8];
    scalar[0] = 3;
    product.mul_assign(&scalar);
    assert_eq!(product.limbs_ref(), &THREE_G);
    use zkdtvm_guest::utils::WeierstrassAffinePoint;
    let double = Secp256k1Point::from_le_bytes(
        &TWO_G.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>(),
    );
    let infinity = Secp256k1Point::infinity();
    for (left, right, expected) in [
        (infinity, infinity, infinity),
        (infinity, generator, generator),
        (generator, infinity, generator),
        (generator, generator, double),
    ] {
        let mut sum = left;
        sum.complete_add_assign(&right);
        assert_eq!(sum.is_infinity(), expected.is_infinity());
        if !expected.is_infinity() {
            assert_eq!(sum.limbs_ref(), expected.limbs_ref());
        }
    }
    let mut sum = generator;
    sum.add_assign(&double);
    assert_eq!(sum.limbs_ref(), &THREE_G);
    let mut complete = generator;
    complete.complete_add_assign(&double);
    assert_eq!(complete.limbs_ref(), &THREE_G);
    let modulus = U256::from_str_radix(
        "fffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2f",
        16,
    )
    .unwrap();
    let negative_y = modulus - from_words(&G[8..]);
    let mut negated = generator.to_le_bytes();
    negated[32..].copy_from_slice(&negative_y.to_le_bytes::<32>());
    let mut sum = generator;
    sum.complete_add_assign(&Secp256k1Point::from_le_bytes(&negated));
    assert!(sum.is_identity());
    let one = [1, 0, 0, 0, 0, 0, 0, 0];
    assert_eq!(
        Secp256k1Point::double_scalar_mul(&one, generator, &one, double).limbs_ref(),
        &THREE_G
    );
    let order = [
        0xd0364141, 0xbfd25e8c, 0xaf48a03b, 0xbaaedce6, 0xfffffffe, 0xffffffff, 0xffffffff,
        0xffffffff,
    ];
    for scalar in [[0; 8], order] {
        let mut product = generator;
        product.mul_assign(&scalar);
        assert!(product.is_identity());
        assert!(
            Secp256k1Point::double_scalar_mul(&scalar, generator, &[0; 8], double).is_identity()
        );
    }
}
