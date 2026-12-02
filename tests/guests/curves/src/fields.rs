use crate::word_array::{from_words, to_words};
use ruint::Uint;
use zkdtvm_guest::*;

type Operation = unsafe extern "C" fn(*mut u32, *const u32);

fn check<const BITS: usize, const LIMBS: usize, const WORDS: usize, const PAIR: usize>(
    modulus: Uint<BITS, LIMBS>,
    fp: [Operation; 3],
    fp2: [Operation; 3],
) {
    let one = Uint::ONE;
    let two = one + one;
    let three = two + one;
    let cases = [Uint::ZERO, one, modulus - one, modulus - two, modulus / two, modulus / three];
    let add = |a: Uint<BITS, LIMBS>, b| a.add_mod(b, modulus);
    let sub = |a: Uint<BITS, LIMBS>, b| a.add_mod(modulus - b, modulus);
    let mul = |a: Uint<BITS, LIMBS>, b| a.mul_mod(b, modulus);
    for (i, a) in cases.into_iter().enumerate() {
        let b = cases[(i + 1) % cases.len()];
        let lhs: [u32; WORDS] = to_words(a);
        let rhs: [u32; WORDS] = to_words(b);
        for (op, expected) in fp.into_iter().zip([add(a, b), sub(a, b), mul(a, b)]) {
            let mut actual = lhs;
            unsafe { op(actual.as_mut_ptr(), rhs.as_ptr()) };
            assert_eq!(from_words(&actual), expected);
        }
        let c = cases[(i + 2) % cases.len()];
        let d = cases[(i + 3) % cases.len()];
        let mut left = [0; PAIR];
        left[..WORDS].copy_from_slice(&lhs);
        left[WORDS..].copy_from_slice(&rhs);
        let mut right = [0; PAIR];
        right[..WORDS].copy_from_slice(&to_words::<BITS, LIMBS, WORDS>(c));
        right[WORDS..].copy_from_slice(&to_words::<BITS, LIMBS, WORDS>(d));
        let expected = [
            [add(a, c), add(b, d)],
            [sub(a, c), sub(b, d)],
            [sub(mul(a, c), mul(b, d)), add(mul(a, d), mul(b, c))],
        ];
        for (op, [real, imag]) in fp2.into_iter().zip(expected) {
            let mut actual = left;
            unsafe { op(actual.as_mut_ptr(), right.as_ptr()) };
            assert_eq!(from_words(&actual[..WORDS]), real);
            assert_eq!(from_words(&actual[WORDS..]), imag);
        }
    }
}

pub fn bn254() {
    let p = Uint::from_str_radix(
        "21888242871839275222246405745257275088696311157297823662689037894645226208583",
        10,
    )
    .unwrap();
    check::<256, 4, 8, 16>(
        p,
        [syscall_bn254_fp_addmod, syscall_bn254_fp_submod, syscall_bn254_fp_mulmod],
        [syscall_bn254_fp2_addmod, syscall_bn254_fp2_submod, syscall_bn254_fp2_mulmod],
    );
}

pub fn bls12381() {
    let p = Uint::from_str_radix(
        "4002409555221667393417789825735904156556882819939007885332058136124031650490837864442687629129015664037894272559787",
        10,
    )
    .unwrap();
    check::<384, 6, 12, 24>(
        p,
        [syscall_bls12381_fp_addmod, syscall_bls12381_fp_submod, syscall_bls12381_fp_mulmod],
        [syscall_bls12381_fp2_addmod, syscall_bls12381_fp2_submod, syscall_bls12381_fp2_mulmod],
    );
}
