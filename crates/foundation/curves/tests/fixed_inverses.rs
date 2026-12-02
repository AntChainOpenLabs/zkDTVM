use abi::OracleId;
use curves::{oracle::eval_oracle, params::FieldParameters};
use num::{BigUint, One};

#[test]
fn bls_inverse_frame_encoding() {
    let bm = curves::weierstrass::bls12_381::Bls12381BaseField::modulus();
    for value in [BigUint::one(), BigUint::from(17u32), bm.clone(), &bm + 1u32] {
        let mut bytes = value.to_bytes_be();
        let mut input = vec![0u8; 48 - bytes.len()];
        input.append(&mut bytes);
        let expected = value.modpow(&(&bm - 2u32), &bm).to_bytes_be();
        let mut padded = vec![0u8; 48 - expected.len()];
        padded.extend(expected);
        assert_eq!(
            eval_oracle(OracleId::Bls12381FpInverse, &input).unwrap().collect::<Vec<_>>(),
            vec![padded]
        );
    }
    assert!(eval_oracle(OracleId::Bls12381FpInverse, &[0u8; 48]).is_err());
}
