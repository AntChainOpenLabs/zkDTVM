//! Fixed vectors through the actual suite patches on the production guest target.
#![no_main]
zkdtvm_guest::entrypoint!(main);
use bn::Group;
use hex_literal::hex;
use sha3::{Digest, Keccak256};

fn check_bn() {
    let three = bn::Fq::from_str("3").unwrap();
    assert_eq!(three * three.inverse().unwrap(), bn::Fq::one());
    let g = bn::G1::one();
    assert_eq!(g + g, g * bn::Fr::from_str("2").unwrap());
    assert_eq!(g + (-g), bn::G1::zero());
    let p = bn::AffineG1::one();
    assert_eq!(p + (-p), bn::AffineG1::zero());
}

fn check_k256() {
    // RustCrypto k256's fixed recovery example, also checked against its encoded public key.
    let signature = k256::ecdsa::Signature::from_slice(&hex!(
        "46c05b6368a44b8810d79859441d819b8e7cdc8bfd371e35c53196f4bcacdb51
         35c7facce2a97b95eacba8a586d87b7958aaf8368ab29cee481f76e871dbd9cb"
    ))
    .unwrap();
    let digest = Keccak256::new_with_prefix(b"example message");
    let key = k256::ecdsa::VerifyingKey::recover_from_digest(
        digest.clone(),
        &signature,
        k256::ecdsa::RecoveryId::try_from(1u8).unwrap(),
    )
    .unwrap();
    assert_eq!(
        key.to_encoded_point(true).as_bytes(),
        &hex!("0200866db99873b09fc2fb1e3ba549b156e96d1a567e3284f5f0e859a83320cb8b")
    );
    use k256::ecdsa::signature::DigestVerifier;
    key.verify_digest(digest, &signature).unwrap();
}

fn check_p256() {
    // RFC 6979 A.2.5: decode the compressed point (sqrt), then verify (inverse).
    let key = p256::ecdsa::VerifyingKey::from_sec1_bytes(&hex!(
        "0360fed4ba255a9d31c961eb74c6356d68c049b8923b61fa6ce669622e60f29fb6"
    ))
    .unwrap();
    let signature = p256::ecdsa::Signature::from_slice(&hex!(
        "efd48b2aacb6a8fd1140dd9cd45e81d69d2c877b56aaf991c34d0ea84eaf3716
         f7cb1c942d657c41d436c7a1b6e29f65f3e900dbb9aff4064dc4ab2f843acda8"
    ))
    .unwrap();
    use p256::ecdsa::signature::Verifier;
    key.verify(b"sample", &signature).unwrap();
}

fn check_keccak() {
    assert_eq!(
        Keccak256::digest(b"abc").as_slice(),
        &hex!("4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45")
    );
}

pub fn main() {
    check_bn();
    check_k256();
    check_p256();
    check_keccak();
    zkdtvm_guest::io::commit(&1u32);
}
