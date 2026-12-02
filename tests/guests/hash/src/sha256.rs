use hex_literal::hex;
use sha2::{Digest, Sha256};
use zkdtvm_guest::syscalls::{syscall_sha256_compress, syscall_sha256_extend};

pub fn main() {
    let expected = hex!("b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9");
    let mut block = [0u8; 64];
    block[..11].copy_from_slice(b"hello world");
    block[11] = 0x80;
    block[56..].copy_from_slice(&88u64.to_be_bytes());
    let mut w = [0u32; 64];
    for (word, bytes) in w[..16].iter_mut().zip(block.chunks_exact(4)) {
        *word = u32::from_be_bytes(bytes.try_into().unwrap());
    }
    let mut state = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    unsafe { syscall_sha256_extend(&mut w) };
    unsafe { syscall_sha256_compress(&mut w, &mut state) };
    let actual: Vec<u8> = state.iter().flat_map(|w| w.to_be_bytes()).collect();
    assert_eq!(actual, expected);
    assert_eq!(Sha256::digest(b"hello world").as_slice(), expected);
}
