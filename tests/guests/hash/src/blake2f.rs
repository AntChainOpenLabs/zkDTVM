use zkdtvm_guest::syscalls::syscall_blake2b_rounds;

const IV: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

pub fn main() {
    let mut hash = IV;
    hash[0] ^= 0x0101_0040;

    let mut initial = [0u64; 32];
    initial[..8].copy_from_slice(&hash);
    initial[8..16].copy_from_slice(&IV);
    initial[12] ^= 3;
    initial[14] ^= u64::MAX;
    initial[16] = u64::from_le_bytes(*b"abc\0\0\0\0\0");

    let mut single = initial;
    let mut split = initial;
    unsafe {
        syscall_blake2b_rounds(&mut single, 12);
        syscall_blake2b_rounds(&mut split, 10);
        syscall_blake2b_rounds(&mut split, 2);
    }
    assert_eq!(single, split);
    let mut digest = [0u8; 64];
    for (i, bytes) in digest.chunks_exact_mut(8).enumerate() {
        bytes.copy_from_slice(&(hash[i] ^ single[i] ^ single[i + 8]).to_le_bytes());
    }
    zkdtvm_guest::io::commit_slice(&digest);
}
