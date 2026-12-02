use zkdtvm_guest::bls12381::decompress_pubkey;

/// Reads one raw 48-byte compressed key; bit 5 selects lexicographic Y sign.
/// Commits four 96-byte big-endian X||Y results (384 bytes total). This exercises
/// decompression, not complete flag validation or subgroup membership.
pub fn main() {
    let compressed_key: [u8; 48] = zkdtvm_guest::io::read_vec().try_into().unwrap();

    for _ in 0..4 {
        let decompressed_key = decompress_pubkey(&compressed_key);

        zkdtvm_guest::io::commit_slice(&decompressed_key);
    }
}
