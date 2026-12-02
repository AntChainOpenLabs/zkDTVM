#![no_main]
use abi::syscalls::{KECCAK256_FINAL, KECCAK256_INIT, KECCAK256_MID};
use zkdtvm_bench_guests::{commit_digest, digest_bytes, input, keccak_call};
zkdtvm_guest::entrypoint!(run);

fn run() {
    const BLOCK_BYTES: usize = 136;
    const CHUNK_BLOCKS: usize = 400;
    let (blocks, seed) = input::<32>();
    assert_ne!(blocks, 0);
    let mut state = 0x6d2b_79f5u32;
    let mut chunk = Vec::with_capacity(CHUNK_BLOCKS * BLOCK_BYTES / 4);
    for i in 0..CHUNK_BLOCKS * BLOCK_BYTES / 4 {
        let j = (i % 8) * 4;
        state ^= u32::from_le_bytes(seed[j..j + 4].try_into().unwrap());
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        chunk.push(state);
    }
    let source = chunk.as_ptr().cast::<u8>();
    let mut digest = [0u32; 8];
    let mut selector = KECCAK256_INIT;
    let mut left = blocks as usize;
    while left != 0 {
        let take = left.min(CHUNK_BLOCKS);
        let end = source.wrapping_add(take * BLOCK_BYTES);
        // SAFETY: The first block is initialized and the selector owns the stream.
        unsafe { keccak_call(selector, &mut digest, source) };
        let mut block = source.wrapping_add(BLOCK_BYTES);
        while block < end {
            // SAFETY: This aligned block lies in the chunk and the stream is live.
            unsafe { keccak_call(KECCAK256_MID, &mut digest, block) };
            block = block.wrapping_add(BLOCK_BYTES);
        }
        selector = KECCAK256_MID;
        left -= take;
    }
    // SAFETY: Finalize the same stream with a separate, empty padded block.
    unsafe { keccak_call(KECCAK256_FINAL, &mut digest, source) };
    commit_digest(blocks, &digest_bytes(digest));
}
