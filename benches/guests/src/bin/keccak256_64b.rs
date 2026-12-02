#![no_main]
use abi::syscalls::KECCAK256_SHORT;
use zkdtvm_bench_guests::{commit_digest, digest_bytes, input, keccak_call};
zkdtvm_guest::entrypoint!(run);

#[repr(align(4))]
struct Buffer([u8; 64]);

fn run() {
    let (count, seed) = input::<32>();
    let mut buf = Buffer([0; 64]);
    buf.0[..32].copy_from_slice(&seed);
    buf.0[32..].copy_from_slice(&seed);
    let mut digest = [0u32; 8];
    for i in 0..count {
        buf.0[32..40].copy_from_slice(&(i as u64).to_le_bytes());
        // SAFETY: The aligned buffer has 64 readable bytes and owns no sponge context.
        unsafe { keccak_call(KECCAK256_SHORT | (64 << 16), &mut digest, buf.0.as_ptr()) };
        buf.0[..32].copy_from_slice(&digest_bytes(digest));
    }
    commit_digest(count, &buf.0[..32]);
}
