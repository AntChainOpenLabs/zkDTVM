#![no_main]
use zkdtvm_bench_guests::commit_digest;
use zkdtvm_guest::{
    io,
    syscalls::{syscall_secp256k1_recover, RecoveryInput, RecoveryOutput},
};
zkdtvm_guest::entrypoint!(run);

fn run() {
    let (count, signatures) = io::read_slice().split_at(4);
    let count = u32::from_le_bytes(count.try_into().unwrap());
    assert_eq!(signatures.len(), count as usize * 97);
    let mut acc = [0u8; 32];
    let mut out = RecoveryOutput { point: [0; 64], success: 0 };
    for bytes in signatures.chunks_exact(97) {
        let input = RecoveryInput {
            digest: bytes[..32].try_into().unwrap(),
            r: bytes[32..64].try_into().unwrap(),
            s: bytes[64..96].try_into().unwrap(),
        };
        assert!(bytes[96] <= 1);
        // SAFETY: Both typed values are aligned, initialized, and disjoint.
        unsafe { syscall_secp256k1_recover(&mut out, &input, bytes[96] == 1) };
        assert_eq!(out.success, 1);
        for i in 0..32 {
            acc[i] ^= out.point[i] ^ out.point[i + 32];
        }
    }
    commit_digest(count, &acc);
}
