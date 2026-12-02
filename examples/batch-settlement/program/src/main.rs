#![no_main]

use batch_settlement_types::{node_message, BatchInput, BatchOutput, DOMAIN};
use sha3::{Digest, Keccak256};
use zkdtvm_guest::syscalls::{
    syscall_sha256_compress, syscall_sha256_extend, syscall_uint256_mulmod,
};

zkdtvm_guest::entrypoint!(main);

// The two message forms are 33 and 65 bytes; SHA-256 padding needs one or two blocks.
fn sha256(message: &[u8]) -> [u8; 32] {
    assert!(message.len() == 33 || message.len() == 65);
    let blocks = if message.len() == 33 { 1 } else { 2 };
    let mut padded = [0u8; 128];
    padded[..message.len()].copy_from_slice(message);
    padded[message.len()] = 0x80;
    padded[blocks * 64 - 8..blocks * 64].copy_from_slice(&(message.len() as u64 * 8).to_be_bytes());
    let mut state = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    for block in padded[..blocks * 64].chunks_exact(64) {
        let mut w = [0u32; 64];
        for (word, bytes) in w[..16].iter_mut().zip(block.chunks_exact(4)) {
            *word = u32::from_be_bytes(bytes.try_into().unwrap());
        }
        unsafe {
            syscall_sha256_extend(&mut w);
            syscall_sha256_compress(&mut w, &mut state);
        }
    }
    let mut digest = [0; 32];
    for (bytes, word) in digest.chunks_exact_mut(4).zip(state) {
        bytes.copy_from_slice(&word.to_be_bytes());
    }
    digest
}

pub fn main() {
    let input = zkdtvm_guest::io::read::<BatchInput>();
    let mut total = [0u32; 8];
    let mut leaves = [[0u8; 32]; 4];
    for (order, leaf) in input.orders.iter().zip(&mut leaves) {
        let mut amount = [0u32; 8];
        for (word, bytes) in amount[..4].iter_mut().zip(order.price.to_le_bytes().chunks_exact(4)) {
            *word = u32::from_le_bytes(bytes.try_into().unwrap());
        }
        // rhs = multiplier || modulus, in LE limbs. A zero modulus selects low 256 bits.
        let mut rhs = [0u32; 16];
        rhs[0] = order.quantity as u32;
        rhs[1] = (order.quantity >> 32) as u32;
        unsafe { syscall_uint256_mulmod(&mut amount, &rhs) };
        let mut carry = 0u64;
        for (sum, word) in total.iter_mut().zip(amount) {
            let wide = *sum as u64 + word as u64 + carry;
            *sum = wide as u32;
            carry = wide >> 32;
        }
        // Four products of a u128 and u64 fit in 194 bits.
        assert_eq!(carry, 0);
        *leaf = sha256(&order.leaf_message());
    }
    let left = sha256(&node_message(&leaves[0], &leaves[1]));
    let right = sha256(&node_message(&leaves[2], &leaves[3]));
    let root = sha256(&node_message(&left, &right));
    let mut total_bytes = [0; 32];
    for (bytes, word) in total_bytes.chunks_exact_mut(4).zip(total) {
        bytes.copy_from_slice(&word.to_le_bytes());
    }
    let mut commitment = Keccak256::new();
    commitment.update(DOMAIN);
    commitment.update(input.batch_id);
    commitment.update(root);
    commitment.update(total_bytes);
    zkdtvm_guest::io::commit(&BatchOutput {
        batch_id: input.batch_id,
        root,
        total: total_bytes,
        settlement_commitment: commitment.finalize().into(),
    });
}
