use abi::syscalls::{KECCAK256_FINAL, KECCAK256_INIT, KECCAK256_MID, KECCAK256_SHORT};
use core::arch::asm;

const RATE: usize = 136;

fn absorb(selector: u32, state: *mut u32, input: *const u8) {
    unsafe {
        asm!(
            "ecall",
            inlateout("t0") selector as usize => _,
            inlateout("a0") state => _,
            inlateout("a1") input => _,
        );
    }
}

pub fn main() {
    #[repr(align(4))]
    struct Message([u8; 280]);
    let input = Message(core::array::from_fn(|i| i as u8));
    let mut digest = [0u32; 8];
    let src = input.0.as_ptr().wrapping_add(1);
    absorb(KECCAK256_SHORT | (15 << 16), digest.as_mut_ptr(), src);
    zkdtvm_guest::io::commit_slice(&digest.map(u32::to_le_bytes).concat());

    absorb(KECCAK256_INIT, digest.as_mut_ptr(), src);
    absorb(KECCAK256_MID, digest.as_mut_ptr(), src.wrapping_add(RATE));
    absorb(KECCAK256_FINAL | (7 << 16), digest.as_mut_ptr(), src.wrapping_add(2 * RATE));
    zkdtvm_guest::io::commit_slice(&digest.map(u32::to_le_bytes).concat());
}
