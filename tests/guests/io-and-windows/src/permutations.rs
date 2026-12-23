use core::{arch::asm, ptr};
use zkdtvm_guest::syscall_bls12381_fp2_addmod;

pub fn run(repeated: bool) {
    let seed = zkdtvm_guest::io::read::<u32>();
    let mut a = [0u64; 25];
    let words = a.as_mut_ptr().cast::<u32>();
    let mut b = 0u32;
    unsafe {
        // Ordinary stores are observable, including the same-value rewrite.
        for i in 0..50 {
            ptr::write_volatile(words.add(i), 0);
        }
        ptr::write_volatile(words, seed);
        ptr::write_volatile(words.add(12), 3);
        ptr::write_volatile(&mut b, seed);
        ptr::write_volatile(&mut b, seed);
        // Both operands alias: y reads precede x writes in the real syscall.
        syscall_bls12381_fp2_addmod(words, words);
    }
    for call in 0..if repeated { 65u32 } else { 1 } {
        unsafe {
            if repeated {
                if call == 32 {
                    // Separate permutations 32 and 33 by one portable window (2,048 steps).
                    asm!(
                        "li {n}, 1024",
                        "2: addi {n}, {n}, -1",
                        "bnez {n}, 2b",
                        n = out(reg) _,
                        options(nostack),
                    );
                }
                let word = ptr::read_volatile(words);
                ptr::write_volatile(words, word ^ seed.wrapping_add(call + 1));
            }
            zkdtvm_guest::syscalls::syscall_keccak_permute(&mut a);
        }
    }
    let mut output = [0u8; 204];
    unsafe {
        for i in 0..50 {
            output[4 * i..4 * i + 4]
                .copy_from_slice(&ptr::read_volatile(words.add(i)).to_le_bytes());
        }
        output[200..].copy_from_slice(&ptr::read_volatile(&b).to_le_bytes());
    }
    zkdtvm_guest::io::commit_slice(&output);
}
