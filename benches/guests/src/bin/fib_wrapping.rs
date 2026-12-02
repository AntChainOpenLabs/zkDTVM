#![no_main]
use zkdtvm_bench_guests::{commit_words, input};
zkdtvm_guest::entrypoint!(run);

#[inline(never)]
#[no_mangle]
fn fib_wrapping_register_loop(n: u32, mut a: u32, mut b: u32) -> (u32, u32) {
    for _ in 0..n {
        (a, b) = (b, a.wrapping_add(b));
        // SAFETY: The empty assembly preserves the register contents.
        unsafe { core::arch::asm!("# {0}", inout(reg) b, options(pure, nomem, nostack)) };
    }
    (a, b)
}

fn run() {
    let (n, seeds) = input::<8>();
    let a0 = u32::from_le_bytes(seeds[..4].try_into().unwrap());
    let b0 = u32::from_le_bytes(seeds[4..].try_into().unwrap());
    let (a, b) = fib_wrapping_register_loop(n, a0, b0);
    commit_words([n, a, b]);
}
