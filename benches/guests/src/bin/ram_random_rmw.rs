#![no_main]
use zkdtvm_bench_guests::{commit_words, input};
zkdtvm_guest::entrypoint!(run);

fn run() {
    const WORDS: usize = 1 << 24;
    let (steps, seed) = input::<4>();
    let seed = u32::from_le_bytes(seed);
    assert_ne!(seed, 0);
    let mut buf = Vec::with_capacity(WORDS);
    for (i, slot) in buf.spare_capacity_mut()[..WORDS].iter_mut().enumerate() {
        slot.write(seed.wrapping_add(i as u32));
    }
    // SAFETY: The entire range has been initialized.
    unsafe { buf.set_len(WORDS) };
    let mut state = seed;
    let mut acc = 0;
    for _ in 0..steps {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let idx = state as usize & (WORDS - 1);
        let val = buf[idx].wrapping_add(state).rotate_left(7);
        buf[idx] = val;
        acc ^= val;
    }
    commit_words([steps, state, acc]);
}
