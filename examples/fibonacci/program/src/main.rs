//! Input: n:u32. Public output: n, F(n), F(n+1), modulo 7919.
#![no_main]

zkdtvm_guest::entrypoint!(main);

pub fn main() {
    let mut frame = zkdtvm_guest::io::read_vec();
    let n = u32::from_le_bytes(frame.as_slice().try_into().expect("expected one u32"));
    frame.push(0);
    assert_eq!(std::hint::black_box(&frame).len(), 5);
    drop(frame);
    let (mut a, mut b) = (0u32, 1u32);
    for _ in 0..n {
        (a, b) = (b, (a + b) % 7919);
    }
    zkdtvm_guest::io::commit(&n);
    zkdtvm_guest::io::commit(&a);
    zkdtvm_guest::io::commit(&b);
}
