//! No stdin; commits 55 and 89 as two i32 values for runtime and proof smoke tests.
#![no_main]
zkdtvm_guest::entrypoint!(main);

pub fn main() {
    let (mut a, mut b) = (0i32, 1i32);
    for _ in 0..10 {
        (a, b) = (b, a + b);
    }
    zkdtvm_guest::io::commit(&a);
    zkdtvm_guest::io::commit(&b);
}
