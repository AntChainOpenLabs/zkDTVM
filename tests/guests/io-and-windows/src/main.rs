#![no_main]

mod frames;
mod memory;
mod permutations;

zkdtvm_guest::entrypoint!(main);

fn main() {
    match zkdtvm_guest::io::read::<u32>() {
        0 => frames::main(),
        1 => permutations::run(false),
        2 => permutations::run(true),
        3 => memory::main(),
        4 => diagnostics(),
        _ => panic!("unknown I/O or capture case"),
    }
}

fn diagnostics() {
    use std::io::{stderr, stdout, Write};

    let (first, rest) = "中\n".as_bytes().split_at(1);
    let mut err = stderr().lock();
    err.write_all(first).unwrap();
    err.write_all(rest).unwrap();

    let mut out = stdout().lock();
    out.write_all(b"tail").unwrap();
    out.flush().unwrap();
    zkdtvm_guest::io::commit_slice(b"ok");
}
