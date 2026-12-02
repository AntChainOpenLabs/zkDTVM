#![no_main]

mod frames;
mod memory;
mod step1;
mod step2;

zkdtvm_guest::entrypoint!(main);

fn main() {
    match zkdtvm_guest::io::read::<u32>() {
        0 => frames::main(),
        1 => step1::main(),
        2 => step2::main(),
        3 => memory::main(),
        _ => panic!("unknown I/O or capture case"),
    }
}
