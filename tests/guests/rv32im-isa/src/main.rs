#![no_main]

mod isa;

zkdtvm_guest::entrypoint!(main);

fn main() {
    match zkdtvm_guest::io::read::<u32>() {
        0 => isa::main(),
        1 => panic!("explicit trap requested"),
        _ => panic!("unknown ISA case"),
    }
}
