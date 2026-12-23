#![no_main]

mod blake2f;
mod hint_keccak;
mod keccak;
mod sha256;
mod sponge;

zkdtvm_guest::entrypoint!(main);

fn main() {
    match zkdtvm_guest::io::read::<u32>() {
        0 => sha256::main(),
        1 => keccak::main(),
        2 => hint_keccak::main(),
        3 => sponge::main(),
        4 => blake2f::main(),
        _ => panic!("unknown hash case"),
    }
}
