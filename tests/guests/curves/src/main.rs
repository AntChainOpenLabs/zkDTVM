#![no_main]

mod bls_arithmetic;
mod bls_decompress;
mod bn_arithmetic;
mod fields;
mod secp256k1;
#[path = "../../word_array.rs"]
mod word_array;

zkdtvm_guest::entrypoint!(main);

fn main() {
    let cases = zkdtvm_guest::io::read::<u32>();
    for (index, check) in [
        secp256k1::main as fn(),
        bn_arithmetic::main,
        bls_arithmetic::main,
        fields::bn254,
        fields::bls12381,
        bls_decompress::main,
    ]
    .into_iter()
    .enumerate()
    {
        if cases & (1 << index) != 0 {
            check();
        }
    }
}
