use zkdtvm_guest::{
    bls12381::Bls12381Point, syscalls::syscall_bls12381_double, utils::AffinePoint,
};

// Fixed G, 2G and 3G answers, encoded as LE coordinate limbs.
const G: [u32; 24] = [
    0xdb22c6bb, 0xfb3af00a, 0xf97a1aef, 0x6c55e83f, 0x171bac58, 0xa14e3a3f, 0x9774b905, 0xc3688c4f,
    0x4fa9ac0f, 0x2695638c, 0x3197d794, 0x17f1d3a7, 0x46c5e7e1, 0xcaa2329, 0xa2888ae4, 0xd03cc744,
    0x2c04b3ed, 0xdb18cb, 0xd5d00af6, 0xfcf5e095, 0x741d8ae4, 0xa09e30ed, 0xe3aaa0f1, 0x8b3f481,
];
const TWO_G: [u32; 24] = [
    0x29bf0f4e, 0xc39a8c55, 0x8f1c7c42, 0xe28f75bb, 0xc358a62a, 0x43902d0a, 0x91280125, 0x9721db30,
    0x50a9450c, 0x8808c8eb, 0x904d6746, 0x572cbea, 0x79749d28, 0xba868819, 0xcd16bd1b, 0x4c56d9d4,
    0x1d5fd76a, 0xf73bb902, 0x8670e461, 0x22ba3ecb, 0x779d8e38, 0x22fda673, 0xabc673a3, 0x166a9d8c,
];
const THREE_G: [u32; 24] = [
    0x24e5224, 0x96d2c0c9, 0x2ca2179b, 0x81747a0b, 0x335b3ff9, 0xf3780a51, 0x9be9a5f1, 0xb112d61f,
    0xeca99697, 0x1765212d, 0xf9d1f013, 0x9ece308, 0x90ae30d1, 0xa3473b05, 0x634af45c, 0xe745256c,
    0xfd43be6, 0x9d9c2731, 0xabc3097f, 0xa69a0cdd, 0x89c5f80c, 0x8a846233, 0xa6f5b09f, 0x32b80d3,
];

pub fn main() {
    let mut doubled = G;
    unsafe { syscall_bls12381_double(&mut doubled) };
    assert_eq!(doubled, TWO_G);
    let generator =
        Bls12381Point::from_le_bytes(&G.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
    let mut product = generator;
    let mut scalar = [0; 12];
    scalar[0] = 3;
    product.mul_assign(&scalar);
    assert_eq!(product.limbs_ref(), &THREE_G);
}
