use zkdtvm_guest::{bn254::Bn254Point, syscalls::syscall_bn254_double, utils::AffinePoint};

// Fixed G, 2G and 3G answers, encoded as LE coordinate limbs.
const G: [u32; 16] =
    [0x1, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x2, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0];
const TWO_G: [u32; 16] = [
    0x6d87cfd3, 0xd3c208c1, 0x16871ca8, 0xd97816a9, 0x68181585, 0x9b85045b, 0x2e131a02, 0x30644e7,
    0x5a18a2c4, 0xff3ebf7a, 0xe3538fc7, 0x68a6a449, 0xb2ae9c0a, 0xe7845f96, 0xe0a7c92, 0x15ed738c,
];
const THREE_G: [u32; 16] = [
    0x1915abf0, 0xf2d35596, 0x15b8e679, 0x9315d847, 0xb1b6bd15, 0xf40232bc, 0xc56bea3f, 0x769bf9a,
    0xd9fe2261, 0xcdf1ff3d, 0xb9c5b57, 0x319e63b4, 0x8d086475, 0x554fdb7c, 0xe0489429, 0x2ab799be,
];

pub fn main() {
    let mut doubled = G;
    unsafe { syscall_bn254_double(&mut doubled) };
    assert_eq!(doubled, TWO_G);
    let generator =
        Bn254Point::from_le_bytes(&G.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
    let mut product = generator;
    let mut scalar = [0; 8];
    scalar[0] = 3;
    product.mul_assign(&scalar);
    assert_eq!(product.limbs_ref(), &THREE_G);
}
