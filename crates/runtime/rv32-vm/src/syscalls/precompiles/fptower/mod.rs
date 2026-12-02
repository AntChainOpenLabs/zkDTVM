mod fp;
mod fp2_addsub;
mod fp2_mul;

pub use fp::*;
pub use fp2_addsub::*;
pub use fp2_mul::*;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn bn_fp2(
    x: &[u32; 16],
    y: &[u32; 16],
    op: rv32::field_op::FieldOperation,
) -> Option<[u32; 16]> {
    use crypto_bigint::{
        impl_modulus,
        modular::constant_mod::{Residue, ResidueParams},
        U256,
    };
    use rv32::field_op::FieldOperation;
    impl_modulus!(Bn254, U256, "30644e72e131a029b85045b68181585d97816a916871ca8d3c208c16d87cfd47");
    let read = |words: &[u32]| {
        let n = U256::from_words(std::array::from_fn(|i| {
            u64::from(words[2 * i]) | u64::from(words[2 * i + 1]) << 32
        }));
        (n < Bn254::MODULUS).then(|| Residue::<Bn254, 4>::new(&n))
    };
    let (a, b, c, d) = (read(&x[..8])?, read(&x[8..])?, read(&y[..8])?, read(&y[8..])?);
    let result = match op {
        FieldOperation::Add => [a + c, b + d],
        FieldOperation::Sub => [a - c, b - d],
        FieldOperation::Mul => {
            let (ac, bd) = (a * c, b * d);
            [ac - bd, (a + b) * (c + d) - ac - bd]
        }
    }
    .map(|r| r.retrieve().to_words());
    Some(std::array::from_fn(|i| (result[i / 8][(i % 8) / 2] >> (32 * (i % 2))) as u32))
}
