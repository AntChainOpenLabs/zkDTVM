//! Check captured operands and guest memory writes for BN254 addition and doubling.

use curves::{
    params::FieldParameters,
    weierstrass::bn254::{Bn254, Bn254BaseField},
    AffinePoint, BigUint,
};

use crate::{
    rv64::{Memory, PortableRam},
    syscalls::SyscallCode,
    test::{call, cells, snapshot},
};

const POINTER: u64 = 0x1000;

fn memory(words: &[u32]) -> PortableRam {
    let initial = words
        .iter()
        .enumerate()
        .map(|(i, &value)| (POINTER as u32 + 4 * i as u32, value))
        .collect();
    PortableRam::new(&cells(&initial)).unwrap()
}

fn point(ram: &mut PortableRam) -> Vec<u32> {
    let cells: Vec<_> = (0..8).map(|i| ram.read(POINTER + 8 * i).unwrap()).collect();
    snapshot(&cells, 0, 16)
}

#[test]
fn host_add_overlapping_memory_reads_before_write() {
    // The inputs (1, 2) and (2, 3) share a coordinate in memory. The host
    // accepts raw coordinates without checking curve membership.
    let mut initial = vec![0; 24];
    initial[0] = 1;
    initial[8] = 2;
    initial[16] = 3;
    let mut ram = memory(&initial);
    let calls = call(&mut ram, SyscallCode::BN254_ADD, [POINTER, POINTER + 32, 0, 0]).unwrap();
    let expected = AffinePoint::<Bn254>::new(Bn254BaseField::modulus() - 2u32, BigUint::from(1u32))
        .to_words_le();

    assert_eq!(snapshot(&calls.cells, 0, 16), initial[..16]);
    assert_eq!(snapshot(&calls.cells[8..], 0, 16), initial[8..]);
    assert_eq!(calls.outputs, expected);
    assert_eq!(point(&mut ram), expected);
}

#[test]
fn host_double_and_failed_add_preserve_memory() {
    let initial = Bn254::generator().to_words_le();
    let expected = Bn254::generator().try_sw_double().unwrap().to_words_le();
    let mut ram = memory(&initial);
    let calls = call(&mut ram, SyscallCode::BN254_DOUBLE, [POINTER, 0, 0, 0]).unwrap();
    assert_eq!(snapshot(&calls.cells, 0, 16), initial);
    assert_eq!(calls.outputs, expected);
    assert_eq!(point(&mut ram), expected);

    let err = call(&mut ram, SyscallCode::BN254_ADD, [POINTER, POINTER, 0, 0]).err().unwrap();
    assert_eq!(
        err,
        crate::RunError::InvalidSyscallUsage(u64::from(SyscallCode::BN254_ADD.syscall_id()))
    );
    assert_eq!(point(&mut ram), expected, "failed add must not write output");
}
