#![no_main]

#[path = "../../word_array.rs"]
mod word_array;

use ruint::{aliases::U256, Uint};
use word_array::{from_words, to_words};
use zkdtvm_guest::syscalls::*;

zkdtvm_guest::entrypoint!(main);

fn multiply_mod() {
    let one = [1, 0, 0, 0, 0, 0, 0, 0];
    let max = [u32::MAX; 8];
    let patterned = core::array::from_fn(|i| 0x13579bdfu32.wrapping_mul(i as u32 + 1));
    let mut max_minus_one = max;
    max_minus_one[0] -= 1;
    // The last case uses A = sum(2^(32*i), i=0..7), so A is 8 modulo 17.
    for (mut lhs, rhs, modulus, expected) in [
        (max, max, [0; 8], one),
        (patterned, one, [0; 8], patterned),
        (max, [0; 8], [0; 8], [0; 8]),
        ([0; 8], [0; 8], one, [0; 8]),
        (max_minus_one, patterned, max, patterned.map(|word| !word)),
        ([16; 8], [16; 8], [17; 8], [8; 8]),
    ] {
        let mut operand = [0; 16];
        operand[..8].copy_from_slice(&rhs);
        operand[8..].copy_from_slice(&modulus);
        unsafe { syscall_uint256_mulmod(&mut lhs, &operand) };
        assert_eq!(lhs, expected);
    }
}

fn multiply_wide() {
    let patterned = core::array::from_fn(|i| 0x12345678u32.wrapping_mul(i as u32 + 1));
    for (a, b) in [
        ([u32::MAX; 8], [u32::MAX; 64]),
        ([0; 8], patterned),
        ([1, 0, 0, 0, 0, 0, 0, 0], patterned),
        ([0x87654321; 8], patterned),
    ] {
        let (mut low, mut high) = ([0; 64], [0; 8]);
        unsafe { syscall_u256x2048_mul(&a, &b, &mut low, &mut high) };
        let left: U256 = from_words(&a);
        let right: Uint<2048, 32> = from_words(&b);
        let expected: [u32; 72] = to_words::<2304, 36, 72>(left.widening_mul(right));
        assert_eq!(low, expected[..64]);
        assert_eq!(high, expected[64..]);
    }
}

#[repr(align(64))]
struct Aligned<const N: usize>([u32; N]);

fn call(code: u32, dst: *mut u32, src: usize) {
    // Each caller supplies the alignment, accessible words, and operand layout of its selector.
    unsafe { core::arch::asm!("ecall", in("t0") code as usize, in("a0") dst, in("a1") src) };
}

fn fixed() {
    let mut slot = Aligned256Slot([u32::MAX; 8]);
    let divisor = Aligned256Slot(to_words::<256, 4, 8>(U256::from(5)));
    unsafe { syscall_store_u32_zext256(&mut slot, 53) };
    assert_eq!(slot.0, to_words::<256, 4, 8>(U256::from(53)));
    unsafe {
        syscall_uint256_divrem_project(
            &mut slot,
            &divisor,
            DivRemProjection { dst_is_dividend: true, remainder: false },
        );
    }
    assert_eq!(slot.0, to_words::<256, 4, 8>(U256::from(10)));

    let mut left = Aligned(to_words::<256, 4, 8>(U256::from(13)));
    let mut right = Aligned(to_words::<256, 4, 8>(U256::from(5)));
    call(UINT256_SWAP, left.0.as_mut_ptr(), right.0.as_mut_ptr() as usize);
    assert_eq!(left.0[0], 5);
    assert_eq!(right.0[0], 13);
    call(UINT256_ADD, left.0.as_mut_ptr(), right.0.as_ptr() as usize);
    assert_eq!(left.0, to_words::<256, 4, 8>(U256::from(18)));

    let shift = Aligned(to_words::<256, 4, 8>(U256::from(33)));
    call(UINT256_SHL, left.0.as_mut_ptr(), shift.0.as_ptr() as usize);
    assert_eq!(left.0, to_words::<256, 4, 8>(U256::from(18) << 33));

    let mut quotient_remainder = Aligned([0; 16]);
    quotient_remainder.0[0] = 53;
    call(UINT256_DIVREM, quotient_remainder.0.as_mut_ptr(), right.0.as_ptr() as usize);
    assert_eq!(quotient_remainder.0[..8], to_words::<256, 4, 8>(U256::from(4)));
    assert_eq!(quotient_remainder.0[8..], to_words::<256, 4, 8>(U256::ONE));

    let mut modulus = Aligned(to_words::<256, 4, 8>(U256::from(17)));
    let mut summands = Aligned([0; 16]);
    summands.0[0] = 11;
    summands.0[8] = 13;
    call(UINT256_ADDMOD, modulus.0.as_mut_ptr(), summands.0.as_ptr() as usize);
    assert_eq!(modulus.0, to_words::<256, 4, 8>(U256::from(7)));
}

fn main() {
    let cases = zkdtvm_guest::io::read::<u32>();
    if cases & 1 != 0 {
        multiply_mod();
    }
    if cases & 2 != 0 {
        multiply_wide();
    }
    if cases & 4 != 0 {
        fixed();
    }
}
