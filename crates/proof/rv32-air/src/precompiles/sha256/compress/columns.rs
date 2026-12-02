use std::mem::size_of;

use derive::AlignedBorrow;

use crate::gadgets::compact::{
    AddNOperation, AndNOperation, CompactWord, CompactWordToWordWitness, FixedRotateRightOperation,
    XorNOperation,
};

pub const NUM_SHA_COMPRESS_COLS: usize = size_of::<ShaCompressCols<u8>>();

#[derive(AlignedBorrow, Default, Debug, Clone, Copy)]
#[repr(C)]
pub struct ShaCompressCols<T> {
    pub step_lo: T,
    pub step_hi: T,
    pub w_ptr: T,

    pub round_digits: [[T; 3]; 3],

    pub w: CompactWord<T>,

    pub a: CompactWord<T>,
    pub b: CompactWord<T>,
    pub c: CompactWord<T>,
    pub d: CompactWord<T>,
    pub e: CompactWord<T>,
    pub f: CompactWord<T>,
    pub g: CompactWord<T>,
    pub h: CompactWord<T>,

    pub a_witness: CompactWordToWordWitness<T>,
    pub b_witness: CompactWordToWordWitness<T>,
    pub c_witness: CompactWordToWordWitness<T>,
    pub e_witness: CompactWordToWordWitness<T>,
    pub f_witness: CompactWordToWordWitness<T>,
    pub g_witness: CompactWordToWordWitness<T>,

    pub k: CompactWord<T>,

    pub e_rr_6: FixedRotateRightOperation<T>,
    pub e_rr_11: FixedRotateRightOperation<T>,
    pub e_rr_25: FixedRotateRightOperation<T>,

    pub e_rr_6_witness: CompactWordToWordWitness<T>,
    pub e_rr_11_witness: CompactWordToWordWitness<T>,
    pub e_rr_25_witness: CompactWordToWordWitness<T>,

    /// `S1 := (e rightrotate 6) xor (e rightrotate 11) xor (e rightrotate 25)`.
    pub s1: XorNOperation<T, 2>,

    pub e_and_f: AndNOperation<T, 1>,
    pub e_not_and_g: AndNOperation<T, 1>,

    /// `temp1 := h + S1 + ch + k[i] + w[i]`.
    pub temp1: AddNOperation<T, 5>,

    pub a_rr_2: FixedRotateRightOperation<T>,
    pub a_rr_13: FixedRotateRightOperation<T>,
    pub a_rr_22: FixedRotateRightOperation<T>,

    pub a_rr_2_witness: CompactWordToWordWitness<T>,
    pub a_rr_13_witness: CompactWordToWordWitness<T>,
    pub a_rr_22_witness: CompactWordToWordWitness<T>,

    /// `S0 := (a rightrotate 2) xor (a rightrotate 13) xor (a rightrotate 22)`.
    pub s0: XorNOperation<T, 2>,

    pub a_xor_b: XorNOperation<T, 1>,
    pub c_and_a_xor_b: AndNOperation<T, 1>,

    /// The next value of `e` is `d + temp1`.
    pub d_add_temp1: AddNOperation<T, 2>,
    /// The next value of `a` is `temp1 + S0 + maj`.
    pub next_a: AddNOperation<T, 3>,

    pub is_real: T,
}

const _: () = assert!(NUM_SHA_COMPRESS_COLS == 107);
