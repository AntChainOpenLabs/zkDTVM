use crate::precompiles::{ram::word_limbs, sha256::extend::extend_air::ShaExtendAir};
use p3_field::Field;
use rv32::{byte::ByteRecord, precompile_layout::CallRef};
use std::borrow::BorrowMut;

use crate::{
    gadgets::compact::AddNOperationWithoutResult,
    precompiles::sha256::extend::{ShaExtendCols, NUM_SHA_EXTEND_COLS},
};

impl ShaExtendAir {
    pub(crate) fn call_to_rows<F: Field>(
        &self,
        call: CallRef<'_>,
        rows: &mut [F],
        stride: usize,
        bytes: &mut impl ByteRecord,
    ) {
        for (i, row) in rows.chunks_exact_mut(stride).enumerate() {
            let cols: &mut ShaExtendCols<F> = row[..NUM_SHA_EXTEND_COLS].borrow_mut();
            cols.is_real = F::one();

            cols.w_ptr = F::from_canonical_u32(call.arg0);
            cols.i = F::from_canonical_u32((16 + i) as u32);

            cols.w_i_minus_15.0 = word_limbs(call.words[16 + i - 15]);
            cols.w_i_minus_2.0 = word_limbs(call.words[16 + i - 2]);
            cols.w_i_minus_16.0 = word_limbs(call.words[16 + i - 16]);
            cols.w_i_minus_7.0 = word_limbs(call.words[16 + i - 7]);

            // `s0 := (w[i-15] rightrotate 7) xor (w[i-15] rightrotate 18) xor (w[i-15] rightshift
            // 3)`.
            let w_i_minus_15 = call.words[16 + i - 15];
            let w_i_minus_15_rr_7 = cols.w_i_minus_15_rr_7.populate(bytes, w_i_minus_15, 7);
            let w_i_minus_15_rr_18 = cols.w_i_minus_15_rr_18.populate(bytes, w_i_minus_15, 18);
            let w_i_minus_15_rs_3 = cols.w_i_minus_15_rs_3.populate(bytes, w_i_minus_15, 3);

            cols.w_i_minus_15_rr_7_witness = w_i_minus_15_rr_7.into();
            cols.w_i_minus_15_rr_18_witness = w_i_minus_15_rr_18.into();
            cols.w_i_minus_15_rs_3_witness = w_i_minus_15_rs_3.into();

            let s0 =
                cols.s0.populate(bytes, [w_i_minus_15_rr_7, w_i_minus_15_rr_18, w_i_minus_15_rs_3]);

            // `s1 := (w[i-2] rightrotate 17) xor (w[i-2] rightrotate 19) xor (w[i-2] rightshift
            // 10)`.
            let w_i_minus_2 = call.words[16 + i - 2];
            let w_i_minus_2_rr_17 = cols.w_i_minus_2_rr_17.populate(bytes, w_i_minus_2, 17);
            let w_i_minus_2_rr_19 = cols.w_i_minus_2_rr_19.populate(bytes, w_i_minus_2, 19);
            let w_i_minus_2_rs_10 = cols.w_i_minus_2_rs_10.populate(bytes, w_i_minus_2, 10);

            cols.w_i_minus_2_rr_17_witness = w_i_minus_2_rr_17.into();
            cols.w_i_minus_2_rr_19_witness = w_i_minus_2_rr_19.into();
            cols.w_i_minus_2_rs_10_witness = w_i_minus_2_rs_10.into();

            let s1 =
                cols.s1.populate(bytes, [w_i_minus_2_rr_17, w_i_minus_2_rr_19, w_i_minus_2_rs_10]);

            // Compute `s2`.
            let w_i_minus_7 = call.words[16 + i - 7];
            let w_i_minus_16 = call.words[16 + i - 16];
            AddNOperationWithoutResult::<F, 4>::populate(
                bytes,
                [w_i_minus_16, s0, w_i_minus_7, s1],
            );

            let value = call.words[16 + i];
            cols.w_i.0 = word_limbs(value);
            bytes.add_u16_range_check(value as u16);
            bytes.add_u16_range_check((value >> 16) as u16);
        }
    }
}
