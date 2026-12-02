use crate::precompiles::sha256::compress::compress_air::ShaCompressAir;
use std::borrow::BorrowMut;

use p3_field::Field;
use rv32::{byte::ByteRecord, precompile_layout::CallRef};

use crate::precompiles::sha256::{
    compress::SHA_COMPRESS_K, ShaCompressCols, NUM_SHA_COMPRESS_COLS,
};

impl ShaCompressAir {
    pub(crate) fn call_to_rows<F: Field>(
        &self,
        call: CallRef<'_>,
        rows: &mut [F],
        stride: usize,
        bytes: &mut impl ByteRecord,
    ) {
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h]: [u32; 8] =
            call.words[64..72].try_into().unwrap();

        for (i, row) in rows.chunks_exact_mut(stride).enumerate() {
            let cols: &mut ShaCompressCols<F> = row[..NUM_SHA_COMPRESS_COLS].borrow_mut();

            cols.w_ptr = F::from_canonical_u32(call.arg0);

            let mut mask = 0;
            for (j, flags) in cols.round_digits.iter_mut().enumerate() {
                let digit = (i >> (2 * j)) & 3;
                if digit != 0 {
                    flags[digit - 1] = F::one();
                }
                mask |= 1u16 << (4 * j + digit);
            }
            bytes.add_bit_vec_lookup(mask);

            cols.w = call.words[i].into();
            bytes.add_u16_range_check(call.words[i] as u16);
            bytes.add_u16_range_check((call.words[i] >> 16) as u16);

            cols.a = a.into();
            cols.b = b.into();
            cols.c = c.into();
            cols.d = d.into();
            cols.e = e.into();
            cols.f = f.into();
            cols.g = g.into();
            cols.h = h.into();

            cols.a_witness = a.into();
            cols.b_witness = b.into();
            cols.c_witness = c.into();
            cols.e_witness = e.into();
            cols.f_witness = f.into();
            cols.g_witness = g.into();

            cols.k = SHA_COMPRESS_K[i].into();

            let e_rr_6 = cols.e_rr_6.populate(bytes, e, 6);
            let e_rr_11 = cols.e_rr_11.populate(bytes, e, 11);
            let e_rr_25 = cols.e_rr_25.populate(bytes, e, 25);

            cols.e_rr_6_witness = e_rr_6.into();
            cols.e_rr_11_witness = e_rr_11.into();
            cols.e_rr_25_witness = e_rr_25.into();

            let s1 = cols.s1.populate(bytes, [e_rr_6, e_rr_11, e_rr_25]);

            let e_and_f = cols.e_and_f.populate(bytes, [e, f]);
            let e_not_and_g = cols.e_not_and_g.populate(bytes, [!e, g]);

            let ch = e_and_f + e_not_and_g;

            let temp1 = cols.temp1.populate(bytes, [h, s1, ch, call.words[i], SHA_COMPRESS_K[i]]);

            let a_rr_2 = cols.a_rr_2.populate(bytes, a, 2);
            let a_rr_13 = cols.a_rr_13.populate(bytes, a, 13);
            let a_rr_22 = cols.a_rr_22.populate(bytes, a, 22);

            cols.a_rr_2_witness = a_rr_2.into();
            cols.a_rr_13_witness = a_rr_13.into();
            cols.a_rr_22_witness = a_rr_22.into();

            let s0 = cols.s0.populate(bytes, [a_rr_2, a_rr_13, a_rr_22]);

            let xor = cols.a_xor_b.populate(bytes, [a, b]);
            let c_and_xor = cols.c_and_a_xor_b.populate(bytes, [c, xor]);
            let maj = (a & b) + c_and_xor;
            let d_add_temp1 = cols.d_add_temp1.populate(bytes, [d, temp1]);
            let next_a = cols.next_a.populate(bytes, [temp1, s0, maj]);

            h = g;
            g = f;
            f = e;
            e = d_add_temp1;
            d = c;
            c = b;
            b = a;
            a = next_a;

            cols.is_real = F::one();
        }
    }
}
