use std::marker::PhantomData;

use curves::{fixed_uint::FixedUint, weierstrass::FpOpField};

use crate::syscalls::{GuestCallContext, Syscall, SyscallCode};

pub struct Fp2MulSyscall<P, const W: usize> {
    _marker: PhantomData<P>,
}

impl<P, const W: usize> Fp2MulSyscall<P, W> {
    pub const fn new() -> Self {
        Self { _marker: PhantomData }
    }
}

impl<P: FpOpField, const W: usize> Syscall for Fp2MulSyscall<P, W> {
    fn execute<C: GuestCallContext>(
        &self,
        rt: &mut C,
        _syscall_code: SyscallCode,
        arg1: u32,
        arg2: u32,
    ) -> Result<Option<u32>, crate::RunError> {
        let x_ptr = arg1;
        let y_ptr = arg2;

        const { assert!(P::NB_LIMBS == W * 8) };
        let num_words = 4 * W;
        crate::memory::check_word_span(x_ptr, num_words)?;
        crate::memory::check_word_span(y_ptr, num_words)?;
        if rt.try_fp2(P::FIELD_TYPE, x_ptr, y_ptr, rv32::field_op::FieldOperation::Mul) {
            return Ok(None);
        }
        let component_words = num_words / 2;

        let x = rt.read_words_untraced(x_ptr, num_words);
        let y = rt.mr_slice(y_ptr, num_words);

        let (ac0, ac1) = x.split_at(component_words);
        let (bc0, bc1) = y.split_at(component_words);

        let [a0, a1, b0, b1] = [ac0, ac1, bc0, bc1].map(FixedUint::<W>::from_words);
        let modulus = const { FixedUint::<W>::from_le_bytes(P::MODULUS) };
        let diagonal_0 = a0.mul_mod(b0, modulus);
        let diagonal_1 = a1.mul_mod(b1, modulus);
        let c0 = diagonal_0.sub_mod(diagonal_1, modulus);
        let c1 = a0.mul_mod(b1, modulus).add_mod(a1.mul_mod(b0, modulus), modulus);

        let mut result = [[0u32; W]; 4];
        let result = result.as_flattened_mut();
        c0.write_words(&mut result[..component_words]);
        c1.write_words(&mut result[component_words..]);
        rt.mw_slice(x_ptr, result);
        rt.record_words(&[&x, &y, result]);
        Ok(None)
    }
}
