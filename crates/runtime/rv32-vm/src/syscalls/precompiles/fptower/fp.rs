use curves::{fixed_uint::FixedUint, weierstrass::FpOpField};
use std::marker::PhantomData;

use rv32::field_op::FieldOperation;

use crate::syscalls::{GuestCallContext, Syscall, SyscallCode};

pub struct FpOpSyscall<P, const W: usize> {
    op: FieldOperation,
    _marker: PhantomData<P>,
}

impl<P, const W: usize> FpOpSyscall<P, W> {
    pub const fn new(op: FieldOperation) -> Self {
        Self { op, _marker: PhantomData }
    }
}

impl<P: FpOpField, const W: usize> Syscall for FpOpSyscall<P, W> {
    fn execute<C: GuestCallContext>(
        &self,
        rt: &mut C,
        _: SyscallCode,
        arg1: u32,
        arg2: u32,
    ) -> Result<Option<u32>, crate::RunError> {
        let x_ptr = arg1;
        let y_ptr = arg2;

        const { assert!(P::NB_LIMBS == W * 8) };
        let num_words = 2 * W;
        crate::memory::check_word_span(x_ptr, num_words)?;
        crate::memory::check_word_span(y_ptr, num_words)?;

        let x = rt.read_words_untraced(x_ptr, num_words);
        let y = rt.mr_slice(y_ptr, num_words);

        let modulus = const { FixedUint::<W>::from_le_bytes(P::MODULUS) };
        let a = FixedUint::<W>::from_words(&x);
        let b = FixedUint::<W>::from_words(&y);
        let value = match self.op {
            FieldOperation::Add => a.add_mod(b, modulus),
            FieldOperation::Sub => a.reduce(modulus).sub_mod(b.reduce(modulus), modulus),
            FieldOperation::Mul => a.mul_mod(b, modulus),
        };
        let mut result = [[0u32; W]; 2];
        let result = result.as_flattened_mut();
        value.write_words(result);

        rt.mw_slice(x_ptr, result);
        rt.record_words(&[&x, &y, result]);
        Ok(None)
    }
}
