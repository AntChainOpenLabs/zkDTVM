use curves::{fixed_uint::FixedUint, weierstrass::FpOpField};
use std::marker::PhantomData;

use rv32::field_op::FieldOperation;

use crate::syscalls::{GuestCallContext, Syscall, SyscallCode};

pub struct Fp2AddSubSyscall<P, const W: usize> {
    op: FieldOperation,
    _marker: PhantomData<P>,
}

impl<P, const W: usize> Fp2AddSubSyscall<P, W> {
    pub const fn new(op: FieldOperation) -> Self {
        Self { op, _marker: PhantomData }
    }
}

impl<P: FpOpField, const W: usize> Syscall for Fp2AddSubSyscall<P, W> {
    fn execute<C: GuestCallContext>(
        &self,
        rt: &mut C,
        syscall_code: SyscallCode,
        arg1: u32,
        arg2: u32,
    ) -> Result<Option<u32>, crate::RunError> {
        let x_ptr = arg1;
        let y_ptr = arg2;

        const { assert!(P::NB_LIMBS == W * 8) };
        let num_words = 4 * W;
        crate::memory::check_word_span(x_ptr, num_words)?;
        crate::memory::check_word_span(y_ptr, num_words)?;
        if rt.try_fp2(P::FIELD_TYPE, x_ptr, y_ptr, self.op) {
            return Ok(None);
        }

        let x = rt.read_words_untraced(x_ptr, num_words);
        let y = rt.mr_slice(y_ptr, num_words);

        let modulus = const { FixedUint::<W>::from_le_bytes(P::MODULUS) };
        let mut result = [[0u32; W]; 4];
        let result = result.as_flattened_mut();
        for ((a, b), out) in
            x.chunks_exact(2 * W).zip(y.chunks_exact(2 * W)).zip(result.chunks_exact_mut(2 * W))
        {
            let (a, b) = (FixedUint::<W>::from_words(a), FixedUint::<W>::from_words(b));
            let value = match self.op {
                FieldOperation::Add => a.checked_add_mod_1bit(b, modulus),
                FieldOperation::Sub => a.checked_sub_mod_1bit(b, modulus),
                FieldOperation::Mul => unreachable!("FP2 add/sub operation"),
            }
            .ok_or(crate::RunError::InvalidSyscallUsage(u64::from(syscall_code.syscall_id())))?;
            value.write_words(out);
        }
        rt.mw_slice(x_ptr, result);
        rt.record_words(&[&x, &y, result]);
        Ok(None)
    }
}
