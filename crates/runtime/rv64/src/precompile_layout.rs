use crate::syscalls::SyscallCode;

/// Arithmetic words in capture order. The memory adapter owns the addresses.
#[derive(Clone, Copy)]
pub struct InPlace<'a> {
    pub before: &'a [u32],
    pub rhs: &'a [u32],
    pub after: &'a [u32],
}

impl<'a> InPlace<'a> {
    pub fn new(words: &'a [u32], lhs_len: usize) -> Self {
        let (before, rest) = words.split_at(lhs_len);
        let (rhs, after) = rest.split_at(rest.len() - lhs_len);
        Self { before, rhs, after }
    }
}

impl SyscallCode {
    pub fn field_operation(self) -> crate::field_op::FieldOperation {
        use crate::field_op::FieldOperation::{Add, Mul, Sub};
        use SyscallCode::*;
        match self {
            BN254_FP_ADD | BLS12381_FP_ADD | BN254_FP2_ADD | BLS12381_FP2_ADD => Add,
            BN254_FP_SUB | BLS12381_FP_SUB | BN254_FP2_SUB | BLS12381_FP2_SUB => Sub,
            BN254_FP_MUL | BLS12381_FP_MUL | BN254_FP2_MUL | BLS12381_FP2_MUL => Mul,
            _ => unreachable!("field syscall"),
        }
    }
}
