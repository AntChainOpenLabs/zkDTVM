use crate::syscalls::SyscallCode;

#[derive(Clone, Copy)]
pub struct CallHeader {
    pub guest_step: u32,
    pub code: SyscallCode,
    pub arg0: u32,
    pub arg1: u32,
    pub imm16: u16,
    pub next_pc: u32,
    pub returned: u32,
    pub u256_ptrs: Option<[u32; 2]>,
    pub words_len: u32,
}

/// Borrowed operands in the order captured by the guest memory interface.
#[derive(Clone, Copy)]
pub struct CallRef<'a> {
    pub step: u32,
    pub code: SyscallCode,
    pub arg0: u32,
    pub arg1: u32,
    pub imm16: u16,
    pub u256_ptrs: Option<[u32; 2]>,
    pub words: &'a [u32],
}

#[derive(Clone, Copy)]
pub struct InPlace<'a> {
    pub before: &'a [u32],
    pub rhs: &'a [u32],
    pub after: &'a [u32],
}

impl<'a> CallRef<'a> {
    pub fn new(header: CallHeader, words: &'a [u32]) -> Self {
        debug_assert_eq!(header.words_len as usize, words.len());
        Self {
            step: header.guest_step,
            code: header.code,
            arg0: header.arg0,
            arg1: header.arg1,
            imm16: header.imm16,
            u256_ptrs: header.u256_ptrs,
            words,
        }
    }

    pub fn header(self) -> CallHeader {
        CallHeader {
            guest_step: self.step,
            code: self.code,
            arg0: self.arg0,
            arg1: self.arg1,
            imm16: self.imm16,
            next_pc: 0,
            returned: 0,
            u256_ptrs: self.u256_ptrs,
            words_len: self.words.len() as u32,
        }
    }

    pub fn in_place(self, lhs_len: usize) -> InPlace<'a> {
        let (before, rest) = self.words.split_at(lhs_len);
        let (rhs, after) = rest.split_at(rest.len() - lhs_len);
        InPlace { before, rhs, after }
    }

    pub fn field_operation(self) -> crate::field_op::FieldOperation {
        use crate::field_op::FieldOperation::{Add, Mul, Sub};
        use SyscallCode::*;
        match self.code {
            BN254_FP_ADD | BLS12381_FP_ADD | BN254_FP2_ADD | BLS12381_FP2_ADD => Add,
            BN254_FP_SUB | BLS12381_FP_SUB | BN254_FP2_SUB | BLS12381_FP2_SUB => Sub,
            BN254_FP_MUL | BLS12381_FP_MUL | BN254_FP2_MUL | BLS12381_FP2_MUL => Mul,
            _ => unreachable!("field syscall"),
        }
    }
}
