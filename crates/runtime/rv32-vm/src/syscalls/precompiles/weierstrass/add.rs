use std::marker::PhantomData;

use curves::EllipticCurve;

use crate::syscalls::{precompiles::ec_add, GuestCallContext, Syscall, SyscallCode};

pub(crate) struct WeierstrassAddAssignSyscall<E: EllipticCurve> {
    _phantom: PhantomData<E>,
}

impl<E: EllipticCurve> WeierstrassAddAssignSyscall<E> {
    /// Create a new instance of the [`WeierstrassAddAssignSyscall`].
    pub const fn new() -> Self {
        Self { _phantom: PhantomData }
    }
}

impl<E: EllipticCurve> Syscall for WeierstrassAddAssignSyscall<E> {
    fn execute<C: GuestCallContext>(
        &self,
        rt: &mut C,
        syscall_code: SyscallCode,
        arg1: u32,
        arg2: u32,
    ) -> Result<Option<u32>, crate::RunError> {
        if rt.try_affine_256(E::CURVE_TYPE, arg1, arg2, true)? {
            return Ok(None);
        }
        ec_add::<E, C>(rt, arg1, arg2, syscall_code)?;
        Ok(None)
    }
}
