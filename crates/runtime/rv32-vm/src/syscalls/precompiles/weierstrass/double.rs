use std::marker::PhantomData;

use curves::EllipticCurve;

use crate::syscalls::{precompiles::ec_double, GuestCallContext, Syscall, SyscallCode};

pub(crate) struct WeierstrassDoubleAssignSyscall<E: EllipticCurve> {
    _phantom: std::marker::PhantomData<E>,
}

impl<E: EllipticCurve> WeierstrassDoubleAssignSyscall<E> {
    /// Create a new instance of the [`WeierstrassDoubleAssignSyscall`].
    pub const fn new() -> Self {
        Self { _phantom: PhantomData }
    }
}

impl<E: EllipticCurve> Syscall for WeierstrassDoubleAssignSyscall<E> {
    fn execute<C: GuestCallContext>(
        &self,
        rt: &mut C,
        syscall_code: SyscallCode,
        arg1: u32,
        arg2: u32,
    ) -> Result<Option<u32>, crate::RunError> {
        if arg2 != 0 {
            return Err(crate::RunError::InvalidSyscallUsage(syscall_code.syscall_id().into()));
        }
        if rt.try_affine_256(E::CURVE_TYPE, arg1, arg2, false)? {
            return Ok(None);
        }
        ec_double::<E, C>(rt, arg1, arg2, syscall_code)?;
        Ok(None)
    }
}
