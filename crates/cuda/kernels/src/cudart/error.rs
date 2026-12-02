use std::{
    error::Error,
    ffi::{c_char, CStr},
    fmt::{Debug, Display},
};

use crate::cudart::binding::{
    cudaError, cudaError_cudaSuccess, cudaGetErrorName, cudaGetErrorString,
};

#[derive(Clone, Copy)]
pub struct CudaError {
    pub error_number: cudaError,
    pub allocation_bytes: Option<usize>,
}

impl CudaError {
    pub fn new(error_number: cudaError) -> Self {
        Self { error_number, allocation_bytes: None }
    }
}

impl Display for CudaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.error_message_str())
    }
}

impl Debug for CudaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaError")
            .field("error_number", &self.error_number)
            .field("error_name", &self.error_name_str())
            .field("error_message", &self.error_message_str())
            .field("allocation_bytes", &self.allocation_bytes)
            .finish()
    }
}
impl Error for CudaError {}

pub type CudaResult<T> = Result<T, CudaError>;

#[track_caller]
pub fn cuda_check(error: cudaError) -> CudaResult<()> {
    check(error, None)
}

#[track_caller]
pub(crate) fn cuda_check_allocation(error: cudaError, bytes: usize) -> CudaResult<()> {
    check(error, Some(bytes))
}

#[track_caller]
fn check(error: cudaError, allocation_bytes: Option<usize>) -> CudaResult<()> {
    if error == cudaError_cudaSuccess {
        Ok(())
    } else {
        let error = CudaError { error_number: error, allocation_bytes };
        super::resource::report_active_error(&error);
        Err(error)
    }
}

impl CudaError {
    fn ptr_to_str(ptr: *const c_char) -> String {
        if ptr.is_null() {
            return "<null>".to_string();
        }
        unsafe { CStr::from_ptr(ptr).to_string_lossy().into_owned() }
    }

    fn error_name_str(&self) -> String {
        Self::ptr_to_str(unsafe { cudaGetErrorName(self.error_number) })
    }

    fn error_message_str(&self) -> String {
        Self::ptr_to_str(unsafe { cudaGetErrorString(self.error_number) })
    }
}
