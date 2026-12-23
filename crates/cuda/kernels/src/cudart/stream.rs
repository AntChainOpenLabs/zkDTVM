use std::{os::raw::c_int, ptr};

use crate::cudart::{
    binding::{
        cudaEventCreateWithFlags, cudaEventDestroy, cudaEventDisableTiming, cudaEventElapsedTime,
        cudaEventRecord, cudaEventSynchronize, cudaEvent_t, cudaGetDevice,
        cudaStreamCreateWithFlags, cudaStreamDestroy, cudaStreamNonBlocking, cudaStreamSynchronize,
        cudaStreamWaitEvent, cudaStream_t,
    },
    error::{cuda_check, CudaResult},
};

/// Own a CUDA stream bound to its creation device.
#[derive(Debug)]
pub struct CudaStream {
    handle: cudaStream_t,
    device_id: c_int,
}

unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    fn current_device() -> CudaResult<c_int> {
        let mut device = 0;
        cuda_check(unsafe { cudaGetDevice(&mut device) })?;
        Ok(device)
    }

    /// Create an owned non-blocking stream on the current device.
    pub fn new() -> CudaResult<Self> {
        let device_id = Self::current_device()?;
        let mut handle = ptr::null_mut();
        cuda_check(unsafe { cudaStreamCreateWithFlags(&mut handle, cudaStreamNonBlocking) })?;
        Ok(Self { handle, device_id })
    }

    /// Block the host until queued work completes, returning asynchronous CUDA errors.
    pub fn synchronize(&self) -> CudaResult<()> {
        cuda_check(unsafe { cudaStreamSynchronize(self.handle) })
    }

    /// Return the creation device.
    pub fn device(&self) -> CudaResult<c_int> {
        Ok(self.device_id)
    }

    /// Queue a device-side dependency on `event`; this does not synchronize the host.
    pub fn wait_event(&self, event: &CudaEvent) -> CudaResult<()> {
        cuda_check(unsafe { cudaStreamWaitEvent(self.handle, event.handle, 0) })
    }

    /// Borrow the native handle without transferring ownership or extending its lifetime.
    pub fn as_raw(&self) -> cudaStream_t {
        self.handle
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if self.handle.is_null() {
            return;
        }

        let Ok(_device) = super::resource::CudaDeviceScope::new(self.device_id as usize) else {
            return;
        };
        let _ = unsafe { cudaStreamDestroy(self.handle) };
        self.handle = ptr::null_mut();
    }
}

/// A CUDA event bound to its creation device.
#[derive(Debug)]
pub struct CudaEvent {
    handle: cudaEvent_t,
    device_id: c_int,
}
// The runtime event handle can be waited on by host threads on its device.
unsafe impl Send for CudaEvent {}
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    /// Create a timing-disabled event for stream dependencies.
    pub fn new() -> CudaResult<Self> {
        Self::with_flags(cudaEventDisableTiming)
    }

    /// Create an event that records device time.
    pub fn timed() -> CudaResult<Self> {
        Self::with_flags(0)
    }

    fn with_flags(flags: u32) -> CudaResult<Self> {
        let device_id = CudaStream::current_device()?;
        let mut handle = ptr::null_mut();
        cuda_check(unsafe { cudaEventCreateWithFlags(&mut handle, flags) })?;
        Ok(Self { handle, device_id })
    }

    /// Read the interval between two completed timing events on the same device.
    pub fn elapsed_ms(&self, end: &Self) -> CudaResult<f32> {
        let _guard = super::resource::CudaDeviceScope::new(self.device_id as usize)?;
        let mut elapsed = 0.0;
        cuda_check(unsafe { cudaEventElapsedTime(&mut elapsed, self.handle, end.handle) })?;
        Ok(elapsed)
    }

    /// Record completion of preceding work in this stream without blocking the host.
    pub fn record(&self, stream: &CudaStream) -> CudaResult<()> {
        cuda_check(unsafe { cudaEventRecord(self.handle, stream.handle) })
    }

    pub fn synchronize(&self) -> CudaResult<()> {
        let _device = super::resource::CudaDeviceScope::new(self.device_id as usize)?;
        cuda_check(unsafe { cudaEventSynchronize(self.handle) })
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if self.handle.is_null() {
            return;
        }

        let Ok(_device) = super::resource::CudaDeviceScope::new(self.device_id as usize) else {
            return;
        };
        let _ = unsafe { cudaEventDestroy(self.handle) };
        self.handle = ptr::null_mut();
    }
}
