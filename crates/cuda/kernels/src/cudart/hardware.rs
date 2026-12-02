use super::{
    binding::{
        cudaDeviceAttr_cudaDevAttrComputeCapabilityMajor as COMPUTE_MAJOR,
        cudaDeviceAttr_cudaDevAttrComputeCapabilityMinor as COMPUTE_MINOR,
        cudaDeviceAttr_cudaDevAttrMultiProcessorCount as MULTIPROCESSORS, cudaDeviceGetAttribute,
        cudaError_cudaErrorInvalidDevice,
    },
    error::{cuda_check, CudaError, CudaResult},
};

#[derive(Clone, Copy, Debug)]
pub struct DeviceHardwareInfo {
    pub multiprocessors: u32,
    pub compute_capability: [u32; 2],
}

impl DeviceHardwareInfo {
    pub fn query(device_id: usize) -> CudaResult<Self> {
        let device = i32::try_from(device_id)
            .map_err(|_| CudaError::new(cudaError_cudaErrorInvalidDevice))?;
        let read = |attribute| {
            let mut result = 0;
            // CUDA writes one integer through this pointer before returning.
            cuda_check(unsafe { cudaDeviceGetAttribute(&mut result, attribute, device) })?;
            Ok::<_, CudaError>(result as u32)
        };
        Ok(Self {
            multiprocessors: read(MULTIPROCESSORS)?,
            compute_capability: [read(COMPUTE_MAJOR)?, read(COMPUTE_MINOR)?],
        })
    }
}
