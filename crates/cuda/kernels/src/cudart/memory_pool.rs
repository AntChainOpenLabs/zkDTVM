use crate::cudart::{
    binding::{
        cudaGetDevice, cudaMemAllocationHandleType_cudaMemHandleTypeNone,
        cudaMemAllocationType_cudaMemAllocationTypePinned, cudaMemLocation,
        cudaMemLocationType_cudaMemLocationTypeDevice,
        cudaMemPoolAttr_cudaMemPoolAttrReleaseThreshold, cudaMemPoolCreate, cudaMemPoolDestroy,
        cudaMemPoolProps, cudaMemPoolSetAttribute, cudaMemPool_t,
    },
    error::{cuda_check, CudaResult},
};
use std::{
    os::raw::c_void,
    ptr,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, MutexGuard, OnceLock,
    },
};

/// Shared owner of a device-local CUDA memory pool and its allocation lifetime tokens.
#[derive(Debug)]
pub struct CudaMemPool {
    /// Shared ownership of the pool handle; cloning CudaMemPool clones the Arc.
    /// PoolInner calls cudaMemPoolDestroy only after its last owner is dropped.
    /// Allocations retain allocator lifetime tokens so the pool remains valid
    /// until all allocations and other pool owners release their references.
    inner: Arc<PoolInner>,
}

#[derive(Debug)]
pub struct CudaMemPoolUsage {
    pub used: u64,
    pub reserved: u64,
    pub peak_used: u64,
    pub peak_reserved: u64,
    pub sampled_outside_peak: u64,
}

struct PoolInner {
    handle: cudaMemPool_t,
    device_id: u32,
    unconfirmed: AtomicBool,
    sampled_outside_peak: AtomicU64,
    cached_capacity: AtomicU64,
    staging: OnceLock<Mutex<super::allocation::DmaStaging>>,
    descriptor_park: OnceLock<Arc<super::allocation::PinnedParkPool<u8>>>,
    digest_park: OnceLock<Arc<super::allocation::PinnedParkPool<u32>>>,
}

impl std::fmt::Debug for PoolInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PoolInner")
            .field("handle", &self.handle)
            .field("device_id", &self.device_id)
            .finish()
    }
}

// CUDA memory-pool handles are process objects whose API is thread-safe; all
// ownership and destruction remains serialized by the Arc lifetime above.
unsafe impl Send for PoolInner {}
unsafe impl Sync for PoolInner {}

/// Non-operational token retained by allocations and device proving keys so
/// their allocator cannot be destroyed early.
#[derive(Clone, Debug)]
pub struct AllocatorLifetimeToken {
    _inner: Arc<PoolInner>,
}

impl AllocatorLifetimeToken {
    pub(crate) fn unconfirmed(&self) -> bool {
        self._inner.unconfirmed.load(Ordering::Acquire)
    }
}
impl Drop for PoolInner {
    fn drop(&mut self) {
        if self.handle.is_null() {
            return;
        }
        let Ok(_device) = super::resource::CudaDeviceScope::new(self.device_id as usize) else {
            return;
        };
        let _ = unsafe { cudaMemPoolDestroy(self.handle) };
        self.handle = ptr::null_mut();
    }
}

impl CudaMemPool {
    pub fn prepare_staging(
        &self,
        host: &Arc<prover_core::engine::working_set::WorkingSet>,
    ) -> Result<(), &'static str> {
        let staging = super::allocation::DmaStaging::new(host, self.device_id() as usize)?;
        self.inner
            .staging
            .set(Mutex::new(staging))
            .map_err(|_| "CUDA DMA staging already prepared")?;
        let descriptors = super::allocation::PinnedParkPool::new(
            host,
            self.device_id() as usize,
            4 << 20,
            "CUDA DMA descriptor slabs",
        );
        descriptors.preallocate(64 << 20)?;
        self.inner
            .descriptor_park
            .set(Arc::new(descriptors))
            .map_err(|_| "CUDA DMA descriptor park already prepared")
    }

    pub(crate) fn descriptor_park(&self) -> Option<&Arc<super::allocation::PinnedParkPool<u8>>> {
        self.inner.descriptor_park.get()
    }

    pub fn prepare_digest_park(
        &self,
        host: &Arc<prover_core::engine::working_set::WorkingSet>,
    ) -> Result<(), &'static str> {
        let pool = super::allocation::PinnedParkPool::<u32>::new(
            host,
            self.device_id() as usize,
            128 << 20,
            "CUDA Compact digest park",
        );
        pool.preallocate((host.limit() / 32).min(5 << 30))?;
        self.inner.digest_park.set(Arc::new(pool)).map_err(|_| "CUDA digest park already prepared")
    }

    pub(crate) fn digest_park(&self) -> Option<&Arc<super::allocation::PinnedParkPool<u32>>> {
        self.inner.digest_park.get()
    }

    pub fn share_digest_park(&self, owner: &Self) -> Result<(), &'static str> {
        let park = owner.digest_park().ok_or("unprepared CUDA digest park")?;
        self.inner
            .digest_park
            .set(Arc::clone(park))
            .map_err(|_| "CUDA digest park already prepared")
    }

    pub fn staging(&self) -> Option<MutexGuard<'_, super::allocation::DmaStaging>> {
        self.inner.staging.get().map(|slots| slots.lock().unwrap())
    }

    pub(crate) fn retain_unconfirmed(&self) {
        self.inner.unconfirmed.store(true, Ordering::Release);
    }
    pub(crate) fn unconfirmed(&self) -> bool {
        self.inner.unconfirmed.load(Ordering::Acquire)
    }

    fn attribute(&self, attribute: crate::cudart::binding::cudaMemPoolAttr) -> CudaResult<u64> {
        let mut value = 0u64;
        cuda_check(unsafe {
            crate::cudart::binding::cudaMemPoolGetAttribute(
                self.as_raw(),
                attribute,
                (&mut value as *mut u64).cast(),
            )
        })?;
        Ok(value)
    }

    /// Available capacity after the caller's phase completion barrier. Cached
    /// pool bytes are reusable; pending frees must first complete on their streams.
    pub fn available_bytes(&self) -> CudaResult<usize> {
        let _device = super::resource::CudaDeviceScope::new(self.device_id() as usize)?;
        use crate::cudart::binding::*;
        let used = self.attribute(cudaMemPoolAttr_cudaMemPoolAttrUsedMemCurrent)?;
        let reserved = self.attribute(cudaMemPoolAttr_cudaMemPoolAttrReservedMemCurrent)?;
        let (mut free, mut total) = (0, 0);
        cuda_check(unsafe { crate::cudart::binding::cudaMemGetInfo(&mut free, &mut total) })?;
        let outside = (total - free) as u64;
        self.inner
            .sampled_outside_peak
            .fetch_max(outside.saturating_sub(reserved), Ordering::Relaxed);
        let capacity = (free as u64).saturating_add(reserved);
        self.inner.cached_capacity.store(capacity, Ordering::Relaxed);
        Ok(capacity.saturating_sub(used) as usize)
    }

    /// Fast capacity estimate inside an admitted phase without calling `cudaMemGetInfo`.
    /// Reads only `UsedMemCurrent` from the pool and subtracts from the capacity cached
    /// at phase admission (falling back to `available_bytes` if uncached).
    pub fn fast_available_bytes(&self) -> CudaResult<usize> {
        let capacity = self.inner.cached_capacity.load(Ordering::Relaxed);
        if capacity == 0 {
            return self.available_bytes();
        }
        let used =
            self.attribute(crate::cudart::binding::cudaMemPoolAttr_cudaMemPoolAttrUsedMemCurrent)?;
        Ok(capacity.saturating_sub(used) as usize)
    }
    /// Read actual live and reserved high-water marks from this allocator.
    pub fn usage(&self) -> CudaResult<CudaMemPoolUsage> {
        use crate::cudart::binding::*;
        Ok(CudaMemPoolUsage {
            used: self.attribute(cudaMemPoolAttr_cudaMemPoolAttrUsedMemCurrent)?,
            reserved: self.attribute(cudaMemPoolAttr_cudaMemPoolAttrReservedMemCurrent)?,
            peak_used: self.attribute(cudaMemPoolAttr_cudaMemPoolAttrUsedMemHigh)?,
            peak_reserved: self.attribute(cudaMemPoolAttr_cudaMemPoolAttrReservedMemHigh)?,
            sampled_outside_peak: self.inner.sampled_outside_peak.load(Ordering::Relaxed),
        })
    }

    pub fn reset_usage_peaks(&self) -> CudaResult<()> {
        use crate::cudart::binding::*;
        for attr in [
            cudaMemPoolAttr_cudaMemPoolAttrUsedMemHigh,
            cudaMemPoolAttr_cudaMemPoolAttrReservedMemHigh,
        ] {
            let mut value = 0u64;
            cuda_check(unsafe {
                cudaMemPoolSetAttribute(self.as_raw(), attr, (&mut value as *mut u64).cast())
            })?;
        }
        self.inner.sampled_outside_peak.store(0, Ordering::Relaxed);
        self.available_bytes().map(|_| ())
    }
    pub fn create_perf() -> CudaResult<Self> {
        let mut device_id = 0;
        cuda_check(unsafe { cudaGetDevice(&mut device_id) })?;

        let props = cudaMemPoolProps {
            allocType: cudaMemAllocationType_cudaMemAllocationTypePinned,
            handleTypes: cudaMemAllocationHandleType_cudaMemHandleTypeNone,
            location: cudaMemLocation {
                type_: cudaMemLocationType_cudaMemLocationTypeDevice,
                id: device_id,
            },
            win32SecurityAttributes: ptr::null_mut(),
            maxSize: 0,
            usage: 0,
            reserved: [0; 54],
        };

        let mut handle = ptr::null_mut();
        cuda_check(unsafe { cudaMemPoolCreate(&mut handle, &props) })?;
        let mem_pool = Self {
            inner: Arc::new(PoolInner {
                handle,
                device_id: device_id as u32,
                unconfirmed: AtomicBool::new(false),
                sampled_outside_peak: AtomicU64::new(0),
                cached_capacity: AtomicU64::new(0),
                staging: OnceLock::new(),
                digest_park: OnceLock::new(),
                descriptor_park: OnceLock::new(),
            }),
        };
        // Keep freed allocations available until the caller trims this pool.
        let mut threshold = u64::MAX;
        cuda_check(unsafe {
            cudaMemPoolSetAttribute(
                handle,
                cudaMemPoolAttr_cudaMemPoolAttrReleaseThreshold,
                (&mut threshold as *mut u64).cast::<c_void>(),
            )
        })?;

        Ok(mem_pool)
    }

    pub fn as_raw(&self) -> cudaMemPool_t {
        self.inner.handle
    }

    pub fn device_id(&self) -> u32 {
        self.inner.device_id
    }

    /// Retain the pool owner independently of this handle, preventing destruction/reuse.
    pub fn lifetime_token(&self) -> AllocatorLifetimeToken {
        AllocatorLifetimeToken { _inner: Arc::clone(&self.inner) }
    }
}

impl Clone for CudaMemPool {
    fn clone(&self) -> Self {
        // Clone the Arc, not the raw handle; only the final PoolInner drop destroys the pool.
        Self { inner: Arc::clone(&self.inner) }
    }
}
unsafe impl Send for CudaMemPool {}
unsafe impl Sync for CudaMemPool {}
