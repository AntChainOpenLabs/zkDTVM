use rv64::native_record::CpuStepRecord;
use std::{
    alloc::Layout,
    ops::Range,
    os::raw::c_void,
    ptr,
    sync::{Arc, Mutex},
};

use crate::cudart::{
    binding::{
        cudaDeviceCanAccessPeer, cudaError_cudaErrorNotSupported,
        cudaError_cudaErrorPeerAccessUnsupported, cudaFree, cudaFreeAsync, cudaFreeHost,
        cudaGetDevice, cudaHostAlloc, cudaHostAllocDefault, cudaHostAllocPortable, cudaMalloc,
        cudaMallocAsync, cudaMallocFromPoolAsync, cudaMemAccessDesc,
        cudaMemAccessFlags_cudaMemAccessFlagsProtRead, cudaMemLocation,
        cudaMemLocationType_cudaMemLocationTypeDevice, cudaMemPoolSetAccess, cudaMemcpy,
        cudaMemcpy2DAsync, cudaMemcpyAsync, cudaMemcpyKind_cudaMemcpyDeviceToHost,
        cudaMemcpyKind_cudaMemcpyHostToDevice, cudaMemcpyPeerAsync,
    },
    error::{cuda_check, cuda_check_allocation, CudaResult},
    memory_pool::{AllocatorLifetimeToken, CudaMemPool},
    resource::CudaDeviceScope,
    stream::{CudaEvent, CudaStream},
};

fn can_read_peer(source: &CudaMemPool, destination: &CudaMemPool) -> CudaResult<bool> {
    let mut direct = 0;
    cuda_check(unsafe {
        cudaDeviceCanAccessPeer(
            &mut direct,
            destination.device_id() as i32,
            source.device_id() as i32,
        )
    })?;
    Ok(direct != 0)
}

/// Copy a device allocation suffix to another CUDA device. The return boundary
/// confirms that the source no longer has a reader on the peer.
///
/// # Safety
/// Earlier writes to the source must be ordered on `from`. The caller holds
/// exclusive scheduling authority for the two pools for the transfer.
pub unsafe fn copy_peer_tail<T: Copy>(
    source: &DeviceAllocation<T>,
    first: usize,
    from: &Arc<CudaStream>,
    source_pool: &CudaMemPool,
    to: &Arc<CudaStream>,
    peer_pool: &CudaMemPool,
    park: &PinnedParkPool<u8>,
) -> Result<DeviceAllocation<T>, &'static str> {
    let _peer =
        CudaDeviceScope::new(peer_pool.device_id() as usize).map_err(|_| "bind peer target")?;
    let dest =
        DeviceAllocation::<T>::alloc_async_from_pool(source.len() - first, to.clone(), peer_pool)
            .map_err(|_| "allocate peer buffer")?;
    let from_device = source_pool.device_id() as i32;
    let to_device = peer_pool.device_id() as i32;
    if dest.byte_len() != 0
        && can_read_peer(source_pool, peer_pool).map_err(|_| "query peer access")?
    {
        let access = cudaMemAccessDesc {
            location: cudaMemLocation {
                type_: cudaMemLocationType_cudaMemLocationTypeDevice,
                id: to_device,
            },
            flags: cudaMemAccessFlags_cudaMemAccessFlagsProtRead,
        };
        let ready = {
            let _source =
                CudaDeviceScope::new(from_device as usize).map_err(|_| "bind peer source")?;
            let access = unsafe { cudaMemPoolSetAccess(source_pool.as_raw(), &access, 1) };
            if access == cudaError_cudaErrorNotSupported
                || access == cudaError_cudaErrorPeerAccessUnsupported
            {
                None
            } else {
                cuda_check(access).map_err(|_| "grant peer peer access")?;
                let ready = CudaEvent::new().map_err(|_| "create peer peer event")?;
                ready.record(from).map_err(|_| "record peer source completion")?;
                Some(ready)
            }
        };
        if let Some(ready) = ready {
            to.wait_event(&ready).map_err(|_| "wait for peer source")?;
            let copied = unsafe {
                cudaMemcpyPeerAsync(
                    dest.as_mut_ptr().cast(),
                    to_device,
                    source.as_ptr().add(first).cast(),
                    from_device,
                    dest.byte_len(),
                    to.as_raw(),
                )
            };
            if copied != cudaError_cudaErrorNotSupported
                && copied != cudaError_cudaErrorPeerAccessUnsupported
            {
                let completed = to.synchronize();
                if completed.is_err() {
                    source_pool.retain_unconfirmed();
                    peer_pool.retain_unconfirmed();
                }
                cuda_check(copied).and(completed).map_err(|_| "copy peer across peers")?;
                return Ok(dest);
            }
        }
    }
    let mut previous = None::<HostUpload<HostUpload<ParkRange<u8>>>>;
    for offset in (0..dest.byte_len()).step_by(STAGING_TILE_BYTES) {
        let size = STAGING_TILE_BYTES.min(dest.byte_len() - offset);
        let download = {
            let _source = CudaDeviceScope::new(source_pool.device_id() as usize)
                .map_err(|_| "bind peer source")?;
            unsafe {
                HostUpload::download_at(
                    park.checkout(size)?,
                    source,
                    first * size_of::<T>() + offset,
                    from,
                    source_pool,
                )
            }
            .map_err(|_| "download peer buffer")?
        };
        if let Some(upload) = previous.take() {
            upload.wait().map_err(|_| "retire peer upload")?;
        }
        previous = Some(
            download.upload_into(&dest, offset, to, peer_pool).map_err(|_| "upload peer buffer")?,
        );
    }
    if let Some(upload) = previous {
        upload.wait().map_err(|_| "retire peer upload")?;
    }
    Ok(dest)
}

/// Plain old data safe to initialize from raw device-to-host DMA bytes.
///
/// # Safety
/// Implementing types must be `Copy + 'static`, have no destructor or pointers,
/// and have no invalid bit patterns for values produced by device kernels.
pub unsafe trait DevicePlain: Copy + 'static {}

unsafe impl DevicePlain for u8 {}
unsafe impl DevicePlain for u16 {}
unsafe impl DevicePlain for u32 {}
unsafe impl DevicePlain for u64 {}
unsafe impl DevicePlain for i32 {}
unsafe impl DevicePlain for i64 {}
unsafe impl DevicePlain for f32 {}
unsafe impl DevicePlain for f64 {}
unsafe impl DevicePlain for prover_core::KoalaBear {}
unsafe impl DevicePlain
    for p3_field::extension::QuinticTrinomialExtensionField<prover_core::KoalaBear>
{
}
unsafe impl<T: DevicePlain, const N: usize> DevicePlain for [T; N] {}

/// Immutable page-locked host backing for persistent DMA results. The data
/// and its charge retire together after the last CPU reader.
pub struct PinnedHostBuffer<T: DevicePlain, S> {
    ptr: *mut T,
    len: usize,
    storage: std::mem::ManuallyDrop<S>,
    device: usize,
}
unsafe impl<T: DevicePlain + Send, S: Send> Send for PinnedHostBuffer<T, S> {}
unsafe impl<T: DevicePlain + Sync, S: Sync> Sync for PinnedHostBuffer<T, S> {}
impl<T: DevicePlain, S> PinnedHostBuffer<T, S> {
    pub(crate) fn allocate(len: usize, storage: S, device: usize) -> CudaResult<Self> {
        let _device = super::resource::CudaDeviceScope::new(device)?;
        let mut ptr = ptr::null_mut();
        cuda_check(unsafe { cudaHostAlloc(&mut ptr, byte_len::<T>(len), cudaHostAllocPortable) })?;
        Ok(Self { ptr: ptr.cast(), len, storage: std::mem::ManuallyDrop::new(storage), device })
    }

    pub(crate) fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }
    pub(crate) fn as_raw_ptr(&self) -> *mut T {
        self.ptr
    }
}

impl<T: DevicePlain, S> std::ops::Deref for PinnedHostBuffer<T, S> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // Only a completed download publishes this immutable view.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}
impl<T: DevicePlain, S> Drop for PinnedHostBuffer<T, S> {
    fn drop(&mut self) {
        let released = if self.len != 0 {
            super::resource::CudaDeviceScope::new(self.device)
                .and_then(|_device| cuda_check(unsafe { cudaFreeHost(self.ptr.cast()) }))
        } else {
            Ok(())
        };
        match released {
            Ok(()) => unsafe {
                std::mem::ManuallyDrop::drop(&mut self.storage);
            },
            // Failed release retains both the allocation and its charge.
            Err(error) => tracing::error!("CUDA pinned host owner retained: {error}"),
        }
    }
}

type HostLease = prover_core::engine::working_set::Lease;

struct ParkSlab<T: DevicePlain> {
    data: PinnedHostBuffer<T, HostLease>,
    free: Mutex<Vec<Range<usize>>>,
}

/// Persistent, budgeted backing shared by DMA results across requests.
pub struct PinnedParkPool<T: DevicePlain> {
    slabs: Mutex<Vec<Arc<ParkSlab<T>>>>,
    host: Arc<prover_core::engine::working_set::WorkingSet>,
    device: usize,
    chunk: usize,
    label: &'static str,
}

impl<T: DevicePlain> PinnedParkPool<T> {
    pub fn new(
        host: &Arc<prover_core::engine::working_set::WorkingSet>,
        device: usize,
        chunk_bytes: usize,
        label: &'static str,
    ) -> Self {
        Self {
            slabs: Default::default(),
            host: Arc::clone(host),
            device,
            chunk: chunk_bytes / size_of::<T>(),
            label,
        }
    }

    fn allocate(&self, len: usize) -> Result<Arc<ParkSlab<T>>, &'static str> {
        let lease = self
            .host
            .reserve(len * size_of::<T>(), self.label)
            .map_err(|_| "pinned park host capacity")?;
        let data = PinnedHostBuffer::allocate(len, lease, self.device)
            .map_err(|_| "pinned park allocation")?;
        Ok(Arc::new(ParkSlab { data, free: Mutex::new(vec![0..len]) }))
    }

    pub fn preallocate(&self, bytes: usize) -> Result<(), &'static str> {
        let mut slabs = self.slabs.lock().unwrap();
        let len = bytes / size_of::<T>();
        let mut allocated = slabs.iter().map(|slab| slab.data.len).sum::<usize>();
        while allocated < len {
            slabs.push(self.allocate(self.chunk)?);
            allocated += self.chunk;
        }
        Ok(())
    }

    pub fn checkout(&self, len: usize) -> Result<ParkRange<T>, &'static str> {
        fn take<T: DevicePlain>(slab: &Arc<ParkSlab<T>>, len: usize) -> Option<ParkRange<T>> {
            let mut free = slab.free.lock().unwrap();
            let index = free.iter().position(|span| span.len() >= len)?;
            let start = free[index].start;
            free[index].start += len;
            if free[index].is_empty() {
                free.remove(index);
            }
            Some(ParkRange { slab: Arc::clone(slab), start, len })
        }
        let mut slabs = self.slabs.lock().unwrap();
        if let Some(range) = slabs.iter().find_map(|slab| take(slab, len)) {
            return Ok(range);
        }
        let slab = self.allocate(self.chunk.max(len))?;
        if prover_core::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics",
                "ZKDTVM_CUDA_PINNED_PARK_GROW source={:?} bytes={}",
                self.label,
                slab.data.len * size_of::<T>()
            );
        }
        let range = take(&slab, len).unwrap();
        slabs.push(slab);
        Ok(range)
    }
}

struct ReplayRange(ParkRange<u8>);

// SAFETY: checkout gives this owner an exclusive, aligned range of whole CPU step records.
unsafe impl rv64::witness::ReplayStorage<CpuStepRecord> for ReplayRange {
    fn slots(&self) -> &[std::mem::MaybeUninit<CpuStepRecord>] {
        let start = unsafe { self.0.slab.data.as_raw_ptr().add(self.0.start) };
        let rows = self.0.len / size_of::<CpuStepRecord>();
        unsafe { std::slice::from_raw_parts(start.cast(), rows) }
    }

    fn slots_mut(&mut self) -> &mut [std::mem::MaybeUninit<CpuStepRecord>] {
        let rows = self.0.len / size_of::<CpuStepRecord>();
        unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast(), rows) }
    }
}

// Parked matrices can have odd byte lengths. Check the actual candidate
// address and leave both pieces of the unused span available for DMA.
fn take_replay_span(
    free: &mut Vec<Range<usize>>,
    base: *const u8,
    bytes: usize,
    first_misaligned: &mut bool,
) -> Option<usize> {
    for i in 0..free.len() {
        let span = &free[i];
        if span.len() < bytes {
            continue;
        }
        let pad = base.wrapping_add(span.start).align_offset(std::mem::align_of::<CpuStepRecord>());
        // An aligned first fit would have succeeded immediately.
        *first_misaligned |= pad != 0;
        if pad > span.len() - bytes {
            continue;
        }
        let start = span.start + pad;
        let end = start + bytes;
        let limit = span.end;
        if pad == 0 {
            free[i].start = end;
            if end == limit {
                free.remove(i);
            }
        } else {
            free[i].end = start;
            if end < limit {
                free.insert(i + 1, end..limit);
            }
        }
        return Some(start);
    }
    None
}

impl PinnedParkPool<u8> {
    /// Borrow idle pinned space for replay without waiting for a parked matrix or growing the pool.
    pub fn try_replay(&self, rows: usize) -> Option<rv64::witness::ReplayBuffer<CpuStepRecord>> {
        let bytes = rows.checked_mul(size_of::<CpuStepRecord>())?;
        if bytes == 0 {
            return None;
        }
        let mut first_misaligned = false;
        let range = self.slabs.lock().unwrap().iter().find_map(|slab| {
            let start = take_replay_span(
                &mut slab.free.lock().unwrap(),
                slab.data.as_raw_ptr(),
                bytes,
                &mut first_misaligned,
            )?;
            Some(ParkRange { slab: Arc::clone(slab), start, len: bytes })
        });
        if prover_core::witness_diagnostics() {
            tracing::debug!(target: "zkdtvm::diagnostics",
                "CPU_REPLAY_ALLOC bytes={bytes} first_misaligned={first_misaligned} pinned={}",
                range.is_some()
            );
        }
        let range = range?;
        Some(rv64::witness::ReplayBuffer::pinned(Arc::new(ReplayRange(range))))
    }
}

pub struct ParkRange<T: DevicePlain> {
    slab: Arc<ParkSlab<T>>,
    start: usize,
    len: usize,
}

impl<T: DevicePlain> ParkRange<T> {
    pub(crate) fn len(&self) -> usize {
        self.len
    }
    pub(crate) fn as_mut_ptr(&mut self) -> *mut T {
        unsafe { self.slab.data.as_raw_ptr().add(self.start) }
    }
    pub(crate) unsafe fn completed(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.slab.data.as_raw_ptr().add(self.start), self.len) }
    }
}

impl<T: DevicePlain> Drop for ParkRange<T> {
    fn drop(&mut self) {
        return_park_span(&mut self.slab.free.lock().unwrap(), self.start..self.start + self.len);
    }
}

fn return_park_span(free: &mut Vec<Range<usize>>, mut range: Range<usize>) {
    let at = free.partition_point(|span| span.start < range.start);
    let mut begin = at;
    let mut end = at;
    if at > 0 && free[at - 1].end == range.start {
        begin -= 1;
        range.start = free[begin].start;
    }
    if at < free.len() && free[at].start == range.end {
        end += 1;
        range.end = free[at].end;
    }
    free.splice(begin..end, [range]);
}

pub const STAGING_TILE_BYTES: usize = 32 << 20;
const DESCRIPTOR_BYTES: usize = 1 << 20;

/// Short-lived H2D tiles. The DMA event protects the host bytes; the caller's
/// stream orders its device scratch independently of these slots.
pub struct DmaStaging {
    slots: [DmaSlot; 2],
    next: usize,
}

struct DmaSlot {
    bytes: Option<PinnedHostBuffer<u8, prover_core::engine::working_set::Lease>>,
    event: CudaEvent,
    pending: bool,
}

impl Drop for DmaSlot {
    fn drop(&mut self) {
        if self.pending && self.event.synchronize().is_err() {
            std::mem::forget(self.bytes.take());
        }
    }
}

impl DmaStaging {
    pub(crate) fn new(
        host: &Arc<prover_core::engine::working_set::WorkingSet>,
        device: usize,
    ) -> Result<Self, &'static str> {
        let _device = CudaDeviceScope::new(device).map_err(|_| "select CUDA DMA staging device")?;
        let slot = || -> Result<DmaSlot, &'static str> {
            let lease = host
                .reserve(STAGING_TILE_BYTES, "CUDA DMA staging tile")
                .map_err(|_| "CUDA DMA staging host capacity")?;
            let mut bytes = PinnedHostBuffer::<u8, _>::allocate(STAGING_TILE_BYTES, lease, device)
                .map_err(|_| "CUDA DMA staging allocation")?;
            unsafe { bytes.as_mut_ptr().write_bytes(0, STAGING_TILE_BYTES) };
            let event = CudaEvent::new().map_err(|_| "CUDA DMA staging event")?;
            Ok(DmaSlot { bytes: Some(bytes), event, pending: false })
        };
        Ok(Self { slots: [slot()?, slot()?], next: 0 })
    }

    pub fn upload<T: Copy>(
        &mut self,
        target: &DeviceAllocation<T>,
        offset: usize,
        len: usize,
        stream: &CudaStream,
        fill: impl FnOnce(&mut [u8]),
    ) -> CudaResult<()> {
        assert!(len <= STAGING_TILE_BYTES && offset + len <= target.byte_len());
        if len == 0 {
            return Ok(());
        }
        let slot = &mut self.slots[self.next];
        self.next ^= 1;
        if slot.pending {
            slot.event.synchronize()?;
            slot.pending = false;
        }
        let bytes = slot.bytes.as_mut().expect("CUDA DMA staging slot retained after failure");
        let input = unsafe { std::slice::from_raw_parts_mut(bytes.as_mut_ptr(), len) };
        fill(input);
        let result = cuda_check(unsafe {
            cudaMemcpyAsync(
                target.as_mut_ptr().cast::<u8>().add(offset).cast(),
                input.as_ptr().cast(),
                len,
                cudaMemcpyKind_cudaMemcpyHostToDevice,
                stream.as_raw(),
            )
        })
        .and_then(|()| slot.event.record(stream));
        if result.is_ok() {
            slot.pending = true;
        } else if stream.synchronize().is_err() {
            std::mem::forget(slot.bytes.take());
            super::resource::recover_active_in_flight();
        }
        result
    }

    pub fn copy<T: Copy>(
        &mut self,
        target: &DeviceAllocation<T>,
        source: &[T],
        stream: &CudaStream,
    ) -> CudaResult<()> {
        if size_of::<T>() == 0 {
            return Ok(());
        }
        let tile = STAGING_TILE_BYTES / size_of::<T>();
        for (i, source) in source.chunks(tile).enumerate() {
            let bytes = size_of_val(source);
            self.upload(target, i * tile * size_of::<T>(), bytes, stream, |out| unsafe {
                ptr::copy_nonoverlapping(source.as_ptr().cast::<u8>(), out.as_mut_ptr(), bytes);
            })?;
        }
        Ok(())
    }
}

/// One owned host batch and its charge survive all queued DMA readers. Completion
/// is explicit; failed or foreign-thread retirement uses the original recovery
/// authority and retains the entire owner when completion is unconfirmed.
pub struct HostUpload<T: 'static, S: 'static = ()> {
    pub source: std::mem::ManuallyDrop<T>,
    storage: std::mem::ManuallyDrop<S>,
    stream: std::mem::ManuallyDrop<Arc<CudaStream>>,
    pool: std::mem::ManuallyDrop<CudaMemPool>,
    recovery: std::mem::ManuallyDrop<Option<super::resource::CudaRecoveryHandle>>,
    complete: std::sync::atomic::AtomicBool,
    dma: Option<CudaEvent>,
}
impl<T: 'static, S: 'static> HostUpload<T, S> {
    pub fn new(source: T, storage: S, stream: &Arc<CudaStream>, pool: &CudaMemPool) -> Self {
        Self {
            source: std::mem::ManuallyDrop::new(source),
            storage: std::mem::ManuallyDrop::new(storage),
            stream: std::mem::ManuallyDrop::new(stream.clone()),
            pool: std::mem::ManuallyDrop::new(pool.clone()),
            recovery: std::mem::ManuallyDrop::new(super::resource::active_in_flight_recovery(
                pool.device_id() as usize,
            )),
            complete: false.into(),
            dma: None,
        }
    }
    /// Record after the last operation that reads this host backing.
    pub fn record_dma(&mut self) -> CudaResult<()> {
        let event = CudaEvent::new()?;
        event.record(&self.stream)?;
        self.dma = Some(event);
        Ok(())
    }
    pub fn order_on(&self, stream: &CudaStream) -> CudaResult<()> {
        stream.wait_event(self.dma.as_ref().expect("recorded host upload"))
    }
    pub fn wait(&self) -> CudaResult<()> {
        use std::sync::atomic::Ordering::{Acquire, Release};
        if self.complete.load(Acquire) {
            return Ok(());
        }
        let _device = super::resource::CudaDeviceScope::new(self.pool.device_id() as usize)?;
        if let Some(event) = &self.dma {
            event.synchronize()?;
        } else {
            self.stream.synchronize()?;
        }
        if self.pool.unconfirmed() {
            return Err(super::error::CudaError::new(super::binding::cudaError_cudaErrorUnknown));
        }
        self.complete.store(true, Release);
        Ok(())
    }
    pub fn complete(self) -> CudaResult<Self> {
        self.wait()?;
        Ok(self)
    }
}
impl<T: 'static, S: 'static> Drop for HostUpload<T, S> {
    fn drop(&mut self) {
        let safe = if *self.complete.get_mut()
            || (!self.pool.unconfirmed()
                && self.dma.as_ref().is_some_and(|event| event.synchronize().is_ok()))
        {
            true
        } else if self.pool.unconfirmed() {
            false
        } else if let Some(recovery) = self.recovery.as_ref() {
            // A fresh barrier also covers enqueue after an earlier local recovery.
            recovery.poison_and_recover()
        } else {
            match super::resource::CudaDeviceScope::new(self.pool.device_id() as usize) {
                Ok(_device) => self.stream.synchronize().is_ok(),
                Err(_) => false,
            }
        };
        if safe {
            unsafe {
                std::mem::ManuallyDrop::drop(&mut self.source);
                std::mem::ManuallyDrop::drop(&mut self.storage);
                std::mem::ManuallyDrop::drop(&mut self.recovery);
                std::mem::ManuallyDrop::drop(&mut self.stream);
                std::mem::ManuallyDrop::drop(&mut self.pool);
            }
        } else {
            self.pool.retain_unconfirmed();
        }
    }
}

impl HostUpload<ParkRange<u8>> {
    /// # Safety
    /// The caller orders this stream after the last reader/writer of the
    /// device source and retires the source after this copy on the same stream.
    pub unsafe fn download<T: Copy>(
        destination: ParkRange<u8>,
        source: &DeviceAllocation<T>,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> CudaResult<Self> {
        assert_eq!(destination.len(), source.byte_len());
        unsafe { Self::download_at(destination, source, 0, stream, pool) }
    }

    /// # Safety
    /// As for `download`, for a byte range of the source allocation.
    pub unsafe fn download_at<T: Copy>(
        mut destination: ParkRange<u8>,
        source: &DeviceAllocation<T>,
        offset: usize,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> CudaResult<Self> {
        let bytes = destination.len();
        assert!(offset + bytes <= source.byte_len());
        let address = destination.as_mut_ptr();
        let mut download = Self::new(destination, (), stream, pool);
        cuda_check(unsafe {
            cudaMemcpyAsync(
                address.cast(),
                source.as_ptr().cast::<u8>().add(offset).cast(),
                bytes,
                cudaMemcpyKind_cudaMemcpyDeviceToHost,
                stream.as_raw(),
            )
        })?;
        download.record_dma()?;
        Ok(download)
    }

    /// Queue a second DMA leg while keeping the download backing alive.
    pub fn upload_into<T: Copy>(
        self,
        destination: &DeviceAllocation<T>,
        offset: usize,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> CudaResult<HostUpload<Self>> {
        self.wait()?;
        let bytes = self.source.len();
        assert!(offset + bytes <= destination.byte_len());
        let address = unsafe { self.source.completed().as_ptr() };
        let mut upload = HostUpload::new(self, (), stream, pool);
        cuda_check(unsafe {
            cudaMemcpyAsync(
                destination.as_mut_ptr().cast::<u8>().add(offset).cast(),
                address.cast(),
                bytes,
                cudaMemcpyKind_cudaMemcpyHostToDevice,
                stream.as_raw(),
            )
        })?;
        upload.record_dma()?;
        Ok(upload)
    }
}

impl prover_core::engine::raw::ParkedBytes for HostUpload<ParkRange<u8>> {
    fn len(&self) -> usize {
        self.source.len()
    }

    fn completed(&self) -> &[u8] {
        self.wait().expect("CUDA packed Main download completion");
        unsafe { self.source.completed() }
    }
}

/// Elapsed device time between two events on one stream. Read after the retirement barrier.
pub struct DeviceInterval {
    start: CudaEvent,
    end: CudaEvent,
}

impl DeviceInterval {
    pub fn begin(stream: &CudaStream) -> Result<Self, &'static str> {
        let start = CudaEvent::timed().map_err(|_| "CUDA diagnostic start event")?;
        let end = CudaEvent::timed().map_err(|_| "CUDA diagnostic end event")?;
        start.record(stream).map_err(|_| "CUDA diagnostic start")?;
        Ok(Self { start, end })
    }

    pub fn end(&self, stream: &CudaStream) -> Result<(), &'static str> {
        self.end.record(stream).map_err(|_| "CUDA diagnostic end")
    }

    pub fn elapsed_ms(&self) -> Result<f32, &'static str> {
        self.start.elapsed_ms(&self.end).map_err(|_| "CUDA diagnostic elapsed time")
    }
}

#[derive(Default)]
pub struct UploadTiming {
    pub copy_ns: u128,
    pub dma: Option<DeviceInterval>,
}

/// Append-only staging for small descriptors consumed by one stream phase.
/// Submitted slots are immutable until the phase's single DMA barrier.
pub struct PinnedSlabPool {
    backing: Arc<PinnedParkPool<u8>>,
    slabs: HostUpload<Vec<ParkRange<u8>>, Vec<Arc<dyn Send + Sync>>>,
    used: usize,
}

impl PinnedSlabPool {
    pub(crate) fn stream(&self) -> &Arc<CudaStream> {
        &self.slabs.stream
    }

    pub fn new(
        host: &Arc<prover_core::engine::working_set::WorkingSet>,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> Self {
        let backing = pool.descriptor_park().cloned().unwrap_or_else(|| {
            Arc::new(PinnedParkPool::new(
                host,
                pool.device_id() as usize,
                DESCRIPTOR_BYTES,
                "CUDA pinned descriptor slab",
            ))
        });
        Self { backing, slabs: HostUpload::new(Vec::new(), Vec::new(), stream, pool), used: 0 }
    }

    pub(crate) fn from_prepared(stream: &Arc<CudaStream>, pool: &CudaMemPool) -> Self {
        let backing = pool.descriptor_park().expect("prepared CUDA descriptor park").clone();
        Self { backing, slabs: HostUpload::new(Vec::new(), Vec::new(), stream, pool), used: 0 }
    }

    pub fn upload<T: Copy>(
        &mut self,
        target: &DeviceAllocation<T>,
        source: &[T],
    ) -> Result<(), &'static str> {
        self.upload_chunks(target, &[source], source.len(), None)
    }

    fn upload_chunks<T: Copy>(
        &mut self,
        target: &DeviceAllocation<T>,
        chunks: &[&[T]],
        len: usize,
        timing: Option<&mut UploadTiming>,
    ) -> Result<(), &'static str> {
        // Each input is copied exactly once. Check the covered range before DMA.
        unsafe {
            self.stage(target, len, timing, |destination| {
                let mut offset = 0;
                for chunk in chunks {
                    if chunk.len() > len - offset {
                        return Err("CUDA staging range overflow");
                    }
                    ptr::copy_nonoverlapping(chunk.as_ptr(), destination.add(offset), chunk.len());
                    offset += chunk.len();
                }
                (offset == len).then_some(()).ok_or("CUDA incomplete staging range")
            })
        }
    }

    /// # Safety
    /// On success, `fill` must initialize all `len` elements without retaining a pointer
    /// to the range. An error leaves the range available for the next upload.
    unsafe fn stage<T: Copy>(
        &mut self,
        target: &DeviceAllocation<T>,
        len: usize,
        timing: Option<&mut UploadTiming>,
        fill: impl FnOnce(*mut T) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        if len == 0 {
            return Ok(());
        }
        if align_of::<T>() > 16 || len > target.len() || size_of::<T>() == 0 {
            return Err("CUDA invalid staging layout");
        }
        let bytes = Layout::array::<T>(len).map_err(|_| "CUDA staging size overflow")?.size();
        let mut start = self.used.next_multiple_of(align_of::<T>());
        if self.slabs.source.last().is_none_or(|slab| bytes > slab.len.saturating_sub(start)) {
            let capacity = bytes.max(DESCRIPTOR_BYTES);
            let slab = self.backing.checkout(capacity.next_multiple_of(16))?;
            self.slabs.source.push(slab);
            start = 0;
        }
        let destination =
            unsafe { self.slabs.source.last_mut().unwrap().as_mut_ptr().add(start).cast::<T>() };
        unsafe {
            let copy_started = timing.as_ref().map(|_| std::time::Instant::now());
            fill(destination)?;
            self.used = start + bytes;
            let timer = if let Some(clock) = timing {
                clock.copy_ns = copy_started.unwrap().elapsed().as_nanos();
                Some(clock.dma.insert(DeviceInterval::begin(&self.slabs.stream)?))
            } else {
                None
            };
            target
                .enqueue_copy_from_host(std::slice::from_raw_parts(destination, len))
                .map_err(|_| "CUDA pinned descriptor upload")?;
            if let Some(timer) = timer {
                timer.end(&self.slabs.stream)?;
            }
            Ok(())
        }
    }

    pub fn allocate<T: Copy>(&mut self, source: &[T]) -> Result<DeviceAllocation<T>, &'static str> {
        self.allocate_timed(source, None)
    }

    pub fn allocate_replay<T: Copy + 'static>(
        &mut self,
        source: &rv64::witness::ReplayBuffer<T>,
        timing: Option<&mut UploadTiming>,
    ) -> Result<DeviceAllocation<T>, &'static str> {
        let owner = source.dma_owner();
        if timing.is_some() {
            tracing::debug!(target: "zkdtvm::diagnostics",
                "CPU_REPLAY_UPLOAD rows={} direct={}",
                source.len(),
                owner.is_some()
            );
        }
        let Some(owner) = owner else {
            return self.allocate_timed(source, timing);
        };
        let target = DeviceAllocation::alloc_async_from_pool(
            source.len(),
            (*self.slabs.stream).clone(),
            &self.slabs.pool,
        )
        .map_err(|_| "CUDA CPU replay allocation")?;
        // Keep the exact source allocation under the same error recovery and
        // retirement barrier as ordinary staging, even if enqueue fails.
        self.slabs.storage.push(Arc::new(owner));
        let timer = timing
            .map(|t| -> Result<_, &'static str> {
                Ok(t.dma.insert(DeviceInterval::begin(&self.slabs.stream)?))
            })
            .transpose()?;
        unsafe { target.enqueue_copy_from_host(source) }.map_err(|_| "CUDA CPU replay upload")?;
        if let Some(timer) = timer {
            timer.end(&self.slabs.stream)?;
        }
        Ok(target)
    }

    pub fn allocate_timed<T: Copy>(
        &mut self,
        source: &[T],
        timing: Option<&mut UploadTiming>,
    ) -> Result<DeviceAllocation<T>, &'static str> {
        let target = DeviceAllocation::alloc_async_from_pool(
            source.len(),
            (*self.slabs.stream).clone(),
            &self.slabs.pool,
        )
        .map_err(|_| "CUDA witness upload allocation")?;
        self.upload_chunks(&target, &[source], source.len(), timing)?;
        Ok(target)
    }

    pub fn allocate_generated<T: Copy>(
        &mut self,
        len: usize,
        mut next: impl FnMut() -> Result<T, &'static str>,
        timing: Option<&mut UploadTiming>,
    ) -> Result<DeviceAllocation<T>, &'static str> {
        Layout::array::<T>(len).map_err(|_| "CUDA generated record size overflow")?;
        let target = DeviceAllocation::alloc_async_from_pool(
            len,
            (*self.slabs.stream).clone(),
            &self.slabs.pool,
        )
        .map_err(|_| "CUDA generated record allocation")?;
        // Each successful iteration initializes one distinct element. An
        // early error never submits the partially written range.
        unsafe {
            self.stage(&target, len, timing, |destination: *mut T| {
                for i in 0..len {
                    destination.add(i).write(next()?);
                }
                Ok(())
            })?;
        }
        Ok(target)
    }

    /// Fill a whole packet directly in pinned memory. The callback may mutate
    /// arbitrary elements, so initialize every slot before exposing the slice.
    pub(crate) fn allocate_filled<T: Copy + Default>(
        &mut self,
        len: usize,
        fill: impl FnOnce(&mut [T]) -> Result<(), &'static str>,
        timing: Option<&mut UploadTiming>,
    ) -> Result<DeviceAllocation<T>, &'static str> {
        Layout::array::<T>(len).map_err(|_| "CUDA generated record size overflow")?;
        let target = DeviceAllocation::alloc_async_from_pool(
            len,
            (*self.slabs.stream).clone(),
            &self.slabs.pool,
        )
        .map_err(|_| "CUDA generated record allocation")?;
        unsafe {
            self.stage(&target, len, timing, |destination: *mut T| {
                for i in 0..len {
                    destination.add(i).write(T::default());
                }
                fill(std::slice::from_raw_parts_mut(destination, len))
            })?;
        }
        Ok(target)
    }

    pub fn allocate_chunks<T: Copy>(
        &mut self,
        chunks: &[&[T]],
    ) -> Result<DeviceAllocation<T>, &'static str> {
        let len = chunks.iter().map(|chunk| chunk.len()).sum();
        let target = DeviceAllocation::alloc_async_from_pool(
            len,
            (*self.slabs.stream).clone(),
            &self.slabs.pool,
        )
        .map_err(|_| "CUDA witness upload allocation")?;
        self.upload_chunks(&target, chunks, len, None)?;
        Ok(target)
    }

    /// Release staging after the caller's stream retirement barrier.
    /// # Safety
    /// All queued copies reading these slabs must have completed successfully.
    pub unsafe fn retire_completed(mut self) {
        *self.slabs.complete.get_mut() = true;
    }

    pub fn finish(mut self) -> Result<(), &'static str> {
        if !self.slabs.source.is_empty() || !self.slabs.storage.is_empty() {
            self.slabs.record_dma().map_err(|_| "CUDA pinned descriptor event")?;
        }
        self.slabs.wait().map_err(|_| "CUDA pinned descriptor retirement")
    }
}

#[derive(Debug, Default)]
enum AllocationKind {
    #[default]
    Unallocated,
    Sync {
        device_id: usize,
    },
    Async {
        stream: Arc<CudaStream>,
        device_id: usize,
        _allocator: Option<AllocatorLifetimeToken>,
    },
}

/// Own a device buffer measured in `T` elements, without host initialization.
/// Async allocations retain their release stream and pool lifetime token. Consumers
/// on other streams must establish ordering before use or release. Drop queues/free
/// operations through that owner; failed in-flight recovery retains storage and tokens.
#[derive(Debug, Default)]
pub struct DeviceAllocation<T: Copy> {
    ptr: *mut T,
    len: usize,
    kind: AllocationKind,
}

impl<T: Copy> DeviceAllocation<T> {
    /// Keep the same stream, allocator token and storage for a byte-oriented kernel.
    pub(crate) fn into_device_bytes(mut self) -> DeviceAllocation<u8> {
        let len = byte_len::<T>(self.len);
        DeviceAllocation {
            ptr: std::mem::replace(&mut self.ptr, ptr::null_mut()).cast(),
            len,
            kind: std::mem::take(&mut self.kind),
        }
    }

    /// Intentionally retain the complete CUDA owner after recovery failed:
    /// pointer, stream Arc, and allocator lifetime token must remain alive as
    /// one unit. Replacing `kind` prevents Rust field-drop from destroying the
    /// pool while its allocation may still be live on the device.
    fn leak_owner_and_token(&mut self) {
        let kind = std::mem::take(&mut self.kind);
        std::mem::forget(kind);
        self.ptr = ptr::null_mut();
        self.len = 0;
    }

    fn current_device() -> CudaResult<usize> {
        let mut device_id = 0;
        cuda_check(unsafe { cudaGetDevice(&mut device_id) })?;
        Ok(device_id as usize)
    }

    /// Allocate `length` uninitialized elements on the current CUDA device.
    pub fn alloc(length: usize) -> CudaResult<Self> {
        let size = byte_len::<T>(length);
        let mut ptr = ptr::null_mut();
        cuda_check(unsafe { cudaMalloc(&mut ptr, size) })?;

        Ok(Self {
            ptr: ptr.cast::<T>(),
            len: length,
            kind: AllocationKind::Sync { device_id: Self::current_device()? },
        })
    }

    /// Queue allocation of `length` elements on `stream`, retaining it for release.
    pub fn alloc_async(length: usize, stream: Arc<CudaStream>) -> CudaResult<Self> {
        let size = byte_len::<T>(length);
        let mut ptr = ptr::null_mut();
        cuda_check(unsafe { cudaMallocAsync(&mut ptr, size, stream.as_raw()) })?;

        Ok(Self {
            ptr: ptr.cast::<T>(),
            len: length,
            kind: AllocationKind::Async {
                device_id: stream.device()? as usize,
                stream,
                _allocator: None,
            },
        })
    }

    /// Queue `length` elements from a pool on its device; stream and pool must agree.
    pub fn alloc_async_from_pool(
        length: usize,
        stream: Arc<CudaStream>,
        mem_pool: &CudaMemPool,
    ) -> CudaResult<Self> {
        let size = byte_len::<T>(length);
        let mut ptr = ptr::null_mut();
        cuda_check_allocation(
            unsafe { cudaMallocFromPoolAsync(&mut ptr, size, mem_pool.as_raw(), stream.as_raw()) },
            size,
        )?;

        Ok(Self {
            ptr: ptr.cast::<T>(),
            len: length,
            kind: AllocationKind::Async {
                device_id: mem_pool.device_id() as usize,
                stream,
                _allocator: Some(mem_pool.lifetime_token()),
            },
        })
    }

    /// Allocate and copy host elements, completing the copy before the host borrow ends.
    pub fn from_host_slice(
        host_slice: &[T],
        stream: Option<Arc<CudaStream>>,
        mem_pool: Option<&CudaMemPool>,
    ) -> CudaResult<Self> {
        let allocation = Self::allocate_copy(host_slice.len(), stream, mem_pool)?;
        allocation.copy_from_host(host_slice)?;
        Ok(allocation)
    }

    /// Own a temporary upload source through completion or unconfirmed recovery.
    pub fn from_host_vec(
        source: Vec<T>,
        stream: Option<Arc<CudaStream>>,
        mem_pool: Option<&CudaMemPool>,
    ) -> CudaResult<Self> {
        let allocation = Self::allocate_copy(source.len(), stream, mem_pool)?;
        allocation.copy_from_host_owned(source)?;
        Ok(allocation)
    }

    /// Place host data on its reader stream. Small uploads share phase-owned pinned slabs;
    /// matrices use the two event-protected DMA tiles. Standalone allocators can be unprepared.
    pub fn from_host_staged(
        source: &[T],
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> Result<Self, &'static str>
    where
        T: Copy,
    {
        let allocation = Self::alloc_async_from_pool(source.len(), stream.clone(), pool)
            .map_err(|_| "CUDA staged upload allocation")?;
        let bytes = size_of_val(source);
        if bytes == 0 {
            return Ok(allocation);
        }
        if bytes <= DESCRIPTOR_BYTES && pool.descriptor_park().is_some() {
            let upload = |batch: &mut PinnedSlabPool| batch.upload(&allocation, source);
            if let Some(result) = super::resource::with_consumer_uploads(stream, pool, upload) {
                result?;
            } else {
                let mut batch = PinnedSlabPool::from_prepared(stream, pool);
                upload(&mut batch)?;
                batch.finish()?;
            }
        } else if let Some(mut staging) = pool.staging() {
            staging.copy(&allocation, source, stream).map_err(|_| "CUDA staged DMA tile")?;
        } else {
            allocation
                .copy_from_host_owned(source.to_vec())
                .map_err(|_| "CUDA unprepared stream upload")?;
        }
        Ok(allocation)
    }

    fn allocate_copy(
        length: usize,
        stream: Option<Arc<CudaStream>>,
        mem_pool: Option<&CudaMemPool>,
    ) -> CudaResult<Self> {
        match (stream, mem_pool) {
            (None, None) => Self::alloc(length),
            (Some(stream), None) => Self::alloc_async(length, stream),
            (Some(stream), Some(pool)) => Self::alloc_async_from_pool(length, stream, pool),
            (None, Some(_)) => panic!("cudaMallocFromPoolAsync requires a stream"),
        }
    }

    /// Copy a prefix of at most `len()` elements and wait for this upload to complete.
    pub fn copy_from_host(&self, host_slice: &[T]) -> CudaResult<()> {
        assert!(host_slice.len() <= self.len);
        let size = byte_len::<T>(host_slice.len());
        match &self.kind {
            AllocationKind::Unallocated => Ok(()),
            AllocationKind::Sync { .. } => cuda_check(unsafe {
                cudaMemcpy(
                    self.ptr.cast::<c_void>(),
                    host_slice.as_ptr().cast::<c_void>(),
                    size,
                    cudaMemcpyKind_cudaMemcpyHostToDevice,
                )
            }),
            AllocationKind::Async { stream, .. } => {
                cuda_check(unsafe {
                    cudaMemcpyAsync(
                        self.ptr.cast::<c_void>(),
                        host_slice.as_ptr().cast::<c_void>(),
                        size,
                        cudaMemcpyKind_cudaMemcpyHostToDevice,
                        stream.as_raw(),
                    )
                })?;
                stream.synchronize()
            }
        }
    }

    /// Transfer a temporary staging vector. An error must join its DMA reader
    /// before releasing the source; unconfirmed recovery retains the owner.
    pub fn copy_from_host_owned(&self, source: Vec<T>) -> CudaResult<()> {
        let mut source = std::mem::ManuallyDrop::new(source);
        let result = self.copy_from_host(&source).and_then(|()| self.copy_owner_confirmed());
        let safe = result.is_ok() || {
            match &self.kind {
                AllocationKind::Async { stream, .. } => self.confirm_failed_copy_on(stream),
                _ => super::resource::recover_active_in_flight().unwrap_or(true),
            }
        };
        if safe {
            unsafe {
                std::mem::ManuallyDrop::drop(&mut source);
            }
        }
        result
    }

    fn copy_owner_confirmed(&self) -> CudaResult<()> {
        if let AllocationKind::Async { _allocator: Some(pool), .. } = &self.kind {
            if pool.unconfirmed() {
                return Err(super::error::CudaError::new(
                    super::binding::cudaError_cudaErrorUnknown,
                ));
            }
        }
        Ok(())
    }

    /// Cached recovery can precede this DMA. Its actual reader stream must join
    /// afresh, and an unconfirmed allocator can never release the host backing.
    pub(crate) fn confirm_failed_copy_on(&self, stream: &CudaStream) -> bool {
        super::resource::recover_active_in_flight().unwrap_or(true)
            && super::resource::CudaDeviceScope::new(self.device_id().unwrap())
                .is_ok_and(|_device| stream.synchronize().is_ok())
            && self.copy_owner_confirmed().is_ok()
    }

    /// Enqueue one field of a tracegen input upload. Safe public copies retain
    /// their synchronous borrowing contract.
    ///
    /// # Safety
    /// The host source must remain allocated at the same address with unchanged contents
    /// until the producer completion barrier confirms CUDA finished reading it. The device
    /// allocation must also remain valid, with no unordered overlapping writer. These
    /// obligations include error/unwind paths; retain both owners if recovery fails.
    pub unsafe fn enqueue_copy_from_host(&self, host_slice: &[T]) -> CudaResult<()> {
        self.enqueue_copy_from_host_at(0, host_slice)
    }

    /// # Safety
    /// Same lifetime contract as enqueue_copy_from_host, at a destination row offset.
    pub unsafe fn enqueue_copy_from_host_at(
        &self,
        offset: usize,
        host_slice: &[T],
    ) -> CudaResult<()> {
        assert!(offset <= self.len && host_slice.len() <= self.len - offset);
        if host_slice.is_empty() {
            return Ok(());
        }
        let AllocationKind::Async { stream, .. } = &self.kind else {
            panic!("tracegen input upload requires a producer-stream allocation");
        };
        let result = cuda_check(cudaMemcpyAsync(
            self.ptr.add(offset).cast::<c_void>(),
            host_slice.as_ptr().cast::<c_void>(),
            byte_len::<T>(host_slice.len()),
            cudaMemcpyKind_cudaMemcpyHostToDevice,
            stream.as_raw(),
        ));
        if result.is_err() {
            super::resource::recover_active_in_flight();
        }
        result
    }

    /// Copy a band of a row-major host buffer into contiguous device rows.
    /// The host slice starts at the selected column in its first row.
    ///
    /// # Safety
    /// As with `enqueue_copy_from_host`, the caller owns both buffers until
    /// completion, including on failure.
    pub unsafe fn enqueue_rows_from_host_at(
        &self,
        offset: usize,
        source: &[T],
        source_pitch: usize,
        width: usize,
        rows: usize,
    ) -> CudaResult<()> {
        if rows == 0 || width == 0 {
            return Ok(());
        }
        if width == source_pitch {
            return self.enqueue_copy_from_host_at(offset, &source[..width * rows]);
        }
        assert!(width <= source_pitch && (rows - 1) * source_pitch + width <= source.len());
        assert!(offset <= self.len && width * rows <= self.len - offset);
        let AllocationKind::Async { stream, .. } = &self.kind else {
            panic!("pitched upload requires a producer-stream allocation");
        };
        let result = cuda_check(cudaMemcpy2DAsync(
            self.ptr.add(offset).cast(),
            byte_len::<T>(width),
            source.as_ptr().cast(),
            byte_len::<T>(source_pitch),
            byte_len::<T>(width),
            rows,
            cudaMemcpyKind_cudaMemcpyHostToDevice,
            stream.as_raw(),
        ));
        if result.is_err() {
            super::resource::recover_active_in_flight();
        }
        result
    }

    /// Copy initialized device elements to an owned host vector, waiting for completion.
    pub fn to_host_vec(&self) -> CudaResult<Vec<T>>
    where
        T: DevicePlain,
    {
        if let AllocationKind::Async { stream, .. } = &self.kind {
            return self.to_host_vec_on(stream);
        }
        let mut host_vec = Vec::<T>::with_capacity(self.len);
        let size = self.byte_len();

        match &self.kind {
            AllocationKind::Unallocated => {}
            AllocationKind::Sync { .. } => cuda_check(unsafe {
                cudaMemcpy(
                    host_vec.as_mut_ptr().cast::<c_void>(),
                    self.ptr.cast::<c_void>(),
                    size,
                    cudaMemcpyKind_cudaMemcpyDeviceToHost,
                )
            })?,
            AllocationKind::Async { .. } => unreachable!(),
        }

        unsafe {
            host_vec.set_len(self.len);
        }
        Ok(host_vec)
    }

    /// Copy through the stream that produced the current value.
    ///
    /// This is the reference proving-path hand-off for scratch allocations
    /// whose fallback drop stream is not necessarily their current execution
    /// stream. The caller supplies the ordering authority; the one terminal
    /// synchronize covers both the preceding kernels and this D2H copy.
    pub fn to_host_vec_on(&self, stream: &CudaStream) -> CudaResult<Vec<T>>
    where
        T: DevicePlain,
    {
        self.download_range(0, self.len, stream)
    }

    /// Transfer persistent parked storage directly into page-locked memory.
    /// Small numerical feedback continues to use ordinary Vec downloads.
    pub fn to_pinned_host_on<S>(
        &self,
        stream: &CudaStream,
        storage: S,
    ) -> CudaResult<PinnedHostBuffer<T, S>>
    where
        T: DevicePlain,
    {
        if self.len == 0 {
            return Ok(PinnedHostBuffer {
                ptr: ptr::NonNull::<T>::dangling().as_ptr(),
                len: 0,
                storage: std::mem::ManuallyDrop::new(storage),
                device: 0,
            });
        }
        let device = self.device_id().unwrap();
        let _device = super::resource::CudaDeviceScope::new(device)?;
        assert_eq!(
            self.device_id(),
            Some(stream.device()? as usize),
            "CUDA copy stream device mismatch"
        );
        let bytes = self.byte_len();
        let mut ptr = ptr::null_mut();
        cuda_check(unsafe { cudaHostAlloc(&mut ptr, bytes, cudaHostAllocDefault) })?;
        let mut destination = std::mem::ManuallyDrop::new(PinnedHostBuffer {
            ptr: ptr.cast::<T>(),
            len: self.len,
            storage: std::mem::ManuallyDrop::new(storage),
            device,
        });
        let completed = cuda_check(unsafe {
            cudaMemcpyAsync(
                destination.ptr.cast(),
                self.ptr.cast(),
                bytes,
                cudaMemcpyKind_cudaMemcpyDeviceToHost,
                stream.as_raw(),
            )
        })
        .and_then(|()| stream.synchronize())
        .and_then(|()| self.copy_owner_confirmed());
        if let Err(error) = completed {
            // Keep data and credit until the source's existing recovery owner
            // confirms that no DMA reader can still reference this buffer.
            if self.confirm_failed_copy_on(stream) {
                unsafe {
                    std::mem::ManuallyDrop::drop(&mut destination);
                }
            }
            return Err(error);
        }
        Ok(std::mem::ManuallyDrop::into_inner(destination))
    }

    fn download_range(&self, start: usize, len: usize, stream: &CudaStream) -> CudaResult<Vec<T>>
    where
        T: DevicePlain,
    {
        if len == 0 {
            return Ok(Vec::new());
        }
        assert_eq!(
            self.device_id(),
            Some(stream.device()? as usize),
            "CUDA copy stream device mismatch"
        );
        let mut host_vec = std::mem::ManuallyDrop::new(Vec::<T>::with_capacity(len));
        let completed = cuda_check(unsafe {
            cudaMemcpyAsync(
                host_vec.as_mut_ptr().cast::<c_void>(),
                self.ptr.add(start).cast::<c_void>(),
                len * size_of::<T>(),
                cudaMemcpyKind_cudaMemcpyDeviceToHost,
                stream.as_raw(),
            )
        })
        .and_then(|()| stream.synchronize())
        .and_then(|()| self.copy_owner_confirmed());
        if let Err(error) = completed {
            // D2H may still borrow the destination after an enqueue/sync error.
            // Join the existing recovery owner before releasing host storage.
            let safe = self.confirm_failed_copy_on(stream);
            if safe {
                unsafe {
                    std::mem::ManuallyDrop::drop(&mut host_vec);
                }
            }
            return Err(error);
        }

        unsafe {
            host_vec.set_len(len);
        }
        Ok(std::mem::ManuallyDrop::into_inner(host_vec))
    }

    /// Copy a prefix or suffix through the producer stream without staging the rest.
    pub fn to_host_range_on(
        &self,
        range: std::ops::Range<usize>,
        stream: &CudaStream,
    ) -> CudaResult<Vec<T>>
    where
        T: DevicePlain,
    {
        assert!(range.end <= self.len && range.start <= range.end);
        if range.is_empty() {
            return Ok(Vec::new());
        }
        self.download_range(range.start, range.len(), stream)
    }

    /// Borrow the device address; it is not a host-dereferenceable pointer.
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    /// Borrow a writable device address; the caller still orders all device accesses.
    pub fn as_mut_ptr(&self) -> *mut T {
        self.ptr
    }

    /// Allocation length in `T` elements.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Allocation length in bytes, including each element's full representation.
    pub fn byte_len(&self) -> usize {
        byte_len::<T>(self.len)
    }

    /// Transfer the fallback `Drop` stream after an explicit stream-ordering
    /// hand-off. The allocation and allocator token stay owned by this value;
    /// only the emergency release stream changes. Production trace leases call
    /// this after the consumer has successfully waited on producer readiness,
    /// so an unwind during commitment cannot enqueue a free back on the
    /// unordered producer stream.
    pub fn rebind_drop_stream(&mut self, consumer: &Arc<CudaStream>) {
        if let AllocationKind::Async { stream, .. } = &mut self.kind {
            *stream = consumer.clone();
        }
    }

    /// Allocation device, or None for the empty unallocated default owner.
    pub fn device_id(&self) -> Option<usize> {
        match &self.kind {
            AllocationKind::Unallocated => None,
            AllocationKind::Sync { device_id } | AllocationKind::Async { device_id, .. } => {
                Some(*device_id)
            }
        }
    }

    fn unconfirmed(&self) -> bool {
        matches!(&self.kind,AllocationKind::Async {_allocator:Some(token),..} if token.unconfirmed())
    }
    /// Enqueue a free on `stream`, nulling this owner only after CUDA accepts
    /// the operation. All uses must happen before this free in stream order, including
    /// cross-stream event dependencies. A failure leaves the allocation owned and recoverable.
    pub fn try_free_async(&mut self, stream: &Arc<CudaStream>) -> CudaResult<()> {
        if self.ptr.is_null() {
            return Ok(());
        }
        if self.unconfirmed() {
            return Err(super::error::CudaError::new(super::binding::cudaError_cudaErrorUnknown));
        }
        let stream_device = stream.device()? as usize;
        assert_eq!(self.device_id(), Some(stream_device), "CUDA free stream device mismatch");
        let ptr = self.ptr.cast::<c_void>();
        cuda_check(unsafe { cudaFreeAsync(ptr, stream.as_raw()) })?;
        self.ptr = ptr::null_mut();
        Ok(())
    }
}

impl<T: Copy> Drop for DeviceAllocation<T> {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }

        if self.unconfirmed() {
            self.leak_owner_and_token();
            return;
        }
        let _device = match super::resource::CudaDeviceScope::new(self.device_id().unwrap()) {
            Ok(device) => device,
            Err(_) => {
                self.leak_owner_and_token();
                return;
            }
        };

        if let Some(outcome) = super::resource::active_in_flight_outcome(self.device_id().unwrap())
        {
            let recovered = if std::thread::panicking() && outcome.is_none() {
                super::resource::recover_active_in_flight()
            } else {
                outcome
            };
            if recovered == Some(false) {
                // Recovery could not establish a safe device-wide barrier.
                // Retain the CUDA pointer together with its stream and pool
                // lifetime token; the poisoned context never returns capacity.
                self.leak_owner_and_token();
                return;
            }

            let result = match &self.kind {
                AllocationKind::Unallocated => Ok(()),
                AllocationKind::Sync { .. } => {
                    cuda_check(unsafe { cudaFree(self.ptr.cast::<c_void>()) }).map(|()| {
                        self.ptr = ptr::null_mut();
                    })
                }
                AllocationKind::Async { stream, .. } => {
                    let stream = stream.clone();
                    self.try_free_async(&stream)
                }
            };
            if result.is_err() {
                // A checked free failure enters the same stage/permit recovery
                // primitive. The pointer remains owned by CUDA and is leaked
                // from Rust after poisoning, never silently freed on a stale
                // producer stream.
                let _ = super::resource::recover_active_in_flight();
                self.leak_owner_and_token();
                if !std::thread::panicking() {
                    panic!("checked CUDA allocation release failed in an in-flight scope");
                }
            }
            return;
        }

        match &self.kind {
            AllocationKind::Unallocated => {}
            AllocationKind::Sync { .. } => {
                let _ = unsafe { cudaFree(self.ptr.cast::<c_void>()) };
            }
            AllocationKind::Async { stream, .. } => {
                let _ = unsafe { cudaFreeAsync(self.ptr.cast::<c_void>(), stream.as_raw()) };
            }
        }

        self.ptr = ptr::null_mut();
    }
}

fn byte_len<T>(length: usize) -> usize {
    Layout::array::<T>(length).expect("device allocation size overflow").size()
}
unsafe impl<T: Copy> Send for DeviceAllocation<T> where T: Send {}
unsafe impl<T: Copy> Sync for DeviceAllocation<T> where T: Sync {}

#[cfg(test)]
mod replay_span_tests {
    use super::*;

    #[test]
    fn actual_address_alignment_and_coalescing() {
        let storage = [0u64; 32];
        let bytes = size_of::<CpuStepRecord>();
        let align = std::mem::align_of::<CpuStepRecord>();
        for offset in 0..align {
            let base = storage.as_ptr().cast::<u8>().wrapping_add(offset);
            for start in 0..align {
                for len in 1..=bytes + align {
                    let mut free = vec![start..start + len];
                    let old = free.clone();
                    let mut missed = false;
                    let got = take_replay_span(&mut free, base, bytes, &mut missed);
                    let expected = old[0].clone().find(|&p| {
                        p + bytes <= old[0].end
                            && base.wrapping_add(p).cast::<CpuStepRecord>().is_aligned()
                    });
                    assert_eq!(got, expected);
                    assert_eq!(missed, len >= bytes && expected != Some(start));
                    if let Some(p) = got {
                        assert_eq!(free.iter().map(|r| r.len()).sum::<usize>() + bytes, len);
                        assert!(free
                            .iter()
                            .all(|r| !r.is_empty() && (r.end <= p || r.start >= p + bytes)));
                        return_park_span(&mut free, p..p + bytes);
                    }
                    assert_eq!(free, old);
                }
            }
        }
    }

    #[test]
    fn continue_after_misaligned_exact_fit() {
        let storage = [0u64; 32];
        let base = storage.as_ptr().cast::<u8>();
        let mut free = vec![1..33, 64..96];
        let mut missed = false;
        assert_eq!(take_replay_span(&mut free, base, 32, &mut missed), Some(64));
        assert!(missed);
        assert_eq!(free, [1..33]);
        assert_eq!(take_replay_span(&mut free, base, 32, &mut missed), None);
        assert_eq!(free, [1..33]);
    }
}
