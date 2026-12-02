//! WHIR commitment: multilinear evaluations, blowup NTT, and BLAKE3 Merkle trees.
use std::{ffi::c_void, fmt::Debug, mem::size_of, sync::Arc};

use crate::{
    blake3::DIGEST_ELEMS,
    cudart::{
        allocation::{DeviceAllocation, HostUpload, ParkRange, PinnedHostBuffer},
        binding::{cudaMemcpy2D, cudaMemcpy2DAsync, cudaMemcpyKind_cudaMemcpyDeviceToHost},
        error::cuda_check,
        memory_pool::CudaMemPool,
        stream::CudaStream,
    },
    matrix::DeviceMatrixRef,
};

pub const COMPACT_PARK_BOTTOM_LAYERS: usize = 5;

pub(crate) struct OwnedLeafMatrix<T: Sized + Debug + Clone + Send + Sync + Default + Copy> {
    allocation: DeviceAllocation<T>,
    pub(crate) log_n: usize,
    pub(crate) num_poly: usize,
}

/// Owns LDE leaves and all BLAKE3 digest layers.
pub struct MerkleTree<T: Sized + Debug + Clone + Send + Sync + Default + Copy> {
    leaf_matrix: Option<OwnedLeafMatrix<T>>,
    digests: DigestStorage,
    pub merkle_root: [u32; DIGEST_ELEMS],
    pub max_log_n: usize,
}

/// Dedicated pinned backing for heaps that can live across the lookup
/// challenge. Allocation never waits for a prior proof to open its heap.

enum ParkedPlanes {
    Pooled(ParkRange<u32>),
    Dedicated(PinnedHostBuffer<u32, prover_core::engine::working_set::Lease>),
}

impl ParkedPlanes {
    fn as_mut_ptr(&mut self) -> *mut u32 {
        match self {
            Self::Pooled(range) => range.as_mut_ptr(),
            Self::Dedicated(values) => values.as_mut_ptr(),
        }
    }

    fn completed(&self) -> &[u32] {
        match self {
            Self::Pooled(range) => unsafe { range.completed() },
            Self::Dedicated(values) => values,
        }
    }
}

enum DigestStorage {
    Device(DeviceAllocation<u32>),
    Host { planes: PinnedHostBuffer<u32, prover_core::engine::working_set::Lease> },
    Parked { download: HostUpload<ParkedPlanes>, bottom_layers: usize },
}

impl<T: Sized + Debug + Clone + Send + Sync + Default + Copy> MerkleTree<T> {
    pub fn has_leaf_matrices(&self) -> bool {
        self.leaf_matrix.is_some()
    }

    pub fn leaf_storage(&self, log_n: usize) -> Option<&DeviceAllocation<T>> {
        self.leaf_matrix
            .as_ref()
            .filter(|matrix| matrix.log_n == log_n)
            .map(|matrix| &matrix.allocation)
    }

    pub(crate) fn leaf_matrix(&self) -> Option<&OwnedLeafMatrix<T>> {
        self.leaf_matrix.as_ref()
    }

    pub(crate) fn leaf_matrix_ref(&self) -> Option<DeviceMatrixRef<T>> {
        self.leaf_matrix().map(|matrix| DeviceMatrixRef {
            ptr: matrix.allocation.as_mut_ptr(),
            log_n: matrix.log_n,
            num_poly: matrix.num_poly,
        })
    }

    pub fn has_device_storage(&self) -> bool {
        self.device_digests().is_some() || self.has_leaf_matrices()
    }

    pub(crate) fn device_digests(&self) -> Option<&DeviceAllocation<u32>> {
        match &self.digests {
            DigestStorage::Device(values) => Some(values),
            DigestStorage::Host { .. } | DigestStorage::Parked { .. } => None,
        }
    }

    /// Park the authenticated heap in the request's host working set.
    pub fn park_digests(
        &mut self,
        host: &Arc<prover_core::engine::working_set::WorkingSet>,
        stream: &Arc<CudaStream>,
    ) -> Result<(), String> {
        if let DigestStorage::Device(values) = &self.digests {
            let started = std::time::Instant::now();
            let bytes = values.byte_len();
            let lease = host.reserve(bytes, "CUDA PCS host digest heap")?;
            let planes = values.to_pinned_host_on(stream, lease).map_err(|e| e.to_string())?;
            self.digests = DigestStorage::Host { planes };
            if prover_core::diag_enabled() {
                tracing::debug!(target: "zkdtvm::diagnostics",
                    "ZKDTVM_CUDA_DIGEST_PARK bytes={bytes} seconds={:.6}",
                    started.elapsed().as_secs_f64()
                );
            }
        }
        Ok(())
    }

    /// Park the upper heap of a Compact original whose encoder can reconstruct
    /// the omitted paths from authenticated LDE rows at opening time.
    pub fn park_compact_digests(
        &mut self,
        host: &Arc<prover_core::engine::working_set::WorkingSet>,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> Result<(), &'static str> {
        let DigestStorage::Device(values) = &mut self.digests else { unreachable!() };
        let started = std::time::Instant::now();
        let bottom_layers = COMPACT_PARK_BOTTOM_LAYERS.min(self.max_log_n);
        let upper_stride = 2usize << (self.max_log_n - bottom_layers);
        let device_stride = values.len() / DIGEST_ELEMS;
        let pitch = upper_stride * size_of::<u32>();
        let bytes = pitch * DIGEST_ELEMS;
        let len = upper_stride * DIGEST_ELEMS;
        let planes = if let Some(park) = pool.digest_park() {
            ParkedPlanes::Pooled(park.checkout(len)?)
        } else {
            let lease = host
                .reserve(bytes, "CUDA Compact upper digest heap")
                .map_err(|_| "compact upper Merkle heap host capacity")?;
            let backing = PinnedHostBuffer::allocate(len, lease, pool.device_id() as usize)
                .map_err(|_| "compact upper Merkle heap host allocation")?;
            ParkedPlanes::Dedicated(backing)
        };
        let mut download = HostUpload::new(planes, (), stream, pool);
        values.rebind_drop_stream(stream);
        unsafe {
            cuda_check(cudaMemcpy2DAsync(
                download.source.as_mut_ptr().cast(),
                pitch,
                values.as_ptr().cast(),
                device_stride * size_of::<u32>(),
                pitch,
                DIGEST_ELEMS,
                cudaMemcpyKind_cudaMemcpyDeviceToHost,
                stream.as_raw(),
            ))
        }
        .map_err(|_| "compact upper Merkle heap copy")?;
        download.record_dma().map_err(|_| "compact upper Merkle heap event")?;
        values.try_free_async(stream).map_err(|_| "compact device Merkle heap retirement")?;
        self.digests = DigestStorage::Parked { download, bottom_layers };
        if prover_core::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_CUDA_DIGEST_PARK bytes={bytes} bottom_layers={bottom_layers} enqueue_seconds={:.6}",
                started.elapsed().as_secs_f64());
        }
        Ok(())
    }

    pub fn omitted_bottom_layers(&self) -> usize {
        match &self.digests {
            DigestStorage::Parked { bottom_layers, .. } => *bottom_layers,
            DigestStorage::Device(_) | DigestStorage::Host { .. } => 0,
        }
    }

    pub(crate) fn host_path(&self, row: usize) -> Option<Vec<[u32; DIGEST_ELEMS]>> {
        let (planes, bottom_layers): (&[u32], _) = match &self.digests {
            DigestStorage::Host { planes } => (planes, 0),
            DigestStorage::Parked { download, bottom_layers } => {
                download.wait().expect("CUDA Compact Merkle heap download completion");
                (download.source.completed(), *bottom_layers)
            }
            DigestStorage::Device(_) => return None,
        };
        let leaves = 1usize << self.max_log_n;
        let stride = (2 * leaves) >> bottom_layers;
        Some(
            (bottom_layers..self.max_log_n)
                .map(|level| {
                    let sibling = ((leaves + row) >> level) ^ 1;
                    std::array::from_fn(|limb| planes[limb * stride + sibling])
                })
                .collect(),
        )
    }

    /// One BLAKE3 tree builder for retained encoded matrices and bounded row hashing.
    pub fn from_row_hasher(
        heights: &[usize],
        stream: &Arc<CudaStream>,
        mem_pool: &CudaMemPool,
        mut hash_rows: impl FnMut(usize, *mut u32, usize) -> Result<(), &'static str>,
    ) -> Result<Self, &'static str> {
        let max_log_n = *heights.iter().max().ok_or("empty commitment inventory")?;
        let stride = 2usize << max_log_n;
        let digests = DeviceAllocation::<u32>::alloc_async_from_pool(
            DIGEST_ELEMS * stride,
            stream.clone(),
            mem_pool,
        )
        .map_err(|_| "Merkle digest allocation")?;
        let layer = |height, levels, inject| unsafe {
            let ptr = digests.as_mut_ptr();
            crate::blake3::node_layer(ptr, stride, height, levels, inject, stream)
                .map_err(|_| "BLAKE3 Merkle layer")
        };
        unsafe {
            hash_rows(max_log_n, digests.as_mut_ptr().add(1 << max_log_n), stride)?;
        }
        let mut height = max_log_n;
        while height > 0 {
            let next_injection = heights.iter().copied().filter(|&h| h < height).max().unwrap_or(0);
            let levels = (height - next_injection).min(6);
            layer(height - 1, levels, false)?;
            height -= levels;
            if heights.contains(&height) {
                hash_rows(height, digests.as_mut_ptr(), stride)?;
                layer(height, 1, true)?;
            }
        }
        stream.synchronize().map_err(|_| "Merkle completion")?;
        let mut merkle_root = [0u32; DIGEST_ELEMS];
        let one_elem = size_of::<u32>();
        cuda_check(unsafe {
            cudaMemcpy2D(
                merkle_root.as_mut_ptr().cast(),
                one_elem,
                digests.as_ptr().add(1).cast(),
                stride * one_elem,
                one_elem,
                DIGEST_ELEMS,
                cudaMemcpyKind_cudaMemcpyDeviceToHost,
            )
        })
        .map_err(|_| "Merkle root download")?;
        Ok(Self {
            leaf_matrix: None,
            digests: DigestStorage::Device(digests),
            merkle_root,
            max_log_n,
        })
    }

    /// Join already-hashed, globally ordered subtree roots.
    pub fn from_subtree_roots(
        roots: &[[u32; 8]],
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> Result<Self, &'static str> {
        assert!(roots.len().is_power_of_two());
        let height = roots.len().ilog2() as usize;
        let words = (0..8).flat_map(|limb| roots.iter().map(move |r| r[limb])).collect::<Vec<_>>();
        let source = DeviceAllocation::from_host_staged(&words, stream, pool)
            .map_err(|_| "subtree roots upload")?;
        Self::from_row_hasher(&[height], stream, pool, |_, out, stride| {
            crate::cudart::error::cuda_check(unsafe {
                crate::cudart::binding::cudaMemcpy2DAsync(
                    out.cast(),
                    stride * 4,
                    source.as_ptr().cast(),
                    roots.len() * 4,
                    roots.len() * 4,
                    8,
                    crate::cudart::binding::cudaMemcpyKind_cudaMemcpyDeviceToDevice,
                    stream.as_raw(),
                )
            })
            .map_err(|_| "subtree roots copy")
        })
    }

    pub fn commit_encoded_ext5(
        input: &DeviceAllocation<T>,
        log_total: usize,
        log_row_width: usize,
        stream: &Arc<CudaStream>,
        mem_pool: &CudaMemPool,
    ) -> Result<Self, &'static str> {
        const { assert!(size_of::<T>() == size_of::<u32>()) };
        assert!(5 << log_total == input.len());
        assert!(log_row_width <= log_total);
        let num_poly = (1usize << log_row_width) * 5;
        let layer_leaves_storage =
            DeviceAllocation::<T>::alloc_async_from_pool(5 << log_total, stream.clone(), mem_pool)
                .map_err(|_| "encoded ext5 leaves allocation")?;
        unsafe {
            crate::cudart::error::cuda_check(crate::ops::ntt::encoded_ext5_leaves_cuda(
                input.as_ptr().cast::<c_void>(),
                layer_leaves_storage.as_mut_ptr().cast::<c_void>(),
                log_total as u32,
                log_row_width as u32,
                stream.as_raw(),
            ))
            .map_err(|_| "CUDA encoded ext5 leaves launch")?;
        }
        let log_n = log_total - log_row_width;
        if log_n >= usize::BITS as usize || num_poly > layer_leaves_storage.len() >> log_n {
            return Err("LDE leaf matrix exceeds storage");
        }
        let mut tree = Self::from_row_hasher(&[log_n], stream, mem_pool, |height, out, stride| {
            let mut rows = crate::blake3::Blake3Rows::new(
                height,
                num_poly as u64,
                prover_core::protocol::blake3::Purpose::Leaf,
                stream.clone(),
                mem_pool,
            );
            unsafe {
                rows.absorb(layer_leaves_storage.as_ptr().cast(), num_poly, out, stride)
                    .map_err(|_| "BLAKE3 leaf hashing")?;
            }
            Ok(())
        })?;
        tree.leaf_matrix =
            Some(OwnedLeafMatrix { allocation: layer_leaves_storage, log_n, num_poly });
        Ok(tree)
    }
}
