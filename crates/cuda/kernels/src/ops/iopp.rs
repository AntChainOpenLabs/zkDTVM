//! Host orchestration for batched IOPP leaf and Merkle-path queries.
//!
//! Implemented by cuda/open/iopp.cu over base-field storage.
use std::{ffi::c_void, fmt::Debug, sync::Arc};

use crate::{
    blake3::DIGEST_ELEMS,
    cudart::{
        allocation::DeviceAllocation, binding::cudaStream_t, memory_pool::CudaMemPool,
        stream::CudaStream,
    },
    pcs_commit::MerkleTree,
};

unsafe extern "C" {
    // Input planes and the exclusive query-major output live through readback.
    fn open_matrix(
        matrix: *const c_void,
        width: u32,
        log_n: u32,
        queries: *const u32,
        count: u32,
        query_log: u32,
        output: *mut c_void,
        stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;
    fn open_merkle(
        digests: *const u32,
        log_n: u32,
        queries: *const u32,
        count: u32,
        query_log: u32,
        output: *mut u32,
        stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;
}

/// Leaf values grouped by query and matrix. A missing matrix differs from an empty row.
pub fn get_leaves_value<
    T: crate::cudart::allocation::DevicePlain + Debug + Send + Sync + Default,
>(
    tree: &MerkleTree<T>,
    max_log_n: u32,
    queries: &[u32],
    stream: &Arc<CudaStream>,
    mem_pool: &CudaMemPool,
) -> Result<Vec<Vec<Vec<T>>>, &'static str> {
    assert!(max_log_n < 32, "IOPP maximum height exceeds u32 indexing");
    let matrix = tree.leaf_matrix();
    assert!(
        matrix.is_none_or(|m| m.log_n <= max_log_n as usize),
        "IOPP matrix height exceeds query domain"
    );
    let width = matrix.map_or(0, |m| m.num_poly);
    let len = checked_query_size(queries, max_log_n, width);
    if len == 0 {
        return Ok(vec![
            if matrix.is_some() { vec![Vec::new()] } else { Vec::new() };
            queries.len()
        ]);
    }
    let matrix = matrix.unwrap();
    let indices = DeviceAllocation::from_host_staged(queries, stream, mem_pool)
        .map_err(|_| "IOPP metadata upload")?;
    let results = DeviceAllocation::<T>::alloc_async_from_pool(len, stream.clone(), mem_pool)
        .map_err(|_| "IOPP leaf gather allocation")?;
    unsafe {
        crate::cudart::error::cuda_check(open_matrix(
            matrix.allocation.as_ptr().cast(),
            width as u32,
            matrix.log_n as u32,
            indices.as_ptr(),
            queries.len() as u32,
            max_log_n,
            results.as_mut_ptr().cast(),
            stream.as_raw(),
        ))
        .map_err(|_| "CUDA open matrices launch")?;
    }
    let flat = results.to_host_vec_on(stream).map_err(|_| "IOPP leaf gather readback")?;
    Ok(flat.chunks_exact(width).map(|row| vec![row.to_vec()]).collect())
}

/// One authentication path per query. Parked trees supply only the retained levels.
pub fn get_merkle_paths<T: Debug + Copy + Send + Sync + Default>(
    tree: &MerkleTree<T>,
    max_log_n: u32,
    queries: &[u32],
    stream: &Arc<CudaStream>,
    mem_pool: &CudaMemPool,
) -> Result<Vec<Vec<[u32; DIGEST_ELEMS]>>, &'static str> {
    let depth = tree.max_log_n;
    assert!(max_log_n < 32 && depth <= max_log_n as usize, "IOPP tree height exceeds query domain");
    let len = checked_query_size(queries, max_log_n, depth);
    let Some(digests) = tree.device_digests() else {
        return Ok(queries
            .iter()
            .map(|&q| {
                tree.host_path(q as usize >> (max_log_n as usize - depth))
                    .expect("host digest storage")
            })
            .collect());
    };
    if len == 0 {
        return Ok(vec![Vec::new(); queries.len()]);
    }
    let indices = DeviceAllocation::from_host_staged(queries, stream, mem_pool)
        .map_err(|_| "IOPP metadata upload")?;
    let results = DeviceAllocation::<[u32; DIGEST_ELEMS]>::alloc_async_from_pool(
        len,
        stream.clone(),
        mem_pool,
    )
    .map_err(|_| "IOPP Merkle path allocation")?;
    unsafe {
        crate::cudart::error::cuda_check(open_merkle(
            digests.as_ptr(),
            depth as u32,
            indices.as_ptr(),
            queries.len() as u32,
            max_log_n,
            results.as_mut_ptr().cast(),
            stream.as_raw(),
        ))
        .map_err(|_| "CUDA open merkle launch")?;
    }
    let flat = results.to_host_vec_on(stream).map_err(|_| "IOPP Merkle path readback")?;
    Ok(flat.chunks_exact(depth).map(<[_]>::to_vec).collect())
}

// Query/output arithmetic is admitted before uploading metadata or launching a kernel.
fn checked_query_size(queries: &[u32], max_log_n: u32, width: usize) -> usize {
    assert!(queries.iter().all(|&query| query < (1u32 << max_log_n)), "IOPP query exceeds domain");
    u32::try_from(queries.len()).expect("IOPP query count exceeds u32");
    u32::try_from(width).expect("IOPP width exceeds u32");
    queries.len().checked_mul(width).expect("IOPP output size overflow")
}
