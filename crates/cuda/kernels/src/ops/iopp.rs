//! Host orchestration for batched IOPP leaf and Merkle-path queries.
//!
//! Implemented by cuda/open/iopp.cu over base-field storage.
use std::{ffi::c_void, fmt::Debug, sync::Arc};

use crate::{
    cudart::{
        allocation::DeviceAllocation, binding::cudaStream_t, memory_pool::CudaMemPool,
        stream::CudaStream,
    },
    pcs_commit::MerkleTree,
};

extern "C" {
    /// Gather queried rows from device column-major matrices.
    ///
    /// # Safety
    /// Metadata arrays and their pointed-to matrices are device allocations of `num_matrix`
    /// entries. Queries contain `num_query` indices below `2^max_log_n`; matrix heights
    /// must not exceed that domain. Output holds `num_query * length_per_query` base
    /// values, with offsets/column counts describing disjoint regions inside each query.
    /// All device storage must be aligned, on the stream device, and remain live through
    /// stream completion. Outputs require exclusive writable capacity; launches do not synchronize.
    pub fn open_matrices(
        ptrs: *const *const c_void,
        num_polys: *const u32,
        log_ns: *const u32,
        offsets: *const u32,
        num_matrix: u32,
        query_indexes: *const u32,
        num_query: u32,
        max_log_n: u32,
        length_per_query: u32,
        results: *mut c_void,
        cuda_stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;
    /// Gather authentication paths from device digest trees.
    ///
    /// # Safety
    /// Device metadata has `num_merkle` entries and device queries have `num_query`
    /// valid indices below `2^max_log_n`. Output capacity is
    /// `num_query * length_per_query * 8` raw digest words. Tree offsets and path lengths
    /// must fit those per-query regions; digest words retain the chosen hash representation.
    /// All device storage must be aligned, on the stream device, and remain live through
    /// stream completion. Outputs require exclusive writable capacity; launches do not synchronize.
    pub fn open_merkle(
        ptrs: *const *const c_void,
        log_ns: *const u32,
        offsets: *const u32,
        num_merkle: u32,
        query_indexes: *const u32,
        num_query: u32,
        max_log_n: u32,
        length_per_query: u32,
        results: *mut c_void,
        cuda_stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;
}

#[derive(Debug)]
pub struct ValueConfigCpu {
    // per tree per matrix , record (offset, num_poly)
    pub dimension: Vec<Vec<(usize, usize)>>,
    pub length: usize,
}

fn host2device<T: Copy>(
    slice: &[T],
    stream: &Arc<CudaStream>,
    mem_pool: &CudaMemPool,
) -> Result<DeviceAllocation<T>, &'static str> {
    DeviceAllocation::from_host_staged(slice, stream, mem_pool).map_err(|_| "IOPP metadata upload")
}

fn get_value_config<T: Sized + Debug + Clone + Copy + Send + Sync + Default>(
    merkles: &[&MerkleTree<T>],
    stream: &Arc<CudaStream>,
    mem_pool: &CudaMemPool,
) -> Result<
    (
        ValueConfigCpu,
        DeviceAllocation<*const c_void>,
        DeviceAllocation<u32>,
        DeviceAllocation<u32>,
        DeviceAllocation<u32>,
        u32,
    ),
    &'static str,
> {
    let mut length = 0usize;
    let mut ptrs: Vec<*const c_void> = vec![];
    let mut num_polys: Vec<u32> = vec![];
    let mut log_ns: Vec<u32> = vec![];
    let mut offsets: Vec<u32> = vec![];
    let mut num_matrix: u32 = 0;

    let dimension = merkles
        .iter()
        .map(|merkle| {
            merkle
                .leaf_matrix_ref()
                .into_iter()
                .map(|matrix| {
                    let ret = (length, matrix.num_poly);
                    length = length.checked_add(matrix.num_poly).expect("IOPP width overflow");
                    ptrs.push(matrix.as_c_void_ptr());
                    num_polys.push(u32::try_from(matrix.num_poly).expect("IOPP width exceeds u32"));
                    log_ns.push(u32::try_from(matrix.log_n).expect("IOPP height exceeds u32"));
                    offsets.push(u32::try_from(ret.0).expect("IOPP offset exceeds u32"));
                    num_matrix = num_matrix.checked_add(1).expect("IOPP matrix count exceeds u32");
                    ret
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();

    let cfg_cpu = ValueConfigCpu { length, dimension };
    let ptrs_d = host2device(&ptrs, stream, mem_pool)?;
    let num_polys_d = host2device(&num_polys, stream, mem_pool)?;
    let log_ns_d = host2device(&log_ns, stream, mem_pool)?;
    let offsets_d = host2device(&offsets, stream, mem_pool)?;
    Ok((cfg_cpu, ptrs_d, num_polys_d, log_ns_d, offsets_d, num_matrix))
}

/// Leaf values grouped by query, tree and matrix, with one Vec<T> per matrix.
pub fn get_leaves_value<
    T: crate::cudart::allocation::DevicePlain + Debug + Send + Sync + Default,
>(
    merkles: &[&MerkleTree<T>],
    max_log_n: u32,
    queries: &[u32],
    stream: &Arc<CudaStream>,
    mem_pool: &CudaMemPool,
) -> Result<Vec<Vec<Vec<Vec<T>>>>, &'static str> {
    assert!(max_log_n < 32, "IOPP maximum height exceeds u32 indexing");
    assert!(
        merkles.iter().flat_map(|m| m.leaf_matrix()).all(|m| m.log_n <= max_log_n as usize),
        "IOPP matrix height exceeds query domain"
    );
    let total_width = merkles
        .iter()
        .flat_map(|m| m.leaf_matrix())
        .try_fold(0usize, |width, m| width.checked_add(m.num_poly))
        .expect("IOPP width overflow");
    let result_len = checked_query_size(queries, max_log_n, total_width);
    if queries.is_empty() {
        return Ok(Vec::new());
    }
    if total_width == 0 {
        return Ok(queries
            .iter()
            .map(|_| {
                merkles
                    .iter()
                    .map(|tree| tree.leaf_matrix().into_iter().map(|_| Vec::new()).collect())
                    .collect()
            })
            .collect());
    }
    let (cfg_cpu, ptrs_d, num_polys_d, log_ns_d, offsets_d, num_matrix) =
        get_value_config(merkles, stream, mem_pool)?;
    let queries_d = host2device(queries, stream, mem_pool)?;
    let results =
        DeviceAllocation::<T>::alloc_async_from_pool(result_len, stream.clone(), mem_pool)
            .map_err(|_| "IOPP leaf gather allocation")?;
    unsafe {
        crate::cudart::error::cuda_check(open_matrices(
            ptrs_d.as_ptr(),
            num_polys_d.as_ptr(),
            log_ns_d.as_ptr(),
            offsets_d.as_ptr(),
            num_matrix,
            queries_d.as_ptr(),
            queries.len() as u32,
            max_log_n,
            cfg_cpu.length as u32,
            results.as_mut_ptr() as *mut c_void,
            stream.as_raw(),
        ))
        .map_err(|_| "CUDA open matrices launch")?;
    }
    let flat = results.to_host_vec_on(stream).map_err(|_| "IOPP leaf gather readback")?;
    Ok(flat
        .chunks(cfg_cpu.length)
        .map(|flatten| {
            cfg_cpu
                .dimension
                .iter()
                .map(|merkle| {
                    merkle
                        .iter()
                        .map(|&(start, num_poly)| flatten[start..(start + num_poly)].to_vec())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>())
}

/// Authentication paths grouped by query and tree, with eight raw u32 words per digest.
pub fn get_merkle_paths<T: Sized + Debug + Clone + Copy + Send + Sync + Default>(
    merkles: &[&MerkleTree<T>],
    max_log_n: u32,
    queries: &[u32],
    stream: &Arc<CudaStream>,
    mem_pool: &CudaMemPool,
) -> Result<Vec<Vec<Vec<[u32; 8]>>>, &'static str> {
    if merkles.iter().all(|m| m.device_digests().is_some()) {
        return get_device_merkle_paths(merkles, max_log_n, queries, stream, mem_pool);
    }
    assert!(
        merkles.iter().all(|m| m.max_log_n <= max_log_n as usize),
        "IOPP tree height exceeds query domain"
    );
    checked_query_size(queries, max_log_n, 0);
    let device =
        merkles.iter().copied().filter(|m| m.device_digests().is_some()).collect::<Vec<_>>();
    let paths = get_device_merkle_paths(&device, max_log_n, queries, stream, mem_pool)?;
    Ok(queries
        .iter()
        .zip(paths)
        .map(|(&query, path)| {
            let mut path = path.into_iter();
            merkles
                .iter()
                .map(|m| {
                    let row = query as usize >> (max_log_n as usize - m.max_log_n);
                    m.host_path(row).unwrap_or_else(|| path.next().unwrap())
                })
                .collect()
        })
        .collect())
}

fn get_device_merkle_paths<T: Sized + Debug + Clone + Copy + Send + Sync + Default>(
    merkles: &[&MerkleTree<T>],
    max_log_n: u32,
    queries: &[u32],
    stream: &Arc<CudaStream>,
    mem_pool: &CudaMemPool,
) -> Result<Vec<Vec<Vec<[u32; 8]>>>, &'static str> {
    const DIGEST_ELEMS: usize = 8;
    assert!(
        max_log_n < 32 && merkles.iter().all(|m| m.max_log_n <= max_log_n as usize),
        "IOPP tree height exceeds query domain"
    );
    let mut length: usize = 0;
    let mut ptrs: Vec<*const c_void> = vec![];
    let mut log_ns: Vec<u32> = vec![];
    let mut offsets: Vec<u32> = vec![];
    let mut num_merkle: u32 = 0;
    let dimension: Vec<(usize, usize)> = merkles
        .iter()
        .map(|m| {
            let log_n = m.max_log_n;
            ptrs.push(m.device_digests().unwrap().as_ptr() as *const c_void);
            offsets.push(u32::try_from(length).expect("IOPP offset exceeds u32"));
            num_merkle = num_merkle.checked_add(1).expect("IOPP tree count exceeds u32");
            log_ns.push(log_n as u32);
            let ret = (length, log_n);
            length = length.checked_add(log_n).expect("IOPP path length overflow");
            ret
        })
        .collect();

    let result_len = checked_query_size(queries, max_log_n, length);
    if queries.is_empty() || length == 0 {
        return Ok((0..queries.len())
            .map(|_| (0..merkles.len()).map(|_| Vec::new()).collect())
            .collect());
    }
    let ptrs_d = host2device(&ptrs, stream, mem_pool)?;
    let log_ns_d = host2device(&log_ns, stream, mem_pool)?;
    let offsets_d = host2device(&offsets, stream, mem_pool)?;
    let queries_d = host2device(queries, stream, mem_pool)?;

    let results = DeviceAllocation::<[u32; DIGEST_ELEMS]>::alloc_async_from_pool(
        result_len,
        stream.clone(),
        mem_pool,
    )
    .map_err(|_| "IOPP Merkle path allocation")?;
    unsafe {
        crate::cudart::error::cuda_check(open_merkle(
            ptrs_d.as_ptr(),
            log_ns_d.as_ptr(),
            offsets_d.as_ptr(),
            num_merkle,
            queries_d.as_ptr(),
            queries.len() as u32,
            max_log_n,
            length as u32,
            results.as_mut_ptr() as *mut c_void,
            stream.as_raw(),
        ))
        .map_err(|_| "CUDA open merkle launch")?;
    }
    let flat = results.to_host_vec_on(stream).map_err(|_| "IOPP Merkle path readback")?;
    Ok(flat
        .chunks(length)
        .map(|flatten| {
            dimension
                .iter()
                .map(|&(offset, path_len)| flatten[offset..(offset + path_len)].to_vec())
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>())
}

// Query/output arithmetic is admitted before uploading metadata or launching a kernel.
fn checked_query_size(queries: &[u32], max_log_n: u32, width: usize) -> usize {
    assert!(queries.iter().all(|&query| query < (1u32 << max_log_n)), "IOPP query exceeds domain");
    u32::try_from(queries.len()).expect("IOPP query count exceeds u32");
    u32::try_from(width).expect("IOPP width exceeds u32");
    let length = queries.len().checked_mul(width).expect("IOPP output size overflow");
    length
}
