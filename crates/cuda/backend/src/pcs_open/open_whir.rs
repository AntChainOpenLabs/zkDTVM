//! Scalar sumcheck, encoded commitments, and merged query paths on CUDA.
use std::sync::Arc;

use cuda_kernels::{
    cudart::{
        allocation::DeviceAllocation, binding::cudaMemsetAsync, error::cuda_check,
        memory_pool::CudaMemPool, stream::CudaStream,
    },
    matrix::DeviceCompressedMatrixRef_,
    ops::common::get_evals_serial_ext_cuda,
};

use crate::EXT_DEGREE;
use prover_core::{
    protocol::{staged::PcsRoundDriver, traits::ProofProtocol},
    Challenge, Val,
};

/// A multilinear polynomial whose extension-field evaluations reside in a device buffer.
pub struct DeviceMultilinearPolynomial {
    pub evals: DeviceAllocation<Challenge>,
    pub num_vars: usize,
}

impl DeviceMultilinearPolynomial {
    pub fn new(evals: DeviceAllocation<Challenge>, num_vars: usize) -> Self {
        Self { evals, num_vars }
    }
}

/// Copy an extension-field device allocation to the host on the given stream.
fn device2host_ef(
    dev: &DeviceAllocation<Challenge>,
    stream: &CudaStream,
) -> Result<Vec<Challenge>, &'static str> {
    dev.to_host_vec_on(stream).map_err(|_| "PCS scalar round download")
}

/// Erase the type of a pointer to one extension-field scalar.
fn ef_ptr(v: &Challenge) -> *const std::ffi::c_void {
    v as *const Challenge as *const std::ffi::c_void
}

/// Evaluate the equality polynomial for the supplied point over the Boolean cube.
pub(super) fn equality_polynomial(
    max_log_height: usize,
    point_dev: &DeviceAllocation<Challenge>,
    stream: &Arc<CudaStream>,
    mem_pool: &CudaMemPool,
) -> Result<DeviceMultilinearPolynomial, &'static str> {
    let n = 1usize << max_log_height;

    let eq_dev = DeviceAllocation::<Challenge>::alloc_async_from_pool(n, stream.clone(), mem_pool)
        .map_err(|_| "equality polynomial allocation")?;
    unsafe {
        get_evals_serial_ext_cuda(
            n as u32,
            max_log_height as u32,
            0,
            point_dev.as_ptr() as *const std::ffi::c_void,
            eq_dev.as_mut_ptr() as *mut std::ffi::c_void,
            stream,
            mem_pool,
        )
        .map_err(|_| "CUDA equality polynomial launch")?;
    }
    Ok(DeviceMultilinearPolynomial::new(eq_dev, max_log_height))
}

pub fn commit_iopp_codeword(
    highest_f_evals: &DeviceAllocation<Challenge>,
    log_n: usize,
    log_blowup: usize,
    log_row_width: usize,
    branch: cuda_kernels::ntt_mle::NttBranch,
    stream: &Arc<CudaStream>,
    mem_pool: &CudaMemPool,
) -> Result<cuda_kernels::pcs_commit::MerkleTree<Val>, &'static str> {
    let raw = stream.as_raw();
    let height = 1usize << log_n;
    let interval = branch.rows(log_n as u32, log_blowup as u32, log_row_width as u32);
    let total_n = interval.len() << log_row_width;
    let log_n_blow = total_n.ilog2() as usize;

    // Flatten the extension evaluations into EXT_DEGREE base columns of `height` rows.
    let coff_base = DeviceAllocation::<Val>::alloc_async_from_pool(
        EXT_DEGREE * height,
        stream.clone(),
        mem_pool,
    )
    .map_err(|_| "IOPP codeword allocation or completion")?;
    unsafe {
        cuda_kernels::cudart::error::cuda_check(cuda_kernels::ops::ntt::flatten_ext_columns_cuda(
            highest_f_evals.as_ptr() as *const std::ffi::c_void,
            coff_base.as_mut_ptr() as *mut std::ffi::c_void,
            height as u32,
            raw,
        ))
        .map_err(|_| "CUDA extension column flatten launch")?;
    }

    // Apply ntt_mle to all base-field columns; the kernel writes every output element without an
    // initial zero upload.
    let dft_out = DeviceAllocation::<Val>::alloc_async_from_pool(
        EXT_DEGREE * total_n,
        stream.clone(),
        mem_pool,
    )
    .map_err(|_| "IOPP codeword allocation or completion")?;
    let input = DeviceCompressedMatrixRef_ {
        ptr: coff_base.as_ptr() as _,
        log_n: log_n as _,
        num_poly: EXT_DEGREE as _,
        truly_height: height as u32,
        gpu_mem_height: height as u32,
        no_pad: true,
    };
    cuda_kernels::ntt_mle::ntt_mle(
        input,
        dft_out.as_mut_ptr() as _,
        log_blowup as u32,
        branch,
        cuda_kernels::ntt_mle::NttOutput::Full,
        raw,
    )
    .map_err(|_| "CUDA NTT launch")?;

    // Merkle owns the final leaf allocation. NTT output remains live through
    // the tree's normal root-completion boundary, including its layout reader.
    use cuda_kernels::pcs_commit::MerkleTree;
    let mkt = MerkleTree::<Val>::commit_encoded_ext5(
        &dft_out,
        log_n_blow,
        log_row_width,
        stream,
        mem_pool,
    )?;
    Ok(mkt)
}

pub(crate) struct ScalarScratch {
    partials: DeviceAllocation<Challenge>,
    sums: DeviceAllocation<Challenge>,
    arrivals: DeviceAllocation<u32>,
}

impl ScalarScratch {
    pub(crate) fn new(
        half: usize,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> Result<Self, &'static str> {
        let partials = 2 * Self::blocks(half.max(1));
        let arrivals = DeviceAllocation::<u32>::alloc_async_from_pool(1, stream.clone(), pool)
            .map_err(|_| "PCS scalar round counter")?;
        cuda_check(unsafe {
            cudaMemsetAsync(arrivals.as_mut_ptr().cast(), 0, size_of::<u32>(), stream.as_raw())
        })
        .map_err(|_| "PCS scalar round counter initialization")?;
        Ok(Self {
            partials: DeviceAllocation::alloc_async_from_pool(partials, stream.clone(), pool)
                .map_err(|_| "PCS scalar round partials")?,
            sums: DeviceAllocation::alloc_async_from_pool(2, stream.clone(), pool)
                .map_err(|_| "PCS scalar round result")?,
            arrivals,
        })
    }

    fn blocks(half: usize) -> usize {
        half.div_ceil(256).min(4096)
    }
}

/// Prove and bind one scalar sumcheck round.
pub(crate) fn scalar_sumcheck_round<S>(
    current_polys: &mut [DeviceMultilinearPolynomial; 2],
    running_claim: &mut Challenge,
    transcript: &mut PcsRoundDriver<'_, S>,
    before_sample: impl FnOnce(&mut PcsRoundDriver<'_, S>) -> Result<(), &'static str>,
    stream: &Arc<CudaStream>,
    mem_pool: &CudaMemPool,
    scratch: &ScalarScratch,
) -> Result<(pcs::utils::unipoly::UniPoly<Challenge>, Challenge), &'static str>
where
    S: ProofProtocol,
{
    let raw = stream.as_raw();
    let log_n = current_polys[0].num_vars;
    let mle_half = 1usize << (log_n - 1);

    unsafe {
        cuda_check(cuda_kernels::ops::common::scalar_pair_round_cuda(
            mle_half as u32,
            ScalarScratch::blocks(mle_half) as u32,
            current_polys[0].evals.as_ptr().cast(),
            current_polys[1].evals.as_ptr().cast(),
            scratch.partials.as_mut_ptr().cast(),
            scratch.sums.as_mut_ptr().cast(),
            scratch.arrivals.as_mut_ptr(),
            raw,
        ))
        .map_err(|_| "PCS scalar round launch")?;
    }
    let sums = device2host_ef(&scratch.sums, stream)?;
    let eval_0 = sums[0];
    let eval_2 = sums[1];
    let eval_1 = *running_claim - eval_0;

    let uni = pcs::utils::unipoly::UniPoly::from_evals_quadratic_012(eval_0, eval_1, eval_2);
    transcript.observe_extension(&uni.coeffs);
    before_sample(transcript)?;
    let r_j: Challenge = transcript.sample_challenge();
    *running_claim = uni.evaluate(&r_j);

    let allocate = || {
        DeviceAllocation::<Challenge>::alloc_async_from_pool(mle_half, stream.clone(), mem_pool)
            .map_err(|_| "PCS scalar fold allocation")
    };
    let outputs = [allocate()?, allocate()?];
    cuda_check(unsafe {
        cuda_kernels::ops::common::bound_scalar_pair_cuda(
            mle_half as u32,
            ef_ptr(&r_j),
            current_polys[0].evals.as_ptr().cast(),
            current_polys[1].evals.as_ptr().cast(),
            outputs[0].as_mut_ptr().cast(),
            outputs[1].as_mut_ptr().cast(),
            raw,
        )
    })
    .map_err(|_| "PCS scalar fold launch")?;
    for (polynomial, output) in current_polys.iter_mut().zip(outputs) {
        polynomial.evals = output;
        polynomial.num_vars -= 1;
    }
    Ok((uni, r_j))
}

/// Merge sibling pairs breadth-first, converting per-query Merkle paths into a deduplicated
/// multiproof.
pub(crate) fn build_pruned_batch_proof_from_paths<
    T: Copy + Default + std::fmt::Debug,
    const D: usize,
>(
    sorted_indices: &[usize],
    paths: &[Vec<[T; D]>],
) -> pcs::merkle::PrunedBatchProof<T, D> {
    use pcs::merkle::PrunedBatchProof;
    assert_eq!(sorted_indices.len(), paths.len());
    if sorted_indices.is_empty() {
        return PrunedBatchProof {
            sorted_indices: Vec::new(),
            siblings: Vec::new(),
            layer_widths: Vec::new(),
        };
    }

    let mut active = sorted_indices.iter().copied().zip(0..).collect::<Vec<_>>();
    let proof_depth = paths[0].len();
    let mut siblings = Vec::<[T; D]>::new();
    let mut layer_widths = Vec::<u32>::with_capacity(proof_depth);

    for layer in 0..proof_depth {
        let mut emitted = 0u32;
        let mut next_active = Vec::<(usize, usize)>::new();
        let mut i = 0usize;
        while i < active.len() {
            let (idx, rep_q) = active[i];
            let sibling_idx = idx ^ 1;
            if i + 1 < active.len() && active[i + 1].0 == sibling_idx {
                // Merge a sibling pair internally without adding an authentication sibling.
                next_active.push((idx >> 1, rep_q));
                i += 2;
            } else {
                siblings.push(paths[rep_q][layer]);
                emitted += 1;
                next_active.push((idx >> 1, rep_q));
                i += 1;
            }
        }
        layer_widths.push(emitted);

        active = next_active;
    }

    PrunedBatchProof {
        sorted_indices: sorted_indices.iter().map(|&x| x as u32).collect(),
        siblings,
        layer_widths,
    }
}
