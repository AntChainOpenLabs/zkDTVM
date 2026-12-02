use super::*;

/// Construct [z, z^2, z^4, ...] with len entries, matching the WHIR extension query point.
pub(super) fn pow2_ext_point_stacked<EF: p3_field::Field>(z: EF, len: usize) -> Vec<EF> {
    let mut powers = Vec::with_capacity(len);
    let mut cur = z;
    for _ in 0..len {
        powers.push(cur);
        cur = cur * cur;
    }
    powers
}

/// Construct the codeword query point on the host using the WHIR rule.
pub(super) fn codeword_query_point_stacked<EF: p3_field::TwoAdicField>(
    row_index: usize,
    codeword_log_height: usize,
    mle_vars: usize,
    log_blowup: usize,
) -> Vec<EF> {
    use p3_util::reverse_bits_len;
    if mle_vars == 0 {
        return Vec::new();
    }
    let exponent =
        if log_blowup == 0 { row_index } else { reverse_bits_len(row_index, codeword_log_height) };
    let z = EF::two_adic_generator(codeword_log_height).exp_u64(exponent as u64);
    let mut point = pow2_ext_point_stacked(z, mle_vars);
    point.reverse();
    point
}

/// Reduce F against factored EQ without full EQ or product temporaries.
pub(super) fn evaluate_mix_device(
    f_dev: &DeviceAllocation<prover_core::Challenge>,
    point: &[prover_core::Challenge],
    stream: &std::sync::Arc<cuda_kernels::cudart::stream::CudaStream>,
    mem_pool: &cuda_kernels::cudart::memory_pool::CudaMemPool,
) -> Result<prover_core::Challenge, &'static str> {
    let raw = stream.as_raw();
    let log_n = point.len();
    let n = 1usize << log_n;
    let point_dev = host2device_ef_stacked(point, stream, mem_pool)?;
    let factors = unsafe {
        cuda_kernels::ops::common::EqFactors::new(
            log_n as u32,
            0,
            point_dev.as_ptr().cast(),
            stream,
            mem_pool,
        )
    }
    .map_err(|_| "stacked evaluate mix eq factors")?;
    let count = n.div_ceil(256);
    let partials = DeviceAllocation::<prover_core::Challenge>::alloc_async_from_pool(
        count,
        stream.clone(),
        mem_pool,
    )
    .map_err(|_| "stacked evaluate mix partials")?;
    let out = DeviceAllocation::<prover_core::Challenge>::alloc_async_from_pool(
        1,
        stream.clone(),
        mem_pool,
    )
    .map_err(|_| "stacked evaluate mix output")?;
    unsafe {
        cuda_kernels::cudart::error::cuda_check(
            cuda_kernels::ops::common::eq_weighted_partials_cuda(
                n as u32,
                factors.low_bits,
                factors.as_ptr(),
                f_dev.as_ptr().cast(),
                partials.as_mut_ptr().cast(),
                raw,
            ),
        )
        .map_err(|_| "CUDA eq weighted partials launch")?;
        cuda_kernels::cudart::error::cuda_check(cuda_kernels::cuda_sum::reduce_uniform_lanes(
            partials.as_ptr().cast(),
            count as u32,
            1,
            1,
            std::ptr::null_mut(),
            out.as_mut_ptr().cast(),
            raw,
        ))
        .map_err(|_| "stacked evaluate mix reduce")?;
    }
    Ok(out.to_host_vec_on(stream).map_err(|_| "stacked evaluate mix readback")?[0])
}

/// Add a weighted sum of factored equality tables in one device pass.
pub(super) fn accumulate_eq_batch(
    target: &DeviceAllocation<Challenge>,
    log_height: usize,
    updates: &[(Vec<Challenge>, Challenge)],
    host: Option<&Arc<WorkingSet>>,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
) -> Result<(), &'static str> {
    use cuda_kernels::cudart::allocation::PinnedSlabPool;
    use prover_core::engine::multilinear::eq_table;

    if updates.is_empty() {
        return Ok(());
    }
    let low_bits = log_height / 2;
    let high_bits = log_height - low_bits;
    let stride = (1 << low_bits) + (1 << high_bits);
    let mut factors = Vec::with_capacity(updates.len() * stride);
    for (point, scale) in updates {
        let (high, low) = point.split_at(high_bits);
        factors.extend(eq_table(low));
        factors.extend(eq_table(high).into_iter().map(|value| value * *scale));
    }
    let mut upload = host
        .filter(|_| factors.len() * size_of::<BackendChallenge>() <= 1 << 20)
        .map(|host| PinnedSlabPool::new(host, stream, pool));
    let device = if let Some(upload) = &mut upload {
        upload.allocate(&factors)?
    } else {
        host2device_ef_stacked(&factors, stream, pool)?
    };
    let launch = cuda_check(unsafe {
        cuda_kernels::ops::common::eq_accumulate_batch_cuda(
            1 << log_height,
            low_bits as u32,
            stride as u32,
            updates.len() as u32,
            device.as_ptr().cast(),
            target.as_mut_ptr().cast(),
            stream.as_raw(),
        )
    })
    .map_err(|_| "CUDA batched equality accumulation");
    let retire = upload.map_or(Ok(()), PinnedSlabPool::finish);
    launch.and(retire)
}
