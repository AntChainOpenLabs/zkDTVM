use super::*;

#[derive(Clone)]
pub(super) struct FactorizedBatchPlan {
    pub(super) groups: Vec<cuda_kernels::ops::stacking::FactorGroupCuda>,
    pub(super) sources: Vec<cuda_kernels::ops::stacking::FactorSourceCuda>,
}

pub(super) struct HybridBatchPlan {
    pub(super) factor: Option<FactorizedBatchPlan>,
    pub(super) residual_layout: Option<StackedBatchLayout>,
    pub(super) residual_source_indices: Vec<usize>,
    /// Empty means the residual uses the complete identity column map.
    pub(super) residual_columns: Vec<u32>,
}

pub(super) struct HybridBatchGeometry {
    pub(super) grouped: BTreeMap<(usize, usize), Vec<usize>>,
    pub(super) selected: BTreeSet<(usize, usize)>,
    #[cfg(test)]
    pub(super) width: usize,
}

/// Preserve the ranked-prefix policy while visiting each source occurrence once.
/// Geometry is independent of dynamic coefficients, including cancellation.
pub(super) fn hybrid_batch_geometry(layout: &StackedBatchLayout) -> HybridBatchGeometry {
    let mut grouped: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    let mut remaining = vec![0usize; layout.width];
    for (source_idx, source) in layout.sources.iter().enumerate() {
        grouped.entry((source.selector_bits, source.slot)).or_default().push(source_idx);
        remaining[source.stacked_col] += 1;
    }
    let mut ranked = grouped.iter().collect::<Vec<_>>();
    ranked.sort_unstable_by(|(left_key, left), (right_key, right)| {
        right.len().cmp(&left.len()).then_with(|| left_key.cmp(right_key))
    });
    let mut live_residual = remaining.iter().filter(|&&count| count != 0).count();
    // The all-residual choice retains unused alignment columns.
    let mut best_width = layout.width;
    let mut best_prefix = 0;
    for (index, (_, sources)) in ranked.iter().enumerate() {
        for &source_idx in sources.iter() {
            let count = &mut remaining[layout.sources[source_idx].stacked_col];
            *count -= 1;
            if *count == 0 {
                live_residual -= 1;
            }
        }
        let candidate_width = index + 1 + live_residual;
        if candidate_width < best_width {
            best_width = candidate_width;
            best_prefix = index + 1;
        }
    }
    let selected = ranked.into_iter().take(best_prefix).map(|(&key, _)| key).collect();
    HybridBatchGeometry {
        grouped,
        selected,
        #[cfg(test)]
        width: best_width,
    }
}

pub(super) fn hybrid_batch_plan(
    layout: &StackedBatchLayout,
    source_coeffs: &[BackendChallenge],
) -> HybridBatchPlan {
    bind_hybrid_batch_plan(layout, source_coeffs, hybrid_batch_geometry(layout))
}

/// Bind the actual coefficients only when opening needs the CUDA descriptors.
pub(super) fn bind_hybrid_batch_plan(
    layout: &StackedBatchLayout,
    source_coeffs: &[BackendChallenge],
    geometry: HybridBatchGeometry,
) -> HybridBatchPlan {
    assert_eq!(layout.sources.len(), source_coeffs.len());
    let HybridBatchGeometry { grouped, selected: best_selected, .. } = geometry;
    if best_selected.is_empty() {
        return HybridBatchPlan {
            factor: None,
            residual_layout: Some(layout.clone()),
            residual_source_indices: (0..layout.sources.len()).collect(),
            residual_columns: Vec::new(),
        };
    }

    let mut factor_groups = Vec::with_capacity(best_selected.len());
    let mut factor_sources = Vec::new();
    for &(selector_bits, slot) in &best_selected {
        let source_indices = &grouped[&(selector_bits, slot)];
        let source_offset = factor_sources.len();
        let mut coefficients = BTreeMap::<usize, BackendChallenge>::new();
        for &source_idx in source_indices {
            *coefficients.entry(layout.sources[source_idx].stacked_col).or_default() +=
                source_coeffs[source_idx];
        }
        for (column, coeff) in coefficients {
            if p3_field::Field::is_zero(&coeff) {
                continue;
            }
            factor_sources.push(cuda_kernels::ops::stacking::FactorSourceCuda {
                coeff: challenge_to_u32s(&coeff),
                stacked_col: column as u32,
            });
        }
        factor_groups.push(cuda_kernels::ops::stacking::FactorGroupCuda {
            source_offset: source_offset as u32,
            source_count: (factor_sources.len() - source_offset) as u32,
            selector_bits: selector_bits as u32,
            slot: slot as u32,
        });
    }

    let mut residual_used = vec![false; layout.width];
    let mut residual_source_indices = Vec::new();
    for (source_idx, source) in layout.sources.iter().enumerate() {
        if !best_selected.contains(&(source.selector_bits, source.slot)) {
            residual_used[source.stacked_col] = true;
            residual_source_indices.push(source_idx);
        }
    }
    let residual_columns = residual_used
        .iter()
        .enumerate()
        .filter_map(|(column, used)| used.then_some(column as u32))
        .collect::<Vec<_>>();
    let mut compact_column = vec![usize::MAX; layout.width];
    for (column, &source_column) in residual_columns.iter().enumerate() {
        compact_column[source_column as usize] = column;
    }
    let residual_layout = if residual_source_indices.is_empty() {
        None
    } else {
        let sources = residual_source_indices
            .iter()
            .map(|&source_idx| {
                let mut source = layout.sources[source_idx].clone();
                source.stacked_col = compact_column[source.stacked_col];
                source
            })
            .collect();
        Some(StackedBatchLayout {
            log_height: layout.log_height,
            width: residual_columns.len(),
            sources,
        })
    };
    HybridBatchPlan {
        factor: Some(FactorizedBatchPlan { groups: factor_groups, sources: factor_sources }),
        residual_layout,
        residual_source_indices,
        residual_columns,
    }
}

pub(super) fn build_factorized_pair_device(
    read: impl FnOnce(
        &mut dyn FnMut(usize, usize, *const Val) -> Result<(), &'static str>,
    ) -> Result<(), &'static str>,
    plan: &FactorizedBatchPlan,
    eq: &StackedEqPrefix,
    stack_log_height: usize,
    stream: &Arc<CudaStream>,
    mem_pool: &CudaMemPool,
) -> Result<(DeviceAllocation<Challenge>, DeviceAllocation<Challenge>), &'static str> {
    assert!(!plan.groups.is_empty());
    let stack_height = 1usize << stack_log_height;
    let group_count = plan.groups.len();
    let groups = DeviceAllocation::from_host_staged(&plan.groups, stream, mem_pool)
        .map_err(|_| "functional factor groups")?;
    let sources = DeviceAllocation::from_host_staged(&plan.sources, stream, mem_pool)
        .map_err(|_| "functional factor coefficients")?;
    let f = DeviceAllocation::<Challenge>::alloc_async_from_pool(
        stack_height * group_count,
        stream.clone(),
        mem_pool,
    )
    .map_err(|_| "functional factor F")?;
    let q = DeviceAllocation::<Challenge>::alloc_async_from_pool(
        stack_height * group_count,
        stream.clone(),
        mem_pool,
    )
    .map_err(|_| "functional factor Q")?;
    // One owner initializes each output. Column ranges then accumulate into that
    // same group/row, translating physical source indices to the current range.
    read(&mut |first, count, base| {
        unsafe {
            cuda_kernels::cudart::error::cuda_check(
                cuda_kernels::ops::stacking::build_factorized_pair_cuda(
                    groups.as_ptr().cast(),
                    group_count as u32,
                    sources.as_ptr().cast(),
                    base.cast(),
                    eq.data.as_ptr().cast(),
                    eq.offsets.as_ptr().cast(),
                    eq.sizes.as_ptr().cast(),
                    f.as_mut_ptr().cast(),
                    q.as_mut_ptr().cast(),
                    stack_height as u32,
                    first as u32,
                    count as u32,
                    stream.as_raw(),
                ),
            )
            .map_err(|_| "CUDA build factorized pair launch")?;
        }
        Ok(())
    })?;
    Ok((f, q))
}
