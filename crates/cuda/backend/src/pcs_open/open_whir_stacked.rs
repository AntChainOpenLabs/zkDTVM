//! Product-owned stacked GPU opening schedule.
//!
//! `open_stacked_functional` binds the functional reduction before committing
//! the scalar IOPP and opening its query rounds.
//!
//! Retained reduction reads committed base SOA directly and materializes Ext
//! pairs for factored groups. Source coefficients also determine Q(u).

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use cuda_kernels::cudart::{
    allocation::DeviceAllocation,
    error::{cuda_check, CudaError},
    memory_pool::CudaMemPool,
    stream::CudaStream,
};
use p3_field::AbstractExtensionField;
use pcs::whir::{
    whir_helpers::StackedBatchLayout,
    whir_types::{StackingReductionProof, WhirInputProof, WhirRoundSchedule},
};
use prover_core::{
    protocol::{staged::PcsRoundDriver, traits::ProofProtocol},
    Challenge, Val,
};

mod factorized;
mod rounds;
use factorized::*;
use rounds::*;

use super::{
    open_whir::{scalar_sumcheck_round, ScalarScratch},
    stacked_queries::{
        fold_opened_iopp_row_stacked, open_iopp_rows_pruned_device, open_stacked_inputs,
    },
};

use crate::{
    pcs_config::{self, BackendChallenge, BackendVal},
    staged_backend::GpuMerkleStacked,
};

/// Borrowed stacked commitment storage used by one PCS opening. This avoids
/// manufacturing shallow `MerkleTree` owners for persistent proving-key data.
/// The tree, stacked allocation, and layout must originate from the same commitment
/// and remain valid through all opening kernels and their completion barrier.
pub struct GpuMerkleStackedRef<
    'a,
    T: Sized + std::fmt::Debug + Clone + Send + Sync + Default + Copy,
> {
    pub tree: super::OriginalTree<'a, T>,
    pub owner: Option<&'a GpuMerkleStacked<T>>,
    pub source: Option<&'a crate::staged_backend::StackedMatrix<T>>,
    pub layout: &'a StackedBatchLayout,
}

impl<'a, T> From<&'a GpuMerkleStacked<T>> for GpuMerkleStackedRef<'a, T>
where
    T: Sized + std::fmt::Debug + Clone + Send + Sync + Default + Copy,
{
    fn from(data: &'a GpuMerkleStacked<T>) -> Self {
        let stacked =
            data.stacked.as_ref().expect("stacked commitment must materialize its matrix");
        Self {
            tree: super::OriginalTree::Device(&data.merkle),
            owner: Some(data),
            source: Some(stacked),
            layout: &stacked.layout,
        }
    }
}

/// Complete local readers for the same late-mu scalar projection.
pub struct FunctionalReplica<'a> {
    pub lane: crate::staged_backend::DeviceLane,
    pub sources: Vec<&'a crate::staged_backend::StackedMatrix<BackendVal>>,
    pub workspace_bytes: usize,
}
pub(super) struct ScalarMirror {
    pub(super) lane: crate::staged_backend::DeviceLane,
    pub(super) evals: DeviceAllocation<BackendChallenge>,
    pub(super) variables: usize,
}
fn project_originals(
    sources: &[&crate::staged_backend::StackedMatrix<BackendVal>],
    mu: &[BackendChallenge],
    height: usize,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
) -> Result<DeviceAllocation<BackendChallenge>, &'static str> {
    use cuda_kernels::cudart::{binding::cudaMemsetAsync, error::cuda_check};
    let n = 1usize << height;
    let combined =
        DeviceAllocation::<BackendChallenge>::alloc_async_from_pool(n, stream.clone(), pool)
            .map_err(|_| "late K allocation")?;
    unsafe {
        cuda_check(cudaMemsetAsync(
            combined.as_mut_ptr().cast(),
            0,
            combined.byte_len(),
            stream.as_raw(),
        ))
        .map_err(|_| "late K initialization")?;
    }
    let coefficients = host2device_ef_stacked(mu, stream, pool)?;
    let mut offset = 0;
    for source in sources {
        source.for_base_columns(stream, pool, |first, width, base| {
            unsafe {
                cuda_kernels::cudart::error::cuda_check(
                    cuda_kernels::ops::common::stacked_base_soa_q_row_accumulate_cuda(
                        base.cast(),
                        coefficients.as_ptr().add(offset + first).cast(),
                        combined.as_mut_ptr().cast(),
                        n as u32,
                        width as u32,
                        stream.as_raw(),
                    ),
                )
                .map_err(|_| "CUDA stacked base soa q row accumulate launch")?;
            }
            Ok(())
        })?;
        offset += source.layout.width;
    }
    assert_eq!(offset, mu.len());
    stream.synchronize().map_err(|_| "late K projection completion")?;
    Ok(combined)
}
pub(super) fn fold_mirrors(
    mirrors: &mut [ScalarMirror],
    r: BackendChallenge,
) -> Result<(), &'static str> {
    use rayon::prelude::*;
    let results = mirrors
        .par_iter_mut()
        .map(|mirror| {
            let lane = mirror.lane.clone();
            lane.group.submit(lane.rank, || {
                let stream = lane.session().consumer_stream();
                let pool = lane.session().pool();
                let half = 1usize << (mirror.variables - 1);
                let next = DeviceAllocation::<BackendChallenge>::alloc_async_from_pool(
                    half,
                    stream.clone(),
                    pool,
                )
                .map_err(|_| "mirrored K fold allocation")?;
                cuda_check(unsafe {
                    cuda_kernels::ops::common::bound_poly_var_bottom_cuda(
                        half as u32,
                        (&r as *const BackendChallenge).cast(),
                        mirror.evals.as_ptr().cast(),
                        next.as_mut_ptr().cast(),
                        stream.as_raw(),
                    )
                })
                .map_err(|_| "mirrored K fold launch")?;
                mirror.evals = next;
                mirror.variables -= 1;
                Ok(())
            })
        })
        .collect::<Vec<_>>();
    results.into_iter().collect()
}
pub(super) fn commit_scalar_group(
    leader: &DeviceAllocation<BackendChallenge>,
    variables: usize,
    mirrors: &[ScalarMirror],
    lane: Option<&crate::staged_backend::DeviceLane>,
    blowup: usize,
    folding: usize,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
) -> Result<GpuMerkleStacked<BackendVal>, &'static str> {
    use rayon::prelude::*;
    let bits = (mirrors.len() + 1).ilog2() as usize;
    let bits = bits.min(blowup).min(variables + blowup - folding);
    let count = 1usize << bits;
    let work = |rank: usize,
                values: &DeviceAllocation<BackendChallenge>,
                stream: &Arc<CudaStream>,
                pool: &CudaMemPool| {
        let _device = cuda_kernels::cudart::resource::CudaDeviceScope::new(
            stream.device().map_err(|_| "scalar stream device")? as usize,
        )
        .map_err(|_| "scalar submitter device")?;
        super::open_whir::commit_iopp_codeword(
            values,
            variables,
            blowup,
            folding,
            cuda_kernels::ntt_mle::NttBranch::new(bits as u32, rank as u32),
            stream,
            pool,
        )
        .map(GpuMerkleStacked::non_stacked)
    };
    let results = (0..count)
        .into_par_iter()
        .map(|rank| {
            let selected = if rank == 0 { lane } else { Some(&mirrors[rank - 1].lane) };
            let values = if rank == 0 { leader } else { &mirrors[rank - 1].evals };
            if let Some(lane) = selected {
                lane.group.submit(lane.rank, || {
                    let mut data = work(
                        rank,
                        values,
                        lane.session().consumer_stream(),
                        lane.session().pool(),
                    )?;
                    data.lane = Some(lane.clone());
                    Ok(data)
                })
            } else {
                work(rank, values, stream, pool)
            }
        })
        .collect::<Vec<_>>();
    let trees = results.into_iter().collect::<Result<Vec<_>, _>>()?;
    GpuMerkleStacked::join(trees, stream, pool)
}

use p3_field::AbstractField;
use pcs::{utils::unipoly::UniPoly, whir::sumcheck::SumcheckInstanceProof};

/// Initial left matrix for one retained reduction batch. Physical batches
/// borrow committed base SOA; factored groups borrow a materialized Ext view.
#[derive(Clone, Copy)]
enum StackedReductionLeft<'a, F: Copy, EF: Copy> {
    Base(&'a DeviceAllocation<F>),
    Ext(&'a DeviceAllocation<EF>),
}

fn pair_message(
    f: StackedReductionLeft<'_, BackendVal, BackendChallenge>,
    q: &DeviceAllocation<BackendChallenge>,
    height: usize,
    width: usize,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
) -> Result<[BackendChallenge; 2], &'static str> {
    let half = height / 2;
    let partial_count = (half * width).div_ceil(256);
    let partials = DeviceAllocation::<BackendChallenge>::alloc_async_from_pool(
        2 * partial_count,
        stream.clone(),
        pool,
    )
    .map_err(|_| "functional round partials")?;
    let sums = DeviceAllocation::<BackendChallenge>::alloc_async_from_pool(2, stream.clone(), pool)
        .map_err(|_| "functional round result")?;
    let temp_bytes = cuda_kernels::cuda_sum::get_pair_sum_temp_storage_bytes(2 * partial_count)
        .map_err(|_| "CUDA pair reduction workspace")?;
    let temp = DeviceAllocation::<u8>::alloc_async_from_pool(temp_bytes, stream.clone(), pool)
        .map_err(|_| "functional round reduction")?;
    unsafe {
        match f {
            StackedReductionLeft::Base(values) => cuda_kernels::cudart::error::cuda_check(
                cuda_kernels::ops::common::pair_product_base_round_fused_cuda(
                    half as u32,
                    width as u32,
                    height as u32,
                    values.as_ptr().cast(),
                    q.as_ptr().cast(),
                    partials.as_mut_ptr().cast(),
                    stream.as_raw(),
                ),
            )
            .map_err(|_| "CUDA pair product base round fused launch")?,
            StackedReductionLeft::Ext(values) => cuda_kernels::cudart::error::cuda_check(
                cuda_kernels::ops::common::pair_product_round_fused_cuda(
                    half as u32,
                    width as u32,
                    values.as_ptr().cast(),
                    q.as_ptr().cast(),
                    partials.as_mut_ptr().cast(),
                    stream.as_raw(),
                ),
            )
            .map_err(|_| "CUDA pair product round fused launch")?,
        }
        cuda_check(cuda_kernels::cuda_sum::cuda_pair_sum_ext(
            partials.as_ptr().cast(),
            (2 * partial_count) as u32,
            sums.as_mut_ptr().cast(),
            temp.as_mut_ptr().cast(),
            temp.byte_len(),
            stream.as_raw(),
        ))
        .map_err(|_| "functional round pair reduction")?;
    }
    let sums = sums.to_host_vec_on(stream).map_err(|_| "functional round completion")?;
    Ok([sums[0], sums[1]])
}

fn pair_fold(
    f: StackedReductionLeft<'_, BackendVal, BackendChallenge>,
    q: &DeviceAllocation<BackendChallenge>,
    height: usize,
    width: usize,
    challenge: BackendChallenge,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
) -> Result<(DeviceAllocation<BackendChallenge>, DeviceAllocation<BackendChallenge>), &'static str>
{
    let half = height / 2;
    let allocate = || {
        DeviceAllocation::<BackendChallenge>::alloc_async_from_pool(
            half * width,
            stream.clone(),
            pool,
        )
        .map_err(|_| "functional next generation")
    };
    let f_new = allocate()?;
    let q_new = allocate()?;
    let challenge_ptr = (&challenge as *const BackendChallenge).cast();
    unsafe {
        match f {
            StackedReductionLeft::Base(values) => cuda_kernels::cudart::error::cuda_check(
                cuda_kernels::ops::common::bound_base_f_and_ext_q_matrix_var_bottom_cuda(
                    half as u32,
                    width as u32,
                    height as u32,
                    challenge_ptr,
                    values.as_ptr().cast(),
                    q.as_ptr().cast(),
                    f_new.as_mut_ptr().cast(),
                    q_new.as_mut_ptr().cast(),
                    stream.as_raw(),
                ),
            )
            .map_err(|_| "CUDA bound base f and ext q matrix var bottom launch")?,
            StackedReductionLeft::Ext(values) => {
                for (src, dst) in [(values, &f_new), (q, &q_new)] {
                    cuda_kernels::cudart::error::cuda_check(
                        cuda_kernels::ops::common::bound_matrix_var_bottom_cuda(
                            half as u32,
                            width as u32,
                            challenge_ptr,
                            src.as_ptr().cast(),
                            dst.as_mut_ptr().cast(),
                            stream.as_raw(),
                        ),
                    )
                    .map_err(|_| "CUDA bound matrix var bottom launch")?;
                }
            }
        }
    }
    Ok((f_new, q_new))
}

#[derive(Clone, Copy)]
enum PairPass {
    Message,
    Fold(usize, BackendChallenge),
}

fn reduce_pair_products<S>(
    num_rounds: usize,
    mut running_claim: BackendChallenge,
    transcript: &mut PcsRoundDriver<'_, S>,
    mut pass: impl FnMut(PairPass) -> Result<[BackendChallenge; 2], &'static str>,
) -> Result<
    (SumcheckInstanceProof<BackendChallenge>, Vec<BackendChallenge>, BackendChallenge),
    &'static str,
>
where
    S: ProofProtocol,
{
    let mut challenges = Vec::with_capacity(num_rounds);
    let mut polys = Vec::with_capacity(num_rounds);
    for round in 0..num_rounds {
        let [g0, g2] = pass(PairPass::Message)?;
        let poly = UniPoly::from_evals_quadratic_012(g0, running_claim - g0, g2);
        transcript.observe_extension(&poly.coeffs);
        let r = transcript.sample_challenge();
        running_claim = poly.evaluate(&r);
        challenges.push(r);
        polys.push(poly);
        if round + 1 != num_rounds {
            pass(PairPass::Fold(round, r))?;
        }
    }
    Ok((SumcheckInstanceProof::new(polys), challenges, running_claim))
}

use prover_core::engine::working_set::{Lease, WorkingSet};

enum FoldBacking<T: Copy> {
    Host(Vec<T>, Option<Lease>),
    Device(DeviceAllocation<T>),
}
impl<T: cuda_kernels::cudart::allocation::DevicePlain> FoldBacking<T> {
    fn store(
        device: DeviceAllocation<T>,
        resident: bool,
        host: Option<&Arc<WorkingSet>>,
        stream: &CudaStream,
    ) -> Result<Self, &'static str> {
        if resident {
            Ok(Self::Device(device))
        } else {
            let credit = host
                .map(|h| {
                    h.reserve(device.byte_len(), "native Seal functional generation")
                        .map_err(|_| "native Seal functional host budget")
                })
                .transpose()?;
            let values =
                device.to_host_vec_on(stream).map_err(|_| "functional backing download")?;
            Ok(Self::Host(values, credit))
        }
    }
    fn consume(
        self,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> Result<DeviceAllocation<T>, &'static str> {
        match self {
            Self::Device(data) => Ok(data),
            Self::Host(data, _credit) => DeviceAllocation::from_host_staged(&data, stream, pool)
                .map_err(|_| "functional fold upload"),
        }
    }
}

enum FunctionalLeft {
    Base(FoldBacking<BackendVal>),
    Ext(FoldBacking<BackendChallenge>),
}
struct FunctionalTile {
    f: FunctionalLeft,
    q: FoldBacking<BackendChallenge>,
    width: usize,
    pending: [BackendChallenge; 2],
}
impl FunctionalTile {
    fn fold(
        self,
        height: usize,
        challenge: BackendChallenge,
        resident: bool,
        host: Option<&Arc<WorkingSet>>,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> Result<Self, &'static str> {
        let q = self.q.consume(stream, pool)?;
        let (f, next_q) = match self.f {
            FunctionalLeft::Base(f) => pair_fold(
                StackedReductionLeft::Base(&f.consume(stream, pool)?),
                &q,
                height,
                self.width,
                challenge,
                stream,
                pool,
            ),
            FunctionalLeft::Ext(f) => pair_fold(
                StackedReductionLeft::Ext(&f.consume(stream, pool)?),
                &q,
                height,
                self.width,
                challenge,
                stream,
                pool,
            ),
        }?;
        drop(q);
        let pending = if height > 2 {
            pair_message(
                StackedReductionLeft::Ext(&f),
                &next_q,
                height / 2,
                self.width,
                stream,
                pool,
            )?
        } else {
            [BackendChallenge::zero(); 2]
        };
        Ok(Self {
            f: FunctionalLeft::Ext(FoldBacking::store(f, resident, host, stream)?),
            q: FoldBacking::store(next_q, resident, host, stream)?,
            width: self.width,
            pending,
        })
    }
}

/// Convert an extension value into five raw u32 Montgomery limbs matching CUDA QuinticExt.
/// KoalaBear transparently wraps a Montgomery-form u32; transmuting its five base limbs preserves
/// their raw representation.
fn challenge_to_u32s(ef: &BackendChallenge) -> [u32; 5] {
    let words: [BackendVal; 5] = ef.as_base_slice().try_into().expect("KoalaBear ext5 basis");
    // KoalaBear is repr(transparent) over its raw Montgomery u32. Both size and concrete
    // field representation are fixed here; canonical conversion would change the GPU ABI.
    unsafe { std::mem::transmute::<[BackendVal; 5], [u32; 5]>(words) }
}

/// Pre-combine only sources that write the exact same physical selector cell.
/// Flattened extension limbs normally occupy distinct aligned stacked columns;
/// grouping them by logical extension value would move every limb into the
/// first column and make the reduction Q disagree with Q(u).
fn merge_sources_for_q_device(
    layout: &StackedBatchLayout,
    src_coeffs: &[BackendChallenge],
) -> Vec<cuda_kernels::ops::stacking::MergedSourceCuda> {
    assert_eq!(layout.sources.len(), src_coeffs.len());
    let mut by_physical_cell = BTreeMap::<(usize, usize, usize), BackendChallenge>::new();
    for (source, coeff) in layout.sources.iter().zip(src_coeffs) {
        let key = (source.selector_bits, source.slot, source.stacked_col);
        let entry = by_physical_cell.entry(key).or_insert_with(BackendChallenge::zero);
        *entry = entry.clone() + coeff.clone();
    }
    by_physical_cell
        .into_iter()
        .map(|((selector_bits, slot, stacked_col), coeff)| {
            cuda_kernels::ops::stacking::MergedSourceCuda {
                coeff: challenge_to_u32s(&coeff),
                selector_bits: selector_bits as u32,
                slot: slot as u32,
                stacked_col: stacked_col as u32,
            }
        })
        .collect()
}

/// Shared CUDA EQ tables for every selector depth of a single statement.
struct StackedEqPrefix {
    data: DeviceAllocation<BackendChallenge>,
    offsets: DeviceAllocation<u32>,
    sizes: DeviceAllocation<u32>,
}
impl StackedEqPrefix {
    fn selectors<'a>(layouts: impl IntoIterator<Item = &'a StackedBatchLayout>) -> BTreeSet<usize> {
        layouts
            .into_iter()
            .flat_map(|layout| layout.sources.iter().map(|source| source.selector_bits))
            .collect()
    }

    fn build<'a>(
        layouts: impl IntoIterator<Item = &'a StackedBatchLayout>,
        point: &[BackendChallenge],
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> Result<Self, &'static str> {
        let height = point.len();
        let bits = Self::selectors(layouts);
        let mut offsets = vec![0u32; height + 1];
        let mut sizes = vec![0u32; height + 1];
        let mut length = 0;
        for &b in &bits {
            offsets[b] = length;
            sizes[b] = 1u32 << (height - b);
            length += sizes[b];
        }
        let inputs = DeviceAllocation::from_host_staged(point, stream, pool)
            .map_err(|_| "functional EQ point")?;
        let offsets_d = DeviceAllocation::from_host_staged(&offsets, stream, pool)
            .map_err(|_| "functional EQ offsets")?;
        let sizes_d = DeviceAllocation::from_host_staged(&sizes, stream, pool)
            .map_err(|_| "functional EQ sizes")?;
        let data = DeviceAllocation::<BackendChallenge>::alloc_async_from_pool(
            length as usize,
            stream.clone(),
            pool,
        )
        .map_err(|_| "functional EQ bank")?;
        for b in bits {
            unsafe {
                cuda_kernels::ops::common::get_evals_serial_ext_cuda(
                    sizes[b],
                    (height - b) as u32,
                    0,
                    inputs.as_ptr().cast(),
                    data.as_mut_ptr().add(offsets[b] as usize).cast(),
                    stream,
                    pool,
                )
                .map_err(|_| "CUDA equality polynomial launch")?;
            }
        }
        Ok(Self { data, offsets: offsets_d, sizes: sizes_d })
    }
}

fn build_q_matrix_from_coeffs_device(
    layout: &StackedBatchLayout,
    source_coeffs: &[Challenge],
    eq: &StackedEqPrefix,
    stack_log_height: usize,
    stream: &Arc<CudaStream>,
    mem_pool: &CudaMemPool,
) -> Result<DeviceAllocation<Challenge>, &'static str> {
    let stack_height = 1usize << stack_log_height;
    // Flattened extension limbs share one physical `(stacked_col, slot)`.
    // Merge them before launching the non-atomic Q writer so every output
    // cell has exactly one CUDA producer.
    let sources = merge_sources_for_q_device(layout, source_coeffs);
    let source_table = DeviceAllocation::from_host_staged(&sources, stream, mem_pool)
        .map_err(|_| "functional residual coefficients")?;
    let q = DeviceAllocation::<Challenge>::alloc_async_from_pool(
        stack_height * layout.width,
        stream.clone(),
        mem_pool,
    )
    .map_err(|_| "functional residual Q")?;
    unsafe {
        cuda_kernels::cudart::error::cuda_check(cuda_kernels::ops::stacking::build_q_matrix_cuda(
            source_table.as_ptr().cast(),
            source_table.len() as u32,
            eq.data.as_ptr().cast(),
            eq.offsets.as_ptr().cast(),
            eq.sizes.as_ptr().cast(),
            q.as_mut_ptr().cast(),
            stack_height as u32,
            layout.width as u32,
            stream.as_raw(),
        ))
        .map_err(|_| "CUDA build q matrix launch")?;
    }
    Ok(q)
}

pub(super) fn stack_opened_values<F: p3_field::Field>(
    per_matrix_values: &[Vec<F>],
    layout: &StackedBatchLayout,
) -> Vec<F> {
    let width = layout.width;
    let mut stacked = vec![F::zero(); width];
    for source in &layout.sources {
        let mat_idx = source.matrix_idx;
        if mat_idx >= per_matrix_values.len() {
            continue;
        }
        let mat_vals = &per_matrix_values[mat_idx];
        let base_col = source.base_col;
        let stacked_col = source.stacked_col;
        let n_cols = mat_vals.len().saturating_sub(base_col);
        for col in 0..n_cols {
            let val = mat_vals.get(base_col + col).copied().unwrap_or(F::zero());
            if stacked_col + col < width {
                stacked[stacked_col + col] = val;
            }
        }
    }
    stacked
}

/// Geometry-only workspace width; coefficients do not prune the factor inventory.
#[cfg(test)]
fn functional_reduction_width(layout: &StackedBatchLayout) -> usize {
    hybrid_batch_geometry(layout).width
}

fn minimum_functional_workspace<'a>(
    plans: &[HybridBatchPlan],
    sources: impl IntoIterator<Item = &'a crate::staged_backend::StackedMatrix<BackendVal>>,
    height: usize,
    rank: usize,
    ranks: usize,
) -> Result<usize, &'static str> {
    use cuda_kernels::ops::stacking::{FactorGroupCuda, MergedSourceCuda};
    let sources = sources.into_iter().collect::<Vec<_>>();
    let n = 1usize << height;
    let ext = size_of::<BackendChallenge>();
    let selector_rows = StackedEqPrefix::selectors(sources.iter().map(|s| &s.layout))
        .into_iter()
        .map(|bits| n >> bits)
        .sum::<usize>();
    let eq = selector_rows * ext + 2 * (height + 1) * size_of::<u32>();
    let eq_setup = height * ext + ((1 << (height / 2)) + (1 << height.div_ceil(2))) * ext;
    let partials = 2 * (n / 2).div_ceil(256);
    let sum = (partials + 2) * ext
        + cuda_kernels::cuda_sum::get_pair_sum_temp_storage_bytes(partials)
            .map_err(|_| "CUDA pair reduction workspace")?;
    let mut inventory = 0;
    let mut peak = (eq + eq_setup).max(3 * n * ext + sum);
    for (plan, source) in plans.iter().zip(sources) {
        let materialize = source.single_column_workspace();
        if let Some(factor) = &plan.factor {
            for group in &factor.groups {
                if inventory % ranks == rank {
                    let start = group.source_offset as usize;
                    let inputs = &factor.sources[start..start + group.source_count as usize];
                    let staged = inputs
                        .iter()
                        .map(|input| materialize[input.stacked_col as usize])
                        .max()
                        .unwrap_or(0);
                    let descriptors = size_of::<FactorGroupCuda>() + size_of_val(inputs);
                    peak = peak.max(eq + 2 * n * ext + (descriptors + staged).max(sum));
                }
                inventory += 1;
            }
        }
        if let Some(layout) = &plan.residual_layout {
            let mut descriptors = vec![0; layout.width];
            for source in &layout.sources {
                descriptors[source.stacked_col] += size_of::<MergedSourceCuda>();
            }
            for (column, descriptors) in descriptors.into_iter().enumerate() {
                if inventory % ranks == rank {
                    let physical =
                        plan.residual_columns.get(column).map_or(column, |&index| index as usize);
                    let base = n * size_of::<BackendVal>();
                    peak = peak
                        .max(eq + base + materialize[physical].max(n * ext + descriptors.max(sum)));
                }
                inventory += 1;
            }
        }
    }
    Ok(peak)
}

#[derive(Debug)]
pub enum OpeningError {
    Cuda { phase: &'static str, source: CudaError },
    Invalid(&'static str),
}

impl OpeningError {
    pub(crate) fn phase(&self) -> &'static str {
        match self {
            Self::Cuda { phase, .. } | Self::Invalid(phase) => phase,
        }
    }
}

impl From<&'static str> for OpeningError {
    fn from(phase: &'static str) -> Self {
        Self::Invalid(phase)
    }
}

impl std::fmt::Display for OpeningError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cuda { phase, source } => write!(f, "{phase}: {source}"),
            Self::Invalid(phase) => f.write_str(phase),
        }
    }
}

impl std::error::Error for OpeningError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Cuda { source, .. } => Some(source),
            Self::Invalid(_) => None,
        }
    }
}

/// Geometry and Fiat–Shamir schedule of one functional opening.
pub struct WhirOpenParams<'a> {
    pub stack_log_height: usize,
    pub grinding_bits_batching: usize,
    pub grinding_bits_query: usize,
    pub grinding_bits_folding: usize,
    pub log_blowup: usize,
    pub round_query_counts: &'a [usize],
    pub round_ood_samples: usize,
    pub round_schedule: &'a [WhirRoundSchedule],
}

/// Explicit base-column functional statement. Originals remain live through y,
/// independent late K, and regenerated input openings.
pub fn pcs_open_functional_cuda<S>(
    batches: Vec<GpuMerkleStackedRef<'_, Val>>,
    point: &[Challenge],
    coefficients: &[Vec<Vec<Challenge>>],
    replicas: &[FunctionalReplica<'_>],
    target: Challenge,
    params: WhirOpenParams<'_>,
    workspace_bytes: usize,
    host: Option<&Arc<WorkingSet>>,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
    transcript: &mut PcsRoundDriver<'_, S>,
) -> Result<crate::pcs_open::Proof, OpeningError>
where
    S: ProofProtocol,
    prover_core::protocol::traits::Commitment<S>: From<prover_core::protocol::hash::ByteDigest>,
{
    let WhirOpenParams {
        stack_log_height,
        grinding_bits_batching,
        grinding_bits_query,
        grinding_bits_folding,
        log_blowup,
        round_query_counts,
        round_ood_samples,
        round_schedule,
    } = params;
    use cuda_kernels::cudart::{
        binding::{cudaMemcpyAsync, cudaMemcpyKind_cudaMemcpyDeviceToDevice},
        error::cuda_check,
    };
    if batches.len() != 2 || coefficients.len() != 2 || point.len() > stack_log_height {
        return Err("functional stacked manifest".into());
    }
    transcript.observe_values(&[Val::from_canonical_u32(0x465354)]);
    let mut full_point = point.to_vec();
    full_point.resize(stack_log_height, Challenge::zero());
    let n = 1usize << stack_log_height;
    let mut source_coefficients = Vec::new();
    let mut plans = Vec::new();
    for (batch, coeffs) in batches.iter().zip(coefficients) {
        let source = batch.source.ok_or("functional original source owner")?;
        if source.layout.log_height != stack_log_height {
            return Err("functional stack height".into());
        }
        let a = source
            .layout
            .sources
            .iter()
            .map(|s| coeffs[s.matrix_idx][s.base_col])
            .collect::<Vec<_>>();
        plans.push(hybrid_batch_plan(&source.layout, &a));
        source_coefficients.push(a);
    }
    let leader_lane = batches.iter().filter_map(|b| b.owner).find_map(|o| o.lane.clone());
    let team_width = replicas.len() + 1;
    struct RankTiles {
        tiles: Vec<FunctionalTile>,
        capacity_cells: usize,
    }
    let width = plans
        .iter()
        .map(|p| {
            p.factor.as_ref().map_or(0, |p| p.groups.len())
                + p.residual_layout.as_ref().map_or(0, |p| p.width)
        })
        .sum::<usize>();
    use rayon::prelude::*;
    let constructed = (0..team_width)
        .into_par_iter()
        .map(|rank| {
            let (lane, budget) = if rank == 0 {
                (leader_lane.as_ref(), workspace_bytes)
            } else {
                let replica = &replicas[rank - 1];
                (Some(&replica.lane), replica.workspace_bytes)
            };
            let (stream, pool) = lane
                .map_or((stream, pool), |l| (l.session().consumer_stream(), l.session().pool()));
            let assigned = width.saturating_sub(rank).div_ceil(team_width);
            if assigned == 0 {
                return Ok(RankTiles { tiles: Vec::new(), capacity_cells: 0 });
            }
            let work = || {
                let _device = cuda_kernels::cudart::resource::CudaDeviceScope::new(
                    stream.device().map_err(|_| "functional source device")? as usize,
                )
                .map_err(|_| "functional source binding")?;
                let bytes = pool
                    .available_bytes()
                    .map_err(|_| "functional workspace capacity")?
                    .min(budget);
                let preferred = bytes.saturating_sub(1024 << 20) / (n * 72);
                let tight = preferred == 0;
                let columns = if tight {
                    let sources = (0..plans.len()).map(|i| {
                        if rank == 0 {
                            batches[i].source.unwrap()
                        } else {
                            replicas[rank - 1].sources[i]
                        }
                    });
                    let minimum = minimum_functional_workspace(
                        &plans,
                        sources,
                        stack_log_height,
                        rank,
                        team_width,
                    )?;
                    if bytes < minimum {
                        return Err("functional workspace cannot fit one column");
                    }
                    1
                } else {
                    preferred.min(assigned)
                };
                let resident = assigned <= columns;
                let eq_prefix = StackedEqPrefix::build(
                    batches.iter().map(|b| b.layout),
                    &full_point,
                    stream,
                    pool,
                )?;
                let mut tiles = Vec::new();
                let mut inventory_start = 0;
                for (batch_index, (plan, a)) in plans.iter().zip(&source_coefficients).enumerate() {
                    let source = if rank == 0 {
                        batches[batch_index].source.unwrap()
                    } else {
                        replicas[rank - 1].sources[batch_index]
                    };
                    let source_columns = if tight { 1 } else { source.column_batch };
                    if let Some(factor) = &plan.factor {
                        let selected = (0..factor.groups.len())
                            .filter(|i| (inventory_start + *i) % team_width == rank)
                            .collect::<Vec<_>>();
                        inventory_start += factor.groups.len();
                        for chosen in selected.chunks(columns.max(1)) {
                            let mut groups = Vec::with_capacity(chosen.len());
                            let mut sources = Vec::new();
                            for &i in chosen {
                                let mut group = factor.groups[i];
                                let start = group.source_offset as usize;
                                group.source_offset = sources.len() as u32;
                                sources.extend_from_slice(
                                    &factor.sources[start..start + group.source_count as usize],
                                );
                                groups.push(group);
                            }
                            let used = sources
                                .iter()
                                .map(|s| s.stacked_col as usize)
                                .collect::<BTreeSet<_>>();
                            let factor = FactorizedBatchPlan { groups, sources };
                            let (f, q) = build_factorized_pair_device(
                                |consume| {
                                    // The first callback initializes the accumulator and Q.
                                    consume(0, 0, std::ptr::null())?;
                                    for first in (0..source.layout.width).step_by(source_columns) {
                                        let end = (first + source_columns).min(source.layout.width);
                                        if used.range(first..end).next().is_some() {
                                            source.with_columns(
                                                first,
                                                end - first,
                                                stream,
                                                pool,
                                                |base| consume(first, end - first, base),
                                            )?;
                                        }
                                    }
                                    Ok(())
                                },
                                &factor,
                                &eq_prefix,
                                stack_log_height,
                                stream,
                                pool,
                            )?;
                            let pending = pair_message(
                                StackedReductionLeft::Ext(&f),
                                &q,
                                n,
                                chosen.len(),
                                stream,
                                pool,
                            )?;
                            tiles.push(FunctionalTile {
                                f: FunctionalLeft::Ext(FoldBacking::store(
                                    f, resident, host, stream,
                                )?),
                                q: FoldBacking::store(q, resident, host, stream)?,
                                width: chosen.len(),
                                pending,
                            });
                        }
                    }
                    let Some(layout) = &plan.residual_layout else { continue };
                    let selected = (0..layout.width)
                        .filter(|i| (inventory_start + *i) % team_width == rank)
                        .collect::<Vec<_>>();
                    inventory_start += layout.width;
                    let mut remap = vec![usize::MAX; layout.width];
                    for chosen in selected.chunks(columns.max(1)) {
                        let width = chosen.len();
                        for (new, &old) in chosen.iter().enumerate() {
                            remap[old] = new;
                        }
                        let mut coeffs = Vec::new();
                        let sources = layout
                            .sources
                            .iter()
                            .enumerate()
                            .filter_map(|(i, s)| {
                                let slot = remap[s.stacked_col];
                                if slot == usize::MAX {
                                    return None;
                                }
                                coeffs.push(a[plan.residual_source_indices[i]]);
                                let mut s = s.clone();
                                s.stacked_col = slot;
                                Some(s)
                            })
                            .collect();
                        let tile_layout =
                            StackedBatchLayout { log_height: stack_log_height, width, sources };
                        let physical = chosen
                            .iter()
                            .map(|&i| {
                                if plan.residual_columns.is_empty() {
                                    i
                                } else {
                                    plan.residual_columns[i] as usize
                                }
                            })
                            .collect::<Vec<_>>();
                        let f = DeviceAllocation::<Val>::alloc_async_from_pool(
                            n * width,
                            stream.clone(),
                            pool,
                        )
                        .map_err(|_| "functional residual F")?;
                        let mut dst = 0;
                        while dst < width {
                            let mut end = dst + 1;
                            while end < width
                                && end - dst < source_columns
                                && physical[end] == physical[end - 1] + 1
                            {
                                end += 1;
                            }
                            source.with_columns(
                                physical[dst],
                                end - dst,
                                stream,
                                pool,
                                |base| {
                                    cuda_check(unsafe {
                                        cudaMemcpyAsync(
                                            f.as_mut_ptr().add(dst * n).cast(),
                                            base.cast(),
                                            n * (end - dst) * size_of::<BackendVal>(),
                                            cudaMemcpyKind_cudaMemcpyDeviceToDevice,
                                            stream.as_raw(),
                                        )
                                    })
                                    .map_err(|_| "functional residual column")
                                },
                            )?;
                            dst = end;
                        }
                        let q = build_q_matrix_from_coeffs_device(
                            &tile_layout,
                            &coeffs,
                            &eq_prefix,
                            stack_log_height,
                            stream,
                            pool,
                        )?;
                        let pending = pair_message(
                            StackedReductionLeft::Base(&f),
                            &q,
                            n,
                            width,
                            stream,
                            pool,
                        )?;
                        tiles.push(FunctionalTile {
                            f: FunctionalLeft::Base(FoldBacking::store(f, resident, host, stream)?),
                            q: FoldBacking::store(q, resident, host, stream)?,
                            width,
                            pending,
                        });
                        for &old in chosen {
                            remap[old] = usize::MAX;
                        }
                    }
                }
                stream.synchronize().map_err(|_| "functional source completion")?;
                Ok(RankTiles { tiles, capacity_cells: columns * n })
            };
            if let Some(lane) = lane {
                lane.group.submit(lane.rank, work)
            } else {
                work()
            }
        })
        .collect::<Vec<_>>();
    let mut rank_tiles = constructed.into_iter().collect::<Result<Vec<_>, _>>()?;
    let (sumcheck, challenges, _) =
        reduce_pair_products::<S>(stack_log_height, target, transcript, |pass| {
            let partials = rank_tiles
                .par_iter_mut()
                .enumerate()
                .map(|(rank, tiles)| {
                    let lane = if rank == 0 {
                        leader_lane.as_ref()
                    } else {
                        Some(&replicas[rank - 1].lane)
                    };
                    let (stream, pool) = lane.map_or((stream, pool), |l| {
                        (l.session().consumer_stream(), l.session().pool())
                    });
                    let mut work = || {
                        let _device = cuda_kernels::cudart::resource::CudaDeviceScope::new(
                            stream.device().map_err(|_| "functional tile device")? as usize,
                        )
                        .map_err(|_| "functional tile binding")?;
                        let mut sums = [BackendChallenge::zero(); 2];
                        match pass {
                            PairPass::Message => {
                                for tile in &tiles.tiles {
                                    let [a, b] = tile.pending;
                                    sums[0] += a;
                                    sums[1] += b;
                                }
                            }
                            PairPass::Fold(round, r) => {
                                let height = n >> round;
                                let resident = (height / 2)
                                    * tiles.tiles.iter().map(|tile| tile.width).sum::<usize>()
                                    <= tiles.capacity_cells;
                                let mut old = std::mem::take(&mut tiles.tiles);
                                for tile in old.drain(..) {
                                    tiles
                                        .tiles
                                        .push(tile.fold(height, r, resident, host, stream, pool)?);
                                }
                            }
                        }
                        Ok(sums)
                    };
                    if let Some(lane) = lane {
                        lane.group.submit(lane.rank, work)
                    } else {
                        work()
                    }
                })
                .collect::<Vec<_>>();
            let mut sums = [BackendChallenge::zero(); 2];
            for partial in partials {
                let [a, b] = partial?;
                sums[0] += a;
                sums[1] += b;
            }
            Ok(sums)
        })?;
    drop(rank_tiles);
    stream.synchronize().map_err(|_| "functional reduction completion")?;
    let v = challenges.into_iter().rev().collect::<Vec<_>>();
    let vdev = host2device_ef_stacked(&v, stream, pool)?;
    let eq = DeviceAllocation::<Challenge>::alloc_async_from_pool(n, stream.clone(), pool)
        .map_err(|_| "physical y equality")?;
    unsafe {
        cuda_kernels::ops::common::get_evals_serial_ext_cuda(
            n as u32,
            stack_log_height as u32,
            0,
            vdev.as_ptr().cast(),
            eq.as_mut_ptr().cast(),
            stream,
            pool,
        )
        .map_err(|_| "CUDA equality polynomial launch")?;
    }
    let physical_width = batches.iter().map(|b| b.layout.width).sum::<usize>();
    let y_device =
        DeviceAllocation::<Challenge>::alloc_async_from_pool(physical_width, stream.clone(), pool)
            .map_err(|_| "physical y result")?;
    let mut offset = 0;
    for batch in &batches {
        let source = batch.source.unwrap();
        // A complete y vector does not require complete partials, even if
        // every input column happens to be resident.
        let dot_columns = |first, width, base: *const BackendVal| {
            let count = n.div_ceil(256);
            let partials = DeviceAllocation::<Challenge>::alloc_async_from_pool(
                count * width,
                stream.clone(),
                pool,
            )
            .map_err(|_| "physical y partials")?;
            unsafe {
                cuda_check(cuda_kernels::ops::stacking::stacked_base_dot_cuda(
                    base.cast(),
                    eq.as_ptr().cast(),
                    partials.as_mut_ptr().cast(),
                    n as u32,
                    width as u32,
                    stream.as_raw(),
                ))
                .map_err(|_| "full physical y")?;
                cuda_check(cuda_kernels::cuda_sum::reduce_uniform_lanes(
                    partials.as_ptr().cast(),
                    count as u32,
                    width as u32,
                    1,
                    std::ptr::null_mut(),
                    y_device.as_mut_ptr().add(offset + first).cast(),
                    stream.as_raw(),
                ))
                .map_err(|_| "physical y reduction launch")?;
            }
            Ok(())
        };
        for first in (0..source.layout.width).step_by(source.column_batch) {
            let width = source.column_batch.min(source.layout.width - first);
            source
                .with_columns(first, width, stream, pool, |base| dot_columns(first, width, base))?;
        }
        offset += source.layout.width;
    }
    let y = y_device.to_host_vec_on(stream).map_err(|_| "physical y completion")?;
    drop((eq, vdev, y_device));
    transcript.observe_extension(&y);
    let grinding = transcript.grind(grinding_bits_batching)?;
    let mu = std::iter::once(Challenge::one())
        .chain((1..y.len()).map(|_| transcript.sample_challenge()))
        .collect::<Vec<_>>();
    let claim = mu.iter().zip(&y).map(|(&a, &b)| a * b).sum();

    let (leader, helpers) = rayon::join(
        || {
            let work = || {
                project_originals(
                    &batches.iter().map(|b| b.source.unwrap()).collect::<Vec<_>>(),
                    &mu,
                    stack_log_height,
                    stream,
                    pool,
                )
            };
            if let Some(lane) = &leader_lane {
                lane.group.submit(lane.rank, work)
            } else {
                let _device = cuda_kernels::cudart::resource::CudaDeviceScope::new(
                    stream.device().map_err(|_| "K stream device")? as usize,
                )
                .map_err(|_| "K submitter device")?;
                work()
            }
        },
        || {
            replicas
                .par_iter()
                .map(|replica| {
                    replica.lane.group.submit(replica.lane.rank, || {
                        let evals = project_originals(
                            &replica.sources,
                            &mu,
                            stack_log_height,
                            replica.lane.session().consumer_stream(),
                            replica.lane.session().pool(),
                        )?;
                        Ok(ScalarMirror {
                            lane: replica.lane.clone(),
                            evals,
                            variables: stack_log_height,
                        })
                    })
                })
                .collect::<Vec<_>>()
        },
    );
    let combined = leader?;
    let mirrors = helpers.into_iter().collect::<Result<Vec<_>, _>>()?;
    scalar_whir_tail::<S>(
        batches,
        combined,
        mirrors,
        leader_lane,
        &v,
        claim,
        StackingReductionProof { sumcheck, physical_evaluations: y },
        grinding,
        stack_log_height,
        grinding_bits_query,
        grinding_bits_folding,
        log_blowup,
        round_query_counts,
        round_ood_samples,
        round_schedule,
        host,
        stream,
        pool,
        transcript,
    )
}

/// Shared scalar continuation after the statement-specific stacking reduction.
fn scalar_whir_tail<S>(
    prover_data_batch: Vec<GpuMerkleStackedRef<'_, Val>>,
    combined_dev: DeviceAllocation<Challenge>,
    mut mirrors: Vec<ScalarMirror>,
    leader_lane: Option<crate::staged_backend::DeviceLane>,
    u: &[Challenge],
    running_claim: Challenge,
    reduction: StackingReductionProof<Challenge>,
    grinding_batching_data: Vec<Val>,
    stack_log_height: usize,
    grinding_bits_query: usize,
    grinding_bits_folding: usize,
    log_blowup: usize,
    round_query_counts: &[usize],
    round_ood_samples: usize,
    round_schedule: &[WhirRoundSchedule],
    host: Option<&Arc<WorkingSet>>,
    stream: &Arc<CudaStream>,
    mem_pool: &CudaMemPool,
    transcript: &mut PcsRoundDriver<'_, S>,
) -> Result<crate::pcs_open::Proof, OpeningError>
where
    S: ProofProtocol,
    prover_core::protocol::traits::Commitment<S>: From<prover_core::protocol::hash::ByteDigest>,
{
    let pending_input = std::sync::Mutex::new(None);
    let result = rayon::in_place_scope(|scope| {
        let _device = cuda_kernels::cudart::resource::CudaDeviceScope::new(
            stream.device().map_err(|_| "scalar stream device")? as usize,
        )
        .map_err(|_| "scalar driver device")?;
        use crate::pcs_open::open_whir::DeviceMultilinearPolynomial;
        use pcs::merkle::PrunedBatchProof;
        let stack_height = 1usize << stack_log_height;
        let committed_groups = round_schedule.len();

        // current_polys[0]=combined_evals(device),[1]=eq(u)(device).u = reduction opening_point.
        let u_dev = host2device_ef_stacked(&u, stream, mem_pool)?;
        let eq_dev = DeviceAllocation::<prover_core::Challenge>::alloc_async_from_pool(
            stack_height,
            stream.clone(),
            mem_pool,
        )
        .map_err(|_| "stacked eq allocation")?;
        unsafe {
            cuda_kernels::ops::common::get_evals_serial_ext_cuda(
                stack_height as u32,
                stack_log_height as u32,
                0,
                u_dev.as_ptr() as *const std::ffi::c_void,
                eq_dev.as_mut_ptr() as *mut std::ffi::c_void,
                stream,
                mem_pool,
            )
            .map_err(|_| "CUDA equality polynomial launch")?;
        }
        let mut current_polys: [DeviceMultilinearPolynomial; 2] = [
            DeviceMultilinearPolynomial::new(combined_dev, stack_log_height),
            DeviceMultilinearPolynomial::new(eq_dev, stack_log_height),
        ];
        let mut running_claim_host = running_claim;
        let scalar_scratch =
            ScalarScratch::new((1usize << stack_log_height) / 2, stream, mem_pool)?;

        let mut sumcheck_polys: Vec<UniPoly<prover_core::Challenge>> = Vec::new();
        let mut iopp_roots: Vec<[u32; 8]> = Vec::with_capacity(committed_groups);
        let mut iopp_trees: Vec<GpuMerkleStacked<Val>> = Vec::with_capacity(committed_groups);
        let mut ood_values: Vec<prover_core::Challenge> =
            Vec::with_capacity(committed_groups.saturating_sub(1) * round_ood_samples);
        let mut final_poly_evals: Vec<prover_core::Challenge> = Vec::new();
        // pruned_rounds[r] = (pruned_proof, opened_rows, query_to_unique_slot)
        let mut pruned_rounds: Vec<(
            PrunedBatchProof<u32, 8>,
            Vec<Vec<Vec<prover_core::Challenge>>>,
            Vec<u32>,
        )> = Vec::with_capacity(committed_groups);
        let mut query_witnesses: Vec<Vec<Val>> = Vec::with_capacity(committed_groups);
        let mut folding_witnesses: Vec<Vec<Val>> = Vec::with_capacity(committed_groups);

        // Commit and observe the first IOPP codeword root.
        let first_tree = commit_scalar_group(
            &current_polys[0].evals,
            current_polys[0].num_vars,
            &mirrors,
            leader_lane.as_ref(),
            round_schedule[0].log_blowup,
            round_schedule[0].log_folding,
            stream,
            mem_pool,
        )?;
        iopp_roots.push(first_tree.root());
        transcript.observe_root(pcs_config::commitment(first_tree.root()).into());
        iopp_trees.push(first_tree);

        for (round_idx, round) in round_schedule.iter().enumerate() {
            let current_codeword_log = round.codeword_log;
            let log_row_height = round.row_log_height();
            let remaining_dim = round.poly_log_after();
            let log_folding = round.log_folding;
            let log_blowup_r = round.log_blowup;

            // Run log_folding sumcheck rounds on F * eq_accum, without merging or an eq_factor.
            let mut group_challenges: Vec<prover_core::Challenge> = Vec::with_capacity(log_folding);
            let mut folding_witness: Vec<Val> = Vec::with_capacity(2 * log_folding);
            for _round in 0..log_folding {
                let (uni, r_j) = scalar_sumcheck_round::<S>(
                    &mut current_polys,
                    &mut running_claim_host,
                    transcript,
                    |tape| {
                        if grinding_bits_folding > 0 {
                            folding_witness.extend(tape.grind(grinding_bits_folding)?);
                        }
                        Ok(())
                    },
                    stream,
                    mem_pool,
                    &scalar_scratch,
                )?;
                fold_mirrors(&mut mirrors, r_j)?;
                group_challenges.push(r_j);
                sumcheck_polys.push(uni);
            }
            folding_witnesses.push(folding_witness);

            // On the last round observe final_poly_evals; otherwise commit the next codeword and
            // sample all OOD points before absorbing their answers.
            let mut ood_points = Vec::new();
            let ood_start = ood_values.len();
            if round_idx + 1 == committed_groups {
                final_poly_evals = device2host_ef_stacked(&current_polys[0].evals, stream)?;
                transcript.observe_extension(&final_poly_evals);
            } else {
                let next_round = round_schedule[round_idx + 1];
                let next_tree = commit_scalar_group(
                    &current_polys[0].evals,
                    current_polys[0].num_vars,
                    &mirrors,
                    leader_lane.as_ref(),
                    next_round.log_blowup,
                    next_round.log_folding,
                    stream,
                    mem_pool,
                )?;
                iopp_roots.push(next_tree.root());
                transcript.observe_root(pcs_config::commitment(next_tree.root()).into());
                iopp_trees.push(next_tree);
                ood_points.extend(
                    (0..round_ood_samples).map(|_| {
                        pow2_ext_point_stacked(transcript.sample_challenge(), remaining_dim)
                    }),
                );
                for point in &ood_points {
                    ood_values.push(evaluate_mix_device(
                        &current_polys[0].evals,
                        point,
                        stream,
                        mem_pool,
                    )?);
                }
                transcript.observe_extension(&ood_values[ood_start..]);
            }

            // query PoW + query_points.
            let qw = transcript.grind(grinding_bits_query)?;
            query_witnesses.push(qw);
            let query_points =
                transcript.sample_queries(round_query_counts[round_idx], current_codeword_log);

            // first_round input openings(round_idx==0):open ALL batches' merkle trees.
            // For multiple batches, follow open_stacked_input_batches_pruned and produce one
            // round_pruned entry per batch.
            if round_idx == 0 {
                let batches = &prover_data_batch;
                let queries = query_points.clone();
                let pending = &pending_input;
                let lane = leader_lane.clone();
                use cuda_kernels::cudart::resource::{CudaDeviceScope, CudaInFlightScope};
                let device =
                    stream.device().map_err(|_| "original opening stream device")? as usize;
                let recovery = CudaInFlightScope::current_recovery_handle(device);
                scope.spawn(move |_| {
                    let work = || {
                        open_stacked_inputs(
                            batches,
                            &queries,
                            stack_log_height,
                            log_blowup,
                            stream,
                            mem_pool,
                        )
                    };
                    let result = if let Some(lane) = lane {
                        lane.group.submit(lane.rank, work)
                    } else {
                        (|| {
                            let _device = CudaDeviceScope::new(device)
                                .map_err(|_| "original opening submitter device")?;
                            let mut flight = recovery.map(CudaInFlightScope::new);
                            let result = work();
                            if result.is_ok() {
                                if let Some(flight) = &mut flight {
                                    stream
                                        .synchronize()
                                        .map_err(|_| "original opening stream completion")?;
                                    flight.complete();
                                }
                            }
                            result
                        })()
                    };
                    *pending.lock().expect("original opening result owner") = Some(result);
                });
            }

            let (pruned_proof, opened_rows, slots) = open_iopp_rows_pruned_device(
                &query_points,
                &iopp_trees[round_idx],
                log_folding,
                stream,
                mem_pool,
            )?;

            // Keep transcript order while collecting the equality updates for one device pass.
            let gamma = transcript.sample_challenge();
            let mut gamma_power = gamma;
            let ood_count = ood_points.len();
            let mut eq_updates = Vec::with_capacity(ood_count + query_points.len());
            for (point, &value) in ood_points.into_iter().zip(&ood_values[ood_start..]) {
                running_claim_host = running_claim_host + gamma_power * value;
                eq_updates.push((point, gamma_power));
                gamma_power = gamma_power * gamma;
            }
            for _ in ood_count..round_ood_samples {
                gamma_power = gamma_power * gamma;
            }
            let mut scratch = Vec::new();
            let folded = pruned_proof
                .sorted_indices
                .iter()
                .zip(&opened_rows)
                .map(|(&row, opened)| {
                    scratch.clear();
                    scratch.extend_from_slice(&opened[0]);
                    fold_opened_iopp_row_stacked(
                        &mut scratch,
                        row as usize,
                        log_row_height,
                        &group_challenges,
                    )
                })
                .collect::<Vec<_>>();
            for (&qpoint, slot) in query_points.iter().zip(&slots) {
                let row_index = qpoint >> log_folding;
                let yi = folded[*slot as usize];
                running_claim_host = running_claim_host + gamma_power * yi;
                let qp2 = codeword_query_point_stacked(
                    row_index,
                    log_row_height,
                    remaining_dim,
                    log_blowup_r,
                );
                eq_updates.push((qp2, gamma_power));
                gamma_power = gamma_power * gamma;
            }
            accumulate_eq_batch(
                &current_polys[1].evals,
                remaining_dim,
                &eq_updates,
                host,
                stream,
                mem_pool,
            )?;
            pruned_rounds.push((pruned_proof, opened_rows, slots));
        }

        // Assemble the WhirProof for the stacked round-IOPP route.
        let sumcheck_transcript = pcs::whir::sumcheck::SumcheckInstanceProof::new(sumcheck_polys);
        let iopp_oracles: Vec<_> = iopp_roots.iter().map(|&r| pcs_config::commitment(r)).collect();
        // Convert pruned rounds to WhirRoundPrunedQueryProof through the product adapter.
        let round_pruned = pcs_config::assemble_round_pruned_iopp(pruned_rounds);
        let round_iopp = pcs::whir::whir_types::WhirRoundQueryProof {
            pruned: Some(round_pruned),
            query_witnesses,
            folding_witnesses,
        };
        let result: crate::pcs_open::Proof = pcs::whir::whir_types::WhirProof {
            stack_log_height: Some(stack_log_height),
            sumcheck_transcript,
            iopp_oracles,
            ood_values,
            round_iopp: Some(round_iopp),
            query_openings: WhirInputProof { pruned: None },
            grinding_batching_witness: grinding_batching_data,
            compact_folding_witnesses: Vec::new(),
            grinding_query_witness: Vec::new(),
            final_poly: final_poly_evals,
            iopp_pruned: None,
            stacking_reduction: Some(reduction),
        };
        Ok::<_, OpeningError>(result)
    });
    // in_place_scope joins the original opening even when scalar work failed.
    let mut result = result?;
    result.query_openings = pending_input
        .into_inner()
        .expect("original opening result owner")
        .expect("original opening submitted")?;
    Ok(result)
}

fn host2device_ef_stacked(
    slice: &[prover_core::Challenge],
    stream: &std::sync::Arc<cuda_kernels::cudart::stream::CudaStream>,
    mem_pool: &cuda_kernels::cudart::memory_pool::CudaMemPool,
) -> Result<DeviceAllocation<prover_core::Challenge>, &'static str> {
    DeviceAllocation::from_host_staged(slice, stream, mem_pool)
        .map_err(|_| "stacked host-to-device upload")
}

fn device2host_ef_stacked(
    dev: &DeviceAllocation<prover_core::Challenge>,
    stream: &std::sync::Arc<cuda_kernels::cudart::stream::CudaStream>,
) -> Result<Vec<prover_core::Challenge>, OpeningError> {
    dev.to_host_vec_on(stream)
        .map_err(|source| OpeningError::Cuda { phase: "stacked device-to-host readback", source })
}

#[cfg(test)]
mod tests;
