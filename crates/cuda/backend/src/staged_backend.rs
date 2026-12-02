//! Generic CUDA staged-backend primitives.
//!
//! This module owns the machine-independent CUDA staged backend. It has no machine, AIR, chip, SDK,
//! AOT, or product identity.

use std::sync::Arc;

use cuda_kernels::{
    cudart::{allocation::DeviceAllocation, memory_pool::CudaMemPool, stream::CudaStream},
    matrix::MatrixStorage,
    ntt_mle::ensure_ntt_set_up,
    pcs_commit::MerkleTree,
    KoalaBear,
};
use pcs::whir::whir_helpers::StackedBatchLayout;
use prover_core::{
    protocol::traits::{Commitment, ProofProtocol},
    Val,
};

use crate::pcs_config::{self, BackendChallenge};

/// One already-admitted participant. Constants and sessions retain their native
/// creation device; the enclosing proof owns physical permits through queries.
#[derive(Clone)]
pub struct DeviceLane {
    pub group: Arc<cuda_kernels::cudart::resource::CudaGroupScope>,
    pub rank: usize,
}
impl DeviceLane {
    pub fn session(&self) -> &cuda_kernels::cudart::resource::CudaSession {
        self.group.session(self.rank)
    }
}

/// Device commitment storage shared by generic commit and PCS opening.
pub struct GpuMerkleStacked<T: Sized + std::fmt::Debug + Clone + Send + Sync + Default + Copy> {
    pub merkle: MerkleTree<T>,
    pub stacked: Option<StackedMatrix<T>>,
    pub compact: Option<crate::pcs_commit::compact::CompactCommitData>,
    pub helpers: Vec<GpuMerkleStacked<T>>,
    pub upper: Option<MerkleTree<T>>,
    pub lane: Option<DeviceLane>,
}

/// Enclosing task's encoding workspace and optional complete base-F retention.
#[derive(Clone, Copy)]
pub struct StackedBudget {
    pub encoding_bytes: usize,
    pub retain_base: bool,
}

pub struct StackedMatrix<T: Copy> {
    pub values: Option<DeviceAllocation<T>>,
    pub originals: Vec<crate::pcs_commit::compact::CompactSource>,
    pub log_blowup: usize,
    pub column_batch: usize,
    pub layout: StackedBatchLayout,
    pub branch: cuda_kernels::ntt_mle::NttBranch,
}

impl<T: Sized + std::fmt::Debug + Clone + Send + Sync + Default + Copy> GpuMerkleStacked<T> {
    pub fn local(
        merkle: MerkleTree<T>,
        stacked: Option<StackedMatrix<T>>,
        compact: Option<crate::pcs_commit::compact::CompactCommitData>,
    ) -> Self {
        Self { merkle, stacked, compact, helpers: Vec::new(), upper: None, lane: None }
    }
    pub fn root(&self) -> [u32; 8] {
        self.upper.as_ref().unwrap_or(&self.merkle).merkle_root
    }
    pub fn global_log_n(&self) -> usize {
        self.merkle.max_log_n + (self.helpers.len() + 1).ilog2() as usize
    }
    pub fn non_stacked(merkle: MerkleTree<T>) -> Self {
        Self::local(merkle, None, None)
    }
}

#[derive(Clone)]
pub enum DeviceCommitMode {
    Compact {
        layout: pcs::whir::PairedBatchLayout,
        encoding_budget: Option<crate::pcs_commit::compact::EncodingBudget>,
    },
    Stacked {
        log_height: usize,
        column_alignment: usize,
        budget: Option<StackedBudget>,
    },
}

/// AirSet-free input for the logical CUDA backend's commitment transition.
#[derive(Clone)]
pub struct DeviceCommitDescriptor {
    pub log_blowup: usize,
    pub branch: cuda_kernels::ntt_mle::NttBranch,
    pub mode: DeviceCommitMode,
}

/// Commit device views whose owners remain live through the operation's synchronization.
pub fn commit_device_batch(
    traces: Vec<crate::pcs_commit::compact::CompactSource>,
    descriptor: DeviceCommitDescriptor,
    stream: Arc<CudaStream>,
    pool: &CudaMemPool,
) -> Result<GpuMerkleStacked<KoalaBear>, &'static str> {
    ensure_ntt_set_up().map_err(|_| "CUDA NTT setup")?;
    let data = match descriptor.mode {
        DeviceCommitMode::Stacked { log_height: stack_log_height, column_alignment, budget } => {
            let mut source = StackedMatrix::from_originals(
                traces,
                stack_log_height,
                column_alignment,
                descriptor.log_blowup,
            )?;
            source.branch = descriptor.branch;
            if let Some(budget) = budget {
                let column_bytes = ((1usize << stack_log_height)
                    + descriptor
                        .branch
                        .rows(stack_log_height as u32, descriptor.log_blowup as u32, 0)
                        .len())
                    * 4;
                let mut batch = (budget.encoding_bytes / column_bytes).min(source.layout.width);
                if batch >= 16 && batch < source.layout.width {
                    batch &= !15;
                }
                source.column_batch = batch;
                if source.column_batch == 0 {
                    return Err("stacked encoding lease cannot fit one column");
                }
                if budget.retain_base {
                    source.retain_base(&stream, pool)?;
                }
            }
            let merkle = source.commit(&stream, pool)?;
            GpuMerkleStacked::local(merkle, Some(source), None)
        }
        DeviceCommitMode::Compact { layout, encoding_budget } => {
            use crate::pcs_commit::compact::CompactCommitData;
            let mut compact =
                CompactCommitData::new(layout, traces, descriptor.log_blowup, usize::MAX)?;
            compact.branch = descriptor.branch;
            compact.encoding_budget = encoding_budget;
            let merkle = compact.commit(&stream, pool, false)?;
            GpuMerkleStacked::local(merkle, None, Some(compact))
        }
    };
    Ok(data)
}

/// AirSet-free descriptor for the permutation commitment operation.
pub struct PermutationCommitDescriptor {
    pub log_blowup: usize,
    pub layout_policy: prover_core::protocol::traits::PcsLayoutPolicy,
    pub encoding_budget: Option<crate::pcs_commit::compact::EncodingBudget>,
    pub native: Option<pcs::whir::paired::CompactGeometry>,
}

/// Generic device commitment state returned to the product transcript binding.
pub struct CommittedPermutation<S: ProofProtocol> {
    pub commitment: Commitment<S>,
    pub data: GpuMerkleStacked<Val>,
}

/// Commit immutable original extension permutation columns. Native Compact
/// consumes coefficient-strided views; retained policies own their required
/// column-major coefficient sources separately from AIR working folds.
pub fn commit_permutation_batch<S>(
    matrices: &[&MatrixStorage<BackendChallenge>],
    descriptor: PermutationCommitDescriptor,
    group: Option<(
        &[DeviceLane],
        Vec<Vec<crate::pcs_commit::compact::CompactSource>>,
        Vec<crate::pcs_commit::compact::EncodingBudget>,
    )>,
    stream: Arc<CudaStream>,
    pool: &CudaMemPool,
) -> Result<CommittedPermutation<S>, &'static str>
where
    S: ProofProtocol,
    prover_core::protocol::traits::Commitment<S>: From<prover_core::protocol::hash::ByteDigest>,
{
    use crate::pcs_commit::compact::CompactSource;
    use prover_core::protocol::traits::PcsLayoutPolicy;
    if descriptor.layout_policy != PcsLayoutPolicy::Compact {
        return Err("auxiliary commitment requires Compact BLAKE3 PCS");
    }
    let sources =
        matrices.iter().map(|source| CompactSource::extension_storage(source)).collect::<Vec<_>>();
    let dimensions = sources
        .iter()
        .map(CompactSource::dimensions)
        .map(|dims| {
            if let Some(geometry) = descriptor.native {
                prover_core::engine::hart_rows::stride_dimensions(dims, 5, geometry)
            } else {
                dims
            }
        })
        .collect::<Vec<_>>();
    let layout = pcs::whir::PairedBatchLayout::with_geometry(
        pcs::whir::PairedBatchKind::P,
        &dimensions,
        descriptor.native.unwrap_or_else(S::compact_geometry),
    )
    .map_err(|_| "invalid compact auxiliary layout")?;
    let descriptor = DeviceCommitDescriptor {
        branch: cuda_kernels::ntt_mle::NttBranch::FULL,
        log_blowup: descriptor.log_blowup,
        mode: DeviceCommitMode::Compact { layout, encoding_budget: descriptor.encoding_budget },
    };
    let data = if let Some((lanes, helpers, budgets)) = group {
        let mut sources = vec![sources];
        sources.extend(helpers);
        let descriptors = budgets
            .into_iter()
            .map(|encoding| {
                let mut descriptor = descriptor.clone();
                let DeviceCommitMode::Compact { encoding_budget, .. } = &mut descriptor.mode else {
                    unreachable!()
                };
                *encoding_budget = Some(encoding);
                descriptor
            })
            .collect();
        commit_device_group(sources, lanes, descriptors)?
    } else {
        commit_device_batch(sources, descriptor, stream, pool)?
    };
    Ok(CommittedPermutation { commitment: pcs_config::commitment(data.root()).into(), data })
}

/// Encode the disjoint absolute row branches of one canonical batch. Each
/// source list contains every original column on its own admitted device.
pub fn commit_device_group(
    sources: Vec<Vec<crate::pcs_commit::compact::CompactSource>>,
    lanes: &[DeviceLane],
    descriptors: Vec<DeviceCommitDescriptor>,
) -> Result<GpuMerkleStacked<KoalaBear>, &'static str> {
    use rayon::prelude::*;
    assert_eq!(sources.len(), lanes.len());
    assert_eq!(descriptors.len(), lanes.len());
    let bits = lanes.len().ilog2();
    let results = sources
        .into_par_iter()
        .zip(lanes.par_iter())
        .zip(descriptors.into_par_iter())
        .enumerate()
        .map(|(rank, ((source, lane), mut descriptor))| {
            lane.group.submit(lane.rank, || {
                descriptor.branch = cuda_kernels::ntt_mle::NttBranch::new(bits, rank as u32);
                let mut data = commit_device_batch(
                    source,
                    descriptor,
                    lane.session().consumer_stream().clone(),
                    lane.session().pool(),
                )?;
                data.lane = Some(lane.clone());
                Ok(data)
            })
        })
        .collect::<Vec<_>>();
    // All submitters join before the first error is propagated.
    let trees = results.into_iter().collect::<Result<Vec<_>, _>>()?;
    let lane = &lanes[0];
    lane.group.submit(lane.rank, || {
        GpuMerkleStacked::join(trees, lane.session().consumer_stream(), lane.session().pool())
    })
}

impl GpuMerkleStacked<KoalaBear> {
    pub fn join(
        mut trees: Vec<Self>,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> Result<Self, &'static str> {
        assert!(!trees.is_empty() && trees.len().is_power_of_two());
        let roots = trees.iter().map(Self::root).collect::<Vec<_>>();
        let mut leader = trees.remove(0);
        if roots.len() > 1 {
            leader.upper = Some(MerkleTree::from_subtree_roots(&roots, stream, pool)?);
        }
        leader.helpers = trees;
        Ok(leader)
    }

    /// Complete rows and bottom-to-top paths in caller order, including
    /// duplicates and mixed-height projections. Only roots/path words cross
    /// devices; original and encoded columns stay with their row owner.
    pub fn open_rows(
        &self,
        queries: &[usize],
        query_log: usize,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> Result<Vec<(Vec<Vec<KoalaBear>>, Vec<[u32; 8]>)>, &'static str> {
        use rayon::prelude::*;
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        let local_log = self.merkle.max_log_n;
        let global_log = self.global_log_n();
        assert!(query_log >= global_log);
        assert!(
            queries.iter().all(|q| *q < (1usize << query_log)),
            "query exceeds owned commitment domain"
        );
        let projected = queries.iter().map(|q| q >> (query_log - global_log)).collect::<Vec<_>>();
        let members = std::iter::once(self).chain(self.helpers.iter()).collect::<Vec<_>>();
        let jobs = members
            .par_iter()
            .enumerate()
            .map(|(rank, member)| {
                let slots = projected
                    .iter()
                    .enumerate()
                    .filter(|(_, q)| **q >> local_log == rank)
                    .map(|(i, _)| i)
                    .collect::<Vec<_>>();
                if slots.is_empty() {
                    return Ok(Vec::new());
                }
                let work = |stream: &Arc<CudaStream>, pool: &CudaMemPool| {
                    let absolute = slots.iter().map(|&i| projected[i]).collect::<Vec<_>>();
                    let local = absolute
                        .iter()
                        .map(|q| (q & ((1usize << local_log) - 1)) as u32)
                        .collect::<Vec<_>>();
                    let paths = cuda_kernels::ops::iopp::get_merkle_paths(
                        &[&member.merkle],
                        local_log as u32,
                        &local,
                        stream,
                        pool,
                    )
                    .map_err(|_| "cuda merkle paths")?;
                    let rows = if let Some(source) = &member.stacked {
                        source
                            .query_rows(&absolute, stream, pool)?
                            .into_iter()
                            .map(|r| vec![r])
                            .collect::<Vec<_>>()
                    } else if let Some(source) = &member.compact {
                        source.query_rows(&absolute, stream, pool)?
                    } else {
                        cuda_kernels::ops::iopp::get_leaves_value(
                            &[&member.merkle],
                            local_log as u32,
                            &local,
                            stream,
                            pool,
                        )
                        .map_err(|_| "cuda merkle leaves")?
                        .into_iter()
                        .map(|mut b| b.remove(0))
                        .collect()
                    };
                    Ok(slots
                        .iter()
                        .enumerate()
                        .map(|(i, &slot)| (slot, (rows[i].clone(), paths[i][0].clone())))
                        .collect::<Vec<_>>())
                };
                if let Some(lane) = &member.lane {
                    lane.group.submit(lane.rank, || {
                        work(lane.session().consumer_stream(), lane.session().pool())
                    })
                } else {
                    let _device = cuda_kernels::cudart::resource::CudaDeviceScope::new(
                        stream.device().map_err(|_| "row stream device")? as usize,
                    )
                    .map_err(|_| "row submitter device")?;
                    work(stream, pool)
                }
            })
            .collect::<Vec<Result<Vec<_>, &'static str>>>();
        let mut result = vec![(Vec::new(), Vec::new()); queries.len()];
        for job in jobs {
            for (slot, value) in job? {
                result[slot] = value;
            }
        }
        if let Some(upper) = &self.upper {
            let ranks = projected.iter().map(|q| (q >> local_log) as u32).collect::<Vec<_>>();
            let paths = cuda_kernels::ops::iopp::get_merkle_paths(
                &[upper],
                upper.max_log_n as u32,
                &ranks,
                stream,
                pool,
            )?;
            for (value, path) in result.iter_mut().zip(paths) {
                value.1.extend_from_slice(&path[0]);
            }
        }
        Ok(result)
    }
}
