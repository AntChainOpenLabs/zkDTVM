//! Bounded numerical operations for the native grouped opening reduction.
use crate::{
    pcs_commit::compact::{CompactCommitData, CompactSource, EncodingBudget},
    pcs_config::{grind_blake3, BackendChallenge as E, BackendVal as F},
    pcs_open::{pcs_open_compact_cuda, CompactInput, CompactReplica, OriginalTree},
    row_eval::numerics::{AuxiliaryColumns, Terminal},
    staged_backend::{
        commit_permutation_batch, DeviceLane, GpuMerkleStacked, PermutationCommitDescriptor,
    },
};
use cuda_kernels::{
    blake3::Blake3Rows,
    cudart::{memory_pool::CudaMemPool, stream::CudaStream},
    matrix::MatrixStorage,
    ops::compact::CompactColumn,
};
use pcs::whir::{
    mlpcs::MlOpeningContext, paired::CompactGeometry, PairedBatchKind, PairedBatchLayout,
};
use prover_core::{
    engine::{
        backend::ReadyMainShape,
        hart_rows::NativePacking,
        working_set::{Lease, WorkingSet},
    },
    protocol::{
        blake3,
        hash::ByteDigest,
        staged::{PcsSchedule, ProtocolDriver},
        ByteHashStage, CompactProtocol,
    },
    ProofProtocol,
};
use std::{collections::BTreeMap, sync::Arc};

/// Original F roots keep their authenticated heap on host. Missing encoded
/// leaves are regenerated from the same compressed originals during PCS.
pub struct CudaOriginal {
    pub(crate) tree: GpuMerkleStacked<F>,
    // CompactDeviceSource is a strided view into the original allocation.
    _auxiliary: Option<AuxiliaryBacking>,
    pub(crate) prefetched: std::collections::BTreeMap<usize, crate::device::MainUpload>,
}

impl CudaOriginal {
    pub(crate) fn compact(&self) -> &CompactCommitData {
        self.tree.compact.as_ref().unwrap()
    }
    pub(crate) fn input(&self) -> CompactInput<'_> {
        CompactInput {
            tree: OriginalTree::Device(&self.tree.merkle),
            data: self.compact(),
            owner: (!self.tree.helpers.is_empty()).then_some(&self.tree),
        }
    }

    pub(crate) fn from_tree(tree: GpuMerkleStacked<F>) -> Self {
        Self { tree, _auxiliary: None, prefetched: Default::default() }
    }
}

struct AuxiliaryBacking {
    matrices: Vec<Arc<MatrixStorage<E>>>,
    _leases: Vec<Arc<Lease>>,
}

pub(crate) fn commit_auxiliary<T: ByteHashStage, const RECORD: bool>(
    config: &CompactProtocol<T, RECORD>,
    columns: &[&AuxiliaryColumns],
    native: Option<NativePacking>,
    d: &Terminal<'_>,
    budget: Option<EncodingBudget>,
    group: Option<(&[DeviceLane], &[&AuxiliaryColumns], Vec<EncodingBudget>)>,
) -> Result<(ByteDigest, CudaOriginal), &'static str> {
    let mut backing =
        AuxiliaryBacking { matrices: Vec::with_capacity(columns.len()), _leases: Vec::new() };
    for source in columns {
        backing.matrices.push(Arc::clone(&source.matrix));
        backing._leases.extend(source.host_backing.iter().cloned());
    }
    let descriptor = PermutationCommitDescriptor {
        log_blowup: config.pcs().config.fri.log_blowup,
        layout_policy: config.pcs_layout_policy(),
        encoding_budget: budget,
        native,
    };
    let source = columns.iter().map(|column| column.matrix.as_ref()).collect::<Vec<_>>();
    let replicas = group.map(|(lanes, columns, budgets)| {
        for column in columns {
            backing.matrices.push(Arc::clone(&column.matrix));
            backing._leases.extend(column.host_backing.iter().cloned());
        }
        let helper = columns
            .iter()
            .map(|column| CompactSource::extension_storage(&column.matrix))
            .collect::<Vec<_>>();
        (lanes, vec![helper], budgets)
    });
    let committed = commit_permutation_batch::<CompactProtocol<T, RECORD>>(
        &source,
        descriptor,
        replicas,
        d.stream.clone(),
        d.pool,
    )?;
    Ok((
        committed.commitment,
        CudaOriginal {
            tree: committed.data,
            _auxiliary: Some(backing),
            prefetched: Default::default(),
        },
    ))
}

pub(crate) struct ReadyEncoding {
    pub(crate) required: usize,
    pub(crate) tree: usize,
    algebra: usize,
    encoded: usize,
    encoded_p: usize,
}

impl ReadyEncoding {
    pub(crate) fn group_budget(&self, bytes: usize) -> EncodingBudget {
        let available = bytes
            .saturating_sub((self.required / 2).max(self.algebra) + self.tree / 2)
            .min(10 << 30);
        let workspace = (self.required / 2).max(512 << 20);
        EncodingBudget::prefer_p(
            available.min((self.encoded + self.encoded_p) / 2),
            workspace,
            self.encoded_p / 2,
        )
    }
}

pub(crate) enum OriginalStorage<'a> {
    DigestOnly,
    Parked,
    Early { workspace: usize },
    Ready(&'a ReadyEncoding),
}

fn compact_row_state(layout: &PairedBatchLayout, blowup: usize, whole_tile_limit: usize) -> usize {
    let dimensions = layout.source_dimensions();
    let source_element_bytes =
        if layout.kind() == PairedBatchKind::P { size_of::<E>() } else { size_of::<F>() };
    let mut layers = BTreeMap::<usize, (usize, usize, usize)>::new();
    for (pool, dims) in layout.pools().iter().zip(layout.physical_dimensions()) {
        let log = pool.physical_log_height + blowup;
        let (pools, width, input_column) = layers.entry(log).or_default();
        *pools += 1;
        *width += dims.width;
        for span in &pool.spans {
            *input_column = (*input_column).max(
                dimensions[span.source].height * layout.geometry().lanes() * source_element_bytes,
            );
        }
    }
    layers
        .into_iter()
        .map(|(log, (pools, width, input_column))| {
            let column = (size_of::<F>() << log) + input_column + size_of::<CompactColumn>();
            if pools == 1
                && Blake3Rows::single_tile_fast_path(width as u64)
                && width <= whole_tile_limit / column
            {
                0
            } else {
                Blake3Rows::storage_bytes(log, width as u64)
            }
        })
        .max()
        .unwrap_or(0)
}

pub(crate) fn ready_encoding<T: ByteHashStage, const RECORD: bool>(
    config: &CompactProtocol<T, RECORD>,
    shape: ReadyMainShape<'_>,
    bytes: usize,
    algebra: usize,
) -> Result<Option<ReadyEncoding>, &'static str> {
    type Suite<T, const R: bool> = CompactProtocol<T, R>;
    let layout = |kind, dims| {
        PairedBatchLayout::with_geometry(kind, dims, Suite::<T, RECORD>::compact_geometry())
            .map_err(|_| "ready Main Compact geometry")
    };
    let main = layout(PairedBatchKind::Main, shape.main)?;
    let prep = shape
        .prep
        .iter()
        .filter(|dims| !dims.is_empty())
        .map(|dims| layout(PairedBatchKind::Preprocessed, *dims))
        .collect::<Result<Vec<_>, _>>()?;
    let auxiliary = (!shape.auxiliary.is_empty())
        .then(|| layout(PairedBatchKind::P, shape.auxiliary))
        .transpose()?;
    let fri = &config.pcs().config.fri;
    let blowup = fri.log_blowup;
    let main_dims = main.physical_dimensions();
    let tree = 64 << (main_dims.iter().map(|d| d.height.ilog2()).max().unwrap() as usize + blowup);
    let encoded =
        main_dims.iter().map(|d| (size_of::<F>() * d.width * d.height) << blowup).sum::<usize>();
    let mut height = 0;
    let mut query = 0;
    let mut source_column = 0;
    for data in std::iter::once(&main).chain(&prep).chain(auxiliary.iter()) {
        for dims in data.physical_dimensions() {
            height = height.max(dims.height.ilog2() as usize);
            query = query.max(fri.num_queries * dims.width * size_of::<F>());
            source_column = source_column.max((dims.height * size_of::<F>()) << blowup);
        }
    }
    let mut committed = 0;
    let mut scalar = 0;
    let mut active = height;
    for group in pcs::whir::paired::compact_commit_schedule(height) {
        let leaf = size_of::<E>() << (active + blowup);
        active -= group.log_folding;
        let digests = 64 << (active + blowup);
        committed += leaf + digests;
        scalar = scalar.max(committed + leaf + (size_of::<E>() << (active + group.log_folding)));
    }
    let opening =
        (3 * (size_of::<E>() << height) + scalar).max(committed + query + 2 * source_column);
    let tile_limit = opening.min(bytes.saturating_sub(tree + algebra) / 8);
    let hash = compact_row_state(&main, blowup, tile_limit);
    let (auxiliary_tree, auxiliary_raw, auxiliary_hash) =
        auxiliary.as_ref().map_or((0, 0, 0), |layout| {
            let physical = layout.physical_dimensions();
            let tree = 64
                * physical[0].height.max(physical.iter().map(|d| d.height).max().unwrap())
                << blowup;
            let raw =
                shape.auxiliary.iter().map(|d| d.width * d.height * size_of::<F>()).sum::<usize>();
            let hash = compact_row_state(layout, blowup, tile_limit.saturating_sub(tree + raw));
            (tree, raw.min(bytes / 4), hash)
        });
    let required =
        (opening.max(auxiliary_hash + 2 * source_column) + auxiliary_tree + auxiliary_raw)
            .max(hash + 2 * source_column)
            .max(128 << 20);
    if required + tree > bytes {
        return Ok(None);
    }
    let encoded_p = auxiliary.as_ref().map_or(0, |layout| {
        layout
            .physical_dimensions()
            .iter()
            .map(|d| (size_of::<F>() * d.width * d.height) << blowup)
            .sum()
    });
    Ok(Some(ReadyEncoding { required, tree, algebra, encoded, encoded_p }))
}

pub(crate) fn commit_original_sources<T: ByteHashStage, const RECORD: bool>(
    config: &CompactProtocol<T, RECORD>,
    sources: Vec<CompactSource>,
    host: &Arc<WorkingSet>,
    device_workspace: usize,
    stream: &Arc<CudaStream>,
    companion: Option<&Arc<CudaStream>>,
    pool: &CudaMemPool,
    storage: OriginalStorage<'_>,
    native: Option<CompactGeometry>,
) -> Result<(ByteDigest, CudaOriginal), &'static str> {
    let dims = sources
        .iter()
        .map(CompactSource::dimensions)
        .map(|dims| {
            if let Some(geometry) = native {
                prover_core::engine::hart_rows::stride_dimensions(dims, 1, geometry)
            } else {
                dims
            }
        })
        .collect::<Vec<_>>();
    let layout = PairedBatchLayout::with_geometry(
        PairedBatchKind::Main,
        &dims,
        native.unwrap_or_else(<CompactProtocol<T, RECORD> as ProofProtocol>::compact_geometry),
    )
    .map_err(|_| "native CUDA interface layout")?;
    let blowup = config.pcs().config.fri.log_blowup;
    let height = layout.pools()[0].physical_log_height + blowup;
    let single_height = layout.pools().iter().all(|p| p.physical_log_height + blowup == height);
    let tree = 64usize << height;
    let tile_limit = device_workspace.saturating_sub(tree) / 8;
    let tile_limit = match storage {
        OriginalStorage::Ready(ready) => tile_limit.min(ready.required),
        OriginalStorage::Early { workspace } => tile_limit.saturating_sub(workspace),
        _ => tile_limit,
    };
    let row_state = compact_row_state(&layout, blowup, tile_limit);
    let keep = match storage {
        OriginalStorage::Parked => false,
        OriginalStorage::DigestOnly | OriginalStorage::Ready(_) => true,
        OriginalStorage::Early { workspace } => {
            let keep = tree + row_state + workspace <= device_workspace;
            if prover_core::diag_enabled() {
                tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_CUDA_EARLY_DIGEST heap_bytes={tree} next_workspace_bytes={workspace} available_bytes={device_workspace} resident={keep}");
            }
            keep
        }
    };
    let fold_bottom =
        !keep && single_height && height >= cuda_kernels::pcs_commit::COMPACT_PARK_BOTTOM_LAYERS;
    let tree = if fold_bottom {
        tree >> cuda_kernels::pcs_commit::COMPACT_PARK_BOTTOM_LAYERS
    } else {
        tree
    };
    let tile = device_workspace
        .checked_sub(tree + row_state)
        .ok_or("native CUDA Compact tree and hash state exceed device budget")?;
    let mut compact = CompactCommitData::new(layout, sources, blowup, tile)?;
    if let OriginalStorage::Ready(ready) = storage {
        let optional = device_workspace
            .saturating_sub(ready.required.max(ready.algebra) + ready.tree)
            .min(ready.encoded);
        tracing::debug!(
            required = ready.required,
            algebra = ready.algebra,
            tree = ready.tree,
            optional,
            "CUDA ready Main capacity"
        );
        // Tile calculations already use the current pool headroom, including
        // still-live inputs, tree nodes and any complete retained encodings.
        compact.encoding_budget =
            Some(EncodingBudget::new(optional, ready.required, [ready.encoded, 0]));
    }
    let mut tree = compact.commit(stream, pool, fold_bottom)?;
    let root = blake3::bytes(tree.merkle_root).into();
    if !keep {
        tree.park_compact_digests(host, companion.unwrap_or(stream), pool)?;
    }
    stream.synchronize().map_err(|_| "native CUDA interface device retirement")?;
    Ok((root, CudaOriginal::from_tree(GpuMerkleStacked::local(tree, None, Some(compact)))))
}

pub fn open_paired<T: ByteHashStage, const RECORD: bool>(
    config: &CompactProtocol<T, RECORD>,
    driver: &mut ProtocolDriver<CompactProtocol<T, RECORD>>,
    inputs: &[CompactInput<'_>],
    replicas: &[CompactReplica],
    point: &[E],
    claims: &[Vec<Vec<E>>],
    context: &MlOpeningContext,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
) -> Result<prover_core::protocol::traits::OpeningProof<CompactProtocol<T, RECORD>>, &'static str> {
    let fri = &config.pcs().config.fri;
    let layout = PcsSchedule::paired(
        claims.iter().flatten().map(Vec::len).sum(),
        inputs[0].data.layout.geometry(),
        inputs
            .iter()
            .flat_map(|b| b.data.layout.pools().iter().map(|p| p.physical_log_height))
            .max()
            .unwrap_or(0),
        fri,
    );
    let mut tape = driver.pcs_rounds(layout, |c, bits| grind_blake3(c, bits, stream, pool));
    let proof = pcs_open_compact_cuda::<_>(
        inputs,
        replicas,
        context,
        point,
        claims,
        fri.grinding_bits_batching,
        fri.grinding_bits_folding,
        fri.grinding_bits_query,
        fri.log_blowup,
        fri.num_queries,
        stream,
        pool,
        &mut tape,
    )?;
    tape.complete();
    Ok(proof)
}
