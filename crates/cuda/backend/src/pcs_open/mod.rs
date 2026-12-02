//! Product-owned WHIR PCS GPU opening schedule.
//!
//! The schedule follows `WhirPcs::open`: batching and claims, equality polynomial,
//! sumcheck rounds, final polynomial, query PoW, and IOPP openings.

mod compact;
#[cfg(test)]
pub(crate) use compact::project;
mod open_whir;
pub use compact::{pcs_open_compact_cuda, CompactInput, CompactReplica};
#[cfg(test)]
pub(crate) use open_whir::commit_iopp_codeword;
mod open_whir_stacked;
mod stacked_queries;
pub use open_whir_stacked::{
    pcs_open_functional_cuda, FunctionalReplica, GpuMerkleStackedRef, OpeningError, WhirOpenParams,
};

use crate::pcs_config::{self, BackendChallenge, BackendVal};
use pcs::merkle::Mmcs;

type HostTree =
    pcs::merkle::FieldMerkleTree<BackendVal, u8, p3_matrix::dense::RowMajorMatrix<BackendVal>, 32>;

/// Query only the exact encoded leaves and digests already produced at setup.
/// The corresponding raw columns are borrowed independently for CUDA algebra.
#[derive(Clone, Copy)]
pub struct PreparedQuery<'a> {
    mmcs: &'a prover_core::protocol::ByteValMmcs,
    tree: &'a HostTree,
}

impl<'a> PreparedQuery<'a> {
    pub fn new(mmcs: &'a prover_core::protocol::ByteValMmcs, tree: &'a HostTree) -> Self {
        Self { mmcs, tree }
    }

    fn height(self) -> usize {
        use p3_matrix::Matrix;
        self.tree.leaves.iter().map(Matrix::height).max().unwrap().ilog2() as usize
    }

    fn open(
        self,
        indices: &[usize],
    ) -> (Vec<Vec<Vec<BackendVal>>>, pcs::merkle::PrunedBatchProof<u8, 32>) {
        self.mmcs.open_batch_pruned(indices, self.tree)
    }
}

#[derive(Clone, Copy)]
pub enum OriginalTree<'a, T: Sized + std::fmt::Debug + Clone + Send + Sync + Default + Copy> {
    Device(&'a cuda_kernels::pcs_commit::MerkleTree<T>),
    Prepared(PreparedQuery<'a>),
}
impl<T: Sized + std::fmt::Debug + Clone + Send + Sync + Default + Copy> OriginalTree<'_, T> {
    fn height(&self) -> usize {
        match self {
            Self::Device(tree) => tree.max_log_n,
            Self::Prepared(tree) => tree.height(),
        }
    }
}

type QueryRows = Vec<Vec<Vec<BackendVal>>>;
type QueryPath = pcs::merkle::PrunedBatchProof<u8, 32>;

/// Both original locations feed the same canonical pruned opening. Rows are
/// projected at the commitment's encoded height, independent of active sources.
fn open_original(
    tree: OriginalTree<'_, BackendVal>,
    owner: Option<&crate::staged_backend::GpuMerkleStacked<BackendVal>>,
    queries: &[usize],
    query_height: usize,
    stream: &std::sync::Arc<cuda_kernels::cudart::stream::CudaStream>,
    pool: &cuda_kernels::cudart::memory_pool::CudaMemPool,
    read_device_rows: impl FnOnce(
        &cuda_kernels::pcs_commit::MerkleTree<BackendVal>,
        &[usize],
        &mut [Vec<[u32; 8]>],
    ) -> Result<QueryRows, &'static str>,
) -> Result<(QueryRows, QueryPath, Vec<u32>), &'static str> {
    let height = owner.map_or_else(|| tree.height(), |owner| owner.global_log_n());
    let shift = query_height.checked_sub(height).ok_or("original query domain")?;
    let indices = queries.iter().map(|q| q >> shift).collect::<Vec<_>>();
    let (unique, slots) = pcs::whir::whir_helpers::unique_query_slots(&indices);
    let (rows, proof) = match tree {
        OriginalTree::Prepared(tree) => tree.open(&unique),
        OriginalTree::Device(tree) => {
            let (rows, paths): (_, Vec<_>) = if let Some(owner) = owner {
                owner.open_rows(&unique, height, stream, pool)?.into_iter().unzip()
            } else {
                let mut paths = cuda_kernels::ops::iopp::get_merkle_paths(
                    &[tree],
                    height as u32,
                    &unique.iter().map(|&q| q as u32).collect::<Vec<_>>(),
                    stream,
                    pool,
                )?
                .into_iter()
                .map(|mut p| p.remove(0))
                .collect::<Vec<_>>();
                (read_device_rows(tree, &unique, &mut paths)?, paths)
            };
            let proof = open_whir::build_pruned_batch_proof_from_paths(&unique, &paths);
            (rows, pcs_config::decode_input_path(proof))
        }
    };
    Ok((rows, proof, slots))
}

/// The WHIR proof assembled by the retained opening paths.
pub type Proof = pcs::whir::whir_types::WhirProof<
    BackendChallenge,
    prover_core::protocol::SealChallengeMmcs,
    BackendVal,
    pcs::whir::whir_types::WhirInputProof<BackendVal, prover_core::protocol::SealValMmcs>,
>;
