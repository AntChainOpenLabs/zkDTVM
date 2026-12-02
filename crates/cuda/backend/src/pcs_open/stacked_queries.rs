//! Canonical query paths for stacked committed inputs and IOPP rounds.

use std::sync::Arc;

use crate::{pcs_config::BackendVal, staged_backend::GpuMerkleStacked};
use cuda_kernels::cudart::{memory_pool::CudaMemPool, stream::CudaStream};
use pcs::whir::whir_types::WhirInputProof;
use prover_core::{Challenge, Val};

use super::open_whir_stacked::{stack_opened_values, GpuMerkleStackedRef};

pub(super) fn open_stacked_inputs(
    prover_data_batch: &[GpuMerkleStackedRef<'_, BackendVal>],
    query_points: &[usize],
    stack_log_height: usize,
    log_blowup: usize,
    stream: &Arc<CudaStream>,
    mem_pool: &CudaMemPool,
) -> Result<WhirInputProof<BackendVal, prover_core::protocol::SealValMmcs>, &'static str> {
    let mut pruned = pcs::whir::whir_types::PrunedQueryOpenings {
        round_pruned: Vec::with_capacity(prover_data_batch.len()),
        round_opened_values: Vec::with_capacity(prover_data_batch.len()),
        query_to_unique_slot: Vec::with_capacity(prover_data_batch.len()),
    };
    for pd in prover_data_batch {
        let (mut rows, proof, slots) = super::open_original(
            pd.tree,
            pd.owner,
            query_points,
            stack_log_height + log_blowup,
            stream,
            mem_pool,
            |tree, unique, _| {
                if let Some(source) = pd.source.filter(|_| !tree.has_leaf_matrices()) {
                    return Ok(source
                        .query_rows(unique, stream, mem_pool)?
                        .into_iter()
                        .map(|row| vec![row])
                        .collect());
                }
                Ok(cuda_kernels::ops::iopp::get_leaves_value(
                    &[tree],
                    tree.max_log_n as u32,
                    &unique.iter().map(|&p| p as u32).collect::<Vec<_>>(),
                    stream,
                    mem_pool,
                )?
                .into_iter()
                .map(|mut row| row.remove(0))
                .collect())
            },
        )?;
        for row in &mut rows {
            if row.len() > 1 {
                *row = vec![stack_opened_values::<BackendVal>(row, pd.layout)];
            }
        }
        pruned.round_pruned.push(proof);
        pruned.round_opened_values.push(rows);
        pruned.query_to_unique_slot.push(slots);
    }
    Ok(WhirInputProof { pruned: Some(pruned) })
}

pub(super) fn fold_opened_iopp_row_stacked<EF: p3_field::TwoAdicField>(
    row: &mut [EF],
    row_index: usize,
    log_row_height: usize,
    challenges: &[EF],
) -> EF {
    use p3_util::reverse_bits_len;
    debug_assert_eq!(row.len(), 1usize << challenges.len());
    for (round, &beta) in challenges.iter().enumerate() {
        let remaining = challenges.len() - round;
        let generator = EF::two_adic_generator(log_row_height + remaining);
        let row_factor = if log_row_height == 0 {
            EF::one()
        } else {
            generator.exp_u64(reverse_bits_len(row_index, log_row_height) as u64)
        };
        for i in 0..1 << (remaining - 1) {
            let exponent = reverse_bits_len(i, remaining - 1) << log_row_height;
            let x = row_factor * generator.exp_u64(exponent as u64);
            let slope = (row[2 * i + 1] - row[2 * i]) / (-x - x);
            row[i] = row[2 * i] - slope * x + slope * beta;
        }
    }
    row[0]
}

pub(super) fn open_iopp_rows_pruned_device(
    queries: &[usize],
    tree: &GpuMerkleStacked<Val>,
    log_folding: usize,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
) -> Result<(pcs::merkle::PrunedBatchProof<u32, 8>, Vec<Vec<Vec<Challenge>>>, Vec<u32>), &'static str>
{
    use p3_field::AbstractExtensionField;
    let indices = queries.iter().map(|q| q >> log_folding).collect::<Vec<_>>();
    let (unique, slots) = pcs::whir::whir_helpers::unique_query_slots(&indices);
    let rows = tree.open_rows(&unique, tree.global_log_n(), stream, pool)?;
    let (rows, paths): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
    let proof = super::open_whir::build_pruned_batch_proof_from_paths(&unique, &paths);
    let values = rows
        .into_iter()
        .map(|matrices| {
            matrices
                .into_iter()
                .map(|row| {
                    debug_assert_eq!(row.len(), crate::EXT_DEGREE << log_folding);
                    row.chunks_exact(crate::EXT_DEGREE).map(Challenge::from_base_slice).collect()
                })
                .collect()
        })
        .collect();
    Ok((proof, values, slots))
}
