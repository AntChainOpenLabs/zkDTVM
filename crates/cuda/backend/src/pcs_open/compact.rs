//! Native Paired opening over bounded original-source commitments. The canonical
//! driver owns all observations/challenges; scalar rounds and IOPP encoding share
//! the retained WHIR arithmetic owners.
use super::{
    open_whir::{
        build_pruned_batch_proof_from_paths, equality_polynomial, scalar_sumcheck_round,
        DeviceMultilinearPolynomial, ScalarScratch,
    },
    open_whir_stacked::{commit_scalar_group, fold_mirrors, ScalarMirror},
    Proof,
};
use crate::{
    pcs_commit::compact::CompactCommitData,
    pcs_config::{self, BackendChallenge, BackendVal},
};
use cuda_kernels::{
    cudart::{
        allocation::DeviceAllocation, binding::cudaMemsetAsync, error::cuda_check,
        memory_pool::CudaMemPool, stream::CudaStream,
    },
    ops::compact::{compact_accumulate_columns, compact_lift_anchors},
};
use p3_field::{AbstractExtensionField, AbstractField};
use pcs::whir::{
    mlpcs::MlOpeningContext,
    paired::{
        compact_commit_schedule, compact_folding_pow_bits, paired_weights, COMPACT_BATCH_EQ_BITS,
        CORE_TERMINAL_BITS,
    },
    sumcheck::SumcheckInstanceProof,
    whir_types::{WhirInputProof, WhirProof},
};
use prover_core::{protocol::staged::PcsRoundDriver, ProofProtocol};
use std::sync::Arc;

/// Each source/tree borrow is covered by its original staged lease or setup key.
pub struct CompactReplica {
    pub lane: crate::staged_backend::DeviceLane,
    pub sources: Vec<Vec<crate::pcs_commit::compact::CompactSource>>,
}

pub(crate) fn project(
    sources: &[&CompactCommitData],
    weights: &pcs::whir::paired::PairedWeights<BackendChallenge>,
    stream: &Arc<CudaStream>,
    allocator: &CudaMemPool,
) -> Result<DeviceAllocation<BackendChallenge>, &'static str> {
    let height = weights.point.len();
    let aggregate = DeviceAllocation::<BackendChallenge>::alloc_async_from_pool(
        1 << height,
        stream.clone(),
        allocator,
    )
    .map_err(|_| "compact aggregate allocation")?;
    unsafe {
        cuda_check(cudaMemsetAsync(
            aggregate.as_mut_ptr().cast(),
            0,
            aggregate.byte_len(),
            stream.as_raw(),
        ))
        .map_err(|_| "compact aggregate initialization")?;
    }
    // Occupied rows live at final-table anchors. Lift only new anchors before
    // adding the next height; the previous anchors remain live across blocks.
    let mut projected_height = None;
    for (&source_height, entries) in &weights.coefficients {
        if let Some(previous) = projected_height {
            unsafe {
                cuda_check(compact_lift_anchors(
                    aggregate.as_mut_ptr().cast(),
                    previous as u32,
                    source_height as u32,
                    height as u32,
                    stream.as_raw(),
                ))
                .map_err(|_| "compact aggregate anchor expansion")?;
            }
        }
        projected_height = Some(source_height);
        for ((batch, pool), q) in entries {
            if q.iter().all(|x| *x == BackendChallenge::zero()) {
                continue;
            }
            let data = sources[*batch];
            let e = weights.encodings[*batch].width(5);
            data.column_tiles(
                *pool,
                std::mem::size_of::<BackendChallenge>(),
                0,
                stream,
                allocator,
                |first, count, columns| {
                    let factors = (first..first + count)
                        .map(|c| {
                            if e == 1 {
                                q[c]
                            } else {
                                q[c / e]
                                    * BackendChallenge::from_base_fn(|k| {
                                        if k == c % e {
                                            BackendVal::one()
                                        } else {
                                            BackendVal::zero()
                                        }
                                    })
                            }
                        })
                        .collect::<Vec<_>>();
                    let factors = DeviceAllocation::from_host_staged(&factors, stream, allocator)
                        .map_err(|_| "compact aggregate weight upload")?;
                    unsafe {
                        cuda_check(compact_accumulate_columns(
                            columns.as_ptr(),
                            factors.as_ptr().cast(),
                            aggregate.as_mut_ptr().cast(),
                            source_height as u32,
                            height as u32,
                            count as u32,
                            stream.as_raw(),
                        ))
                        .map_err(|_| "compact aggregate accumulation")?;
                    }
                    Ok(())
                },
            )?;
        }
    }
    if let Some(previous) = projected_height.filter(|&h| h < height) {
        unsafe {
            cuda_check(compact_lift_anchors(
                aggregate.as_mut_ptr().cast(),
                previous as u32,
                height as u32,
                height as u32,
                stream.as_raw(),
            ))
            .map_err(|_| "compact aggregate final expansion")?;
        }
    }
    stream.synchronize().map_err(|_| "compact complete aggregate projection")?;
    Ok(aggregate)
}

pub struct CompactInput<'a> {
    pub tree: super::OriginalTree<'a, BackendVal>,
    pub data: &'a CompactCommitData,
    pub owner: Option<&'a crate::staged_backend::GpuMerkleStacked<BackendVal>>,
}

pub fn pcs_open_compact_cuda<S>(
    inputs: &[CompactInput<'_>],
    replicas: &[CompactReplica],
    context: &MlOpeningContext,
    original_point: &[BackendChallenge],
    original_claims: &[Vec<Vec<BackendChallenge>>],
    grinding_batching: usize,
    grinding_folding: usize,
    grinding_query: usize,
    log_blowup: usize,
    num_queries: usize,
    stream: &Arc<CudaStream>,
    allocator: &CudaMemPool,
    transcript: &mut PcsRoundDriver<'_, S>,
) -> Result<Proof, &'static str>
where
    S: ProofProtocol,
    prover_core::protocol::traits::Commitment<S>: From<prover_core::protocol::hash::ByteDigest>,
{
    for batch in original_claims {
        for source in batch {
            for value in source {
                transcript.observe_extension(&[*value]);
            }
        }
    }
    let grinding_batching_witness = transcript.grind(grinding_batching)?;
    let rho = (0..inputs[0].data.layout.geometry().prefix_bits())
        .map(|_| transcript.sample_challenge())
        .collect::<Vec<_>>();
    let batch_point =
        (0..COMPACT_BATCH_EQ_BITS).map(|_| transcript.sample_challenge()).collect::<Vec<_>>();
    let dimensions =
        inputs.iter().map(|input| input.data.layout.source_dimensions()).collect::<Vec<_>>();
    let weights = paired_weights::<BackendVal, BackendChallenge>(
        context,
        &dimensions,
        original_point,
        original_claims,
        &rho,
        &batch_point,
    )
    .map_err(|_| "invalid paired opening statement")?;
    let height = weights.point.len();
    let leader_lane = inputs.iter().filter_map(|input| input.owner).find_map(|o| o.lane.clone());
    let leader_sources = inputs.iter().map(|input| input.data).collect::<Vec<_>>();
    let (aggregate, mirrors) = rayon::join(
        || {
            if let Some(lane) = &leader_lane {
                lane.group
                    .submit(lane.rank, || project(&leader_sources, &weights, stream, allocator))
            } else {
                let _device = cuda_kernels::cudart::resource::CudaDeviceScope::new(
                    stream.device().map_err(|_| "compact leader device")? as usize,
                )
                .map_err(|_| "compact leader binding")?;
                project(&leader_sources, &weights, stream, allocator)
            }
        },
        || {
            use rayon::prelude::*;
            replicas
                .par_iter()
                .map(|replica| {
                    let lane = &replica.lane;
                    lane.group.submit(lane.rank, || {
                        let sources = replica
                            .sources
                            .iter()
                            .zip(inputs)
                            .map(|(source, input)| {
                                CompactCommitData::new(
                                    input.data.layout.clone(),
                                    source.clone(),
                                    log_blowup,
                                    usize::MAX,
                                )
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        let evals = project(
                            &sources.iter().collect::<Vec<_>>(),
                            &weights,
                            lane.session().consumer_stream(),
                            lane.session().pool(),
                        )?;
                        Ok(ScalarMirror { lane: lane.clone(), evals, variables: height })
                    })
                })
                .collect::<Vec<_>>()
        },
    );
    let aggregate = aggregate?;
    let mut mirrors = mirrors.into_iter().collect::<Result<Vec<_>, _>>()?;
    let _device = cuda_kernels::cudart::resource::CudaDeviceScope::new(
        stream.device().map_err(|_| "compact continuation device")? as usize,
    )
    .map_err(|_| "compact continuation binding")?;
    let point = DeviceAllocation::from_host_staged(&weights.point, stream, allocator)
        .map_err(|_| "compact point upload")?;
    let eq = equality_polynomial(height, &point, stream, allocator)?;
    let mut polynomials = [DeviceMultilinearPolynomial::new(aggregate, height), eq];
    let scalar_scratch = ScalarScratch::new((1usize << height) / 2, stream, allocator)?;
    let mut claim = weights.claims.values().copied().sum();
    let schedule = compact_commit_schedule(height);
    let mut trees = Vec::with_capacity(schedule.len());
    let mut iopp_oracles = Vec::with_capacity(schedule.len());
    let mut polys = Vec::with_capacity(height);
    let mut compact_folding_witnesses =
        Vec::with_capacity(2 * (height - height.min(CORE_TERMINAL_BITS)));
    for group in &schedule {
        // Keep the complete encoded scalar group rows. They own the query
        // source; later F folds can retire their original generation normally.
        let tree = commit_scalar_group(
            &polynomials[0].evals,
            polynomials[0].num_vars,
            &mirrors,
            leader_lane.as_ref(),
            log_blowup,
            group.log_folding,
            stream,
            allocator,
        )?;
        transcript.observe_root(pcs_config::commitment(tree.root()).into());
        iopp_oracles.push(pcs_config::commitment(tree.root()));
        trees.push(tree);
        for offset in 0..group.log_folding {
            let (poly, challenge) = scalar_sumcheck_round(
                &mut polynomials,
                &mut claim,
                transcript,
                |tape| {
                    let bits =
                        compact_folding_pow_bits(grinding_folding, group.start_round - offset);
                    if bits != 0 {
                        compact_folding_witnesses.extend(tape.grind(bits)?);
                    }
                    Ok(())
                },
                stream,
                allocator,
                &scalar_scratch,
            )?;
            fold_mirrors(&mut mirrors, challenge)?;
            polys.push(poly);
        }
    }
    let final_poly =
        polynomials[0].evals.to_host_vec_on(stream).map_err(|_| "compact terminal download")?;
    drop(mirrors);
    transcript.observe_extension(&final_poly);
    for _ in 0..height.min(CORE_TERMINAL_BITS) {
        let (poly, _) = scalar_sumcheck_round(
            &mut polynomials,
            &mut claim,
            transcript,
            |_| Ok(()),
            stream,
            allocator,
            &scalar_scratch,
        )?;
        polys.push(poly);
    }
    let grinding_query_witness = transcript.grind(grinding_query)?;
    let queries = transcript.sample_queries(num_queries, height + log_blowup);
    let mut input_proofs = Vec::with_capacity(inputs.len());
    let mut input_rows = Vec::with_capacity(inputs.len());
    let mut input_slots = Vec::with_capacity(inputs.len());
    for input in inputs {
        let (rows, proof, slots) = super::open_original(
            input.tree,
            input.owner,
            &queries,
            height + log_blowup,
            stream,
            allocator,
            |tree, unique, paths| {
                let bottom = tree.omitted_bottom_layers();
                if bottom == 0 {
                    input.data.query_rows(unique, stream, allocator)
                } else {
                    input.data.query_parked(unique, bottom, paths, stream, allocator)
                }
            },
        )?;
        input_proofs.push(proof);
        input_rows.push(rows);
        input_slots.push(slots);
    }
    let query_openings = WhirInputProof {
        pruned: Some(pcs::whir::whir_types::PrunedQueryOpenings {
            round_pruned: input_proofs,
            round_opened_values: input_rows,
            query_to_unique_slot: input_slots,
        }),
    };
    let mut group_proofs = Vec::with_capacity(trees.len());
    let mut group_rows = Vec::with_capacity(trees.len());
    let mut group_slots = Vec::with_capacity(trees.len());
    if !trees.is_empty() {
        let mut consumed = 0;
        for (group, geometry) in schedule.iter().enumerate() {
            consumed += geometry.log_folding;
            let indices = queries.iter().map(|q| q >> consumed).collect::<Vec<_>>();
            let (unique, slots) = pcs::whir::whir_helpers::unique_query_slots(&indices);
            let query_log = height + log_blowup - consumed;
            let openings = trees[group].open_rows(&unique, query_log, stream, allocator)?;
            let (rows, paths): (Vec<_>, Vec<_>) = openings.into_iter().unzip();
            group_proofs.push(build_pruned_batch_proof_from_paths(&unique, &paths));
            let complete_rows = rows
                .into_iter()
                .map(|row| {
                    row.into_iter()
                        .map(|matrix| {
                            matrix.chunks_exact(5).map(BackendChallenge::from_base_slice).collect()
                        })
                        .collect()
                })
                .collect();
            group_rows.push(complete_rows);
            group_slots.push(slots);
        }
    }
    Ok(WhirProof {
        stack_log_height: None,
        stacking_reduction: None,
        sumcheck_transcript: SumcheckInstanceProof::new(polys),
        iopp_oracles,
        ood_values: Vec::new(),
        round_iopp: None,
        query_openings,
        grinding_batching_witness,
        compact_folding_witnesses,
        grinding_query_witness,
        final_poly,
        iopp_pruned: Some(pcs_config::assemble_pruned_iopp(group_proofs, group_rows, group_slots)),
    })
}
