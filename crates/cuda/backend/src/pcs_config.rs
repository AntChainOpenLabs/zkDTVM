//! Digest representation and grinding at the CUDA PCS boundary.
//! Protocol schedules and transcript mutation remain with the caller.

use cuda_kernels::{
    blake3::DIGEST_ELEMS,
    cudart::{memory_pool::CudaMemPool, stream::CudaStream},
};
use p3_field::{AbstractField, PrimeField64};
use pcs::{
    merkle::PrunedBatchProof,
    whir::{
        transcript::{CanObserve, GrindingChallenger},
        whir_types::{PrunedIoppOpenings, WhirPrunedIoppRound, WhirRoundPrunedQueryProof},
    },
};
use prover_core::protocol::{blake3::Purpose, hash::ByteDigest, SealChallengeMmcs};
use std::sync::Arc;

pub type BackendVal = cuda_kernels::KoalaBear;
pub type BackendChallenge = p3_field::extension::QuinticTrinomialExtensionField<BackendVal>;

pub(crate) fn commitment(root: [u32; DIGEST_ELEMS]) -> ByteDigest {
    blake_digest_bytes(root).into()
}

pub(crate) fn decode_input_path(
    path: PrunedBatchProof<u32, DIGEST_ELEMS>,
) -> PrunedBatchProof<u8, 32> {
    map_pruned(path, blake_digest_bytes)
}

pub(crate) fn assemble_pruned_iopp(
    round_pruned_proofs: Vec<PrunedBatchProof<u32, DIGEST_ELEMS>>,
    round_opened_values: Vec<Vec<Vec<Vec<BackendChallenge>>>>,
    query_to_unique_slot: Vec<Vec<u32>>,
) -> PrunedIoppOpenings<BackendChallenge, SealChallengeMmcs> {
    PrunedIoppOpenings {
        round_pruned_proofs: round_pruned_proofs.into_iter().map(decode_input_path).collect(),
        round_opened_values,
        query_to_unique_slot,
    }
}

pub(crate) fn assemble_round_pruned_iopp(
    rounds: Vec<(PrunedBatchProof<u32, DIGEST_ELEMS>, Vec<Vec<Vec<BackendChallenge>>>, Vec<u32>)>,
) -> WhirRoundPrunedQueryProof<BackendChallenge, SealChallengeMmcs> {
    WhirRoundPrunedQueryProof {
        rounds: rounds
            .into_iter()
            .map(|(proof, opened_rows, query_to_unique_slot)| WhirPrunedIoppRound {
                pruned_proof: decode_input_path(proof),
                opened_rows,
                query_to_unique_slot,
            })
            .collect(),
    }
}

fn map_pruned<T, const N: usize>(
    proof: PrunedBatchProof<u32, DIGEST_ELEMS>,
    decode: impl Fn([u32; DIGEST_ELEMS]) -> [T; N],
) -> PrunedBatchProof<T, N> {
    PrunedBatchProof {
        sorted_indices: proof.sorted_indices,
        siblings: proof.siblings.into_iter().map(decode).collect(),
        layer_widths: proof.layer_widths,
    }
}

fn blake_digest_bytes(words: [u32; DIGEST_ELEMS]) -> [u8; 32] {
    prover_core::protocol::blake3::bytes(words)
}

pub fn grind_blake3<const RECORD: bool>(
    challenger: &prover_core::protocol::transcript::BlakeChallenger<RECORD>,
    bits: usize,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
) -> Result<[BackendVal; 2], &'static str> {
    for nonce in 0..BackendVal::ORDER_U64 {
        let nonce = BackendVal::from_canonical_u64(nonce);
        let mut trial = challenger.clone();
        trial.observe(nonce);
        if let Some(word) = cuda_kernels::blake3::grind(
            trial.grinding_input(),
            bits,
            BackendVal::ORDER_U64 as u32,
            Purpose::Transcript,
            stream,
            pool,
        )
        .map_err(|_| "BLAKE3 device grinding failed")?
        {
            let witness = BackendVal::from_canonical_u32(word);
            if !trial.check_witness(bits, witness) {
                return Err("BLAKE3 device supplied an invalid grinding witness");
            }
            return Ok([nonce, witness]);
        }
    }
    Err("GPU WHIR grinding exhausted the nonce domain")
}

pub fn grind_lookup_blake3<const RECORD: bool>(
    challenger: &prover_core::protocol::transcript::BlakeChallenger<RECORD>,
    bits: usize,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
) -> Result<BackendVal, &'static str> {
    let nonce = cuda_kernels::blake3::grind(
        challenger.grinding_input(),
        bits,
        BackendVal::ORDER_U64 as u32,
        Purpose::Transcript,
        stream,
        pool,
    )
    .map_err(|_| "lookup device grinding")?
    .ok_or("lookup grinding exhausted canonical nonces")?;
    Ok(BackendVal::from_canonical_u32(nonce))
}

pub fn grind_lookup_seal_blake3(
    challenger: &prover_core::protocol::SealChallenger,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
) -> Result<BackendVal, &'static str> {
    let witness = cuda_kernels::blake3::grind(
        challenger.forward_input(),
        prover_core::schema::range::LOCAL_LOOKUP_POW_BITS,
        BackendVal::ORDER_U64 as u32,
        Purpose::Transcript,
        stream,
        pool,
    )
    .map_err(|_| "Seal lookup device grinding")?
    .ok_or("Seal lookup grinding exhausted canonical nonces")?;
    Ok(BackendVal::from_canonical_u32(witness))
}

pub fn grind_seal_blake3(
    challenger: &prover_core::protocol::SealChallenger,
    grinding_bits: usize,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
) -> Result<[BackendVal; 2], &'static str> {
    for nonce in 0..BackendVal::ORDER_U64 {
        let nonce = BackendVal::from_canonical_u64(nonce);
        let mut trial = challenger.clone();
        trial.observe(nonce);
        if let Some(word) = cuda_kernels::blake3::grind(
            trial.forward_input(),
            grinding_bits,
            BackendVal::ORDER_U64 as u32,
            Purpose::Transcript,
            stream,
            pool,
        )
        .map_err(|_| "Seal BLAKE3 device grinding failed")?
        {
            let witness = BackendVal::from_canonical_u32(word);
            if !trial.check_witness(grinding_bits, witness) {
                return Err("Seal BLAKE3 device supplied an invalid grinding witness");
            }
            return Ok([nonce, witness]);
        }
    }
    Err("GPU WHIR grinding exhausted the nonce domain")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_gpu_proof_verifies_native_mixed_and_terminal_only_statements() {
        use pcs::whir::paired::CompactGeometry as G;
        compare_compact(
            &[
                (G::CORE, 2, 3, true),
                (G::CORE, 8, 10, false),
                (G::APEX, 1, 1, true),
                (G::APEX, 8, 10, false),
            ],
            false,
        );
    }

    #[test]
    fn compact_reuses_prepared_queries_and_parked_tree() {
        compare_compact(&[(pcs::whir::paired::CompactGeometry::CORE, 8, 10, false)], true);
    }

    fn compare_compact(
        cases: &[(pcs::whir::paired::CompactGeometry, usize, usize, bool)],
        reuse_prepared: bool,
    ) {
        use crate::{
            pcs_commit::compact::{CompactCommitData, CompactDeviceSource, CompactSource},
            pcs_open::{pcs_open_compact_cuda, CompactInput, OriginalTree, PreparedQuery},
        };
        use cuda_kernels::{
            cudart::memory_pool::CudaMemPool, matrix::DeviceCompressedMatrixConcrete,
        };
        use p3_field::AbstractExtensionField;
        use p3_matrix::{
            compressed::{CompressedMatrix, PaddingRow},
            dense::RowMajorMatrix,
            Matrix,
        };
        use pcs::whir::{
            mlpcs::{MlCommitOptions, MlOpeningContext, MlPCS},
            PairedBatchKind, PairedBatchLayout,
        };
        use prover_core::{
            protocol::{
                staged::{PcsSchedule, ProtocolDriver},
                HartSuite,
            },
            ProofProtocol,
        };
        use std::sync::Arc;
        let stream = Arc::new(CudaStream::new().unwrap());
        let pool = CudaMemPool::create_perf().unwrap();
        let config = HartSuite::default();
        for &(geometry, max_h, prep_max_h, terminal_only) in cases {
            let host = prover_core::engine::working_set::WorkingSet::new(1 << 30);
            let point = (0..max_h)
                .map(|i| {
                    BackendChallenge::from_base_fn(|k| {
                        BackendVal::from_canonical_usize(7 + 13 * i + 17 * k)
                    })
                })
                .collect::<Vec<_>>();
            let mut sources = Vec::new();
            let mut cpu_roots = Vec::new();
            let mut data = Vec::new();
            let mut trees = Vec::new();
            let mut active = Vec::new();
            let mut claims: Vec<Vec<Vec<BackendChallenge>>> = Vec::new();
            let mut device = Vec::new();
            let mut layouts = Vec::new();
            let mut prepared = None;
            for (batch, kind) in
                [PairedBatchKind::Preprocessed, PairedBatchKind::Main, PairedBatchKind::P]
                    .into_iter()
                    .enumerate()
            {
                let e = if kind == PairedBatchKind::P { 5 } else { 1 };
                let heights = if kind == PairedBatchKind::Preprocessed {
                    vec![prep_max_h, max_h - 1]
                } else {
                    vec![max_h, max_h - 1, max_h]
                };
                let matrices = heights
                    .into_iter()
                    .enumerate()
                    .map(|(source, h)| {
                        let width = (3 + source * 5) * e;
                        let rows = (1 << h) - 1;
                        let values = (0..rows * width)
                            .map(|i| {
                                BackendVal::from_canonical_usize(
                                    29 + source * 1009 + batch * 10007 + i * 31,
                                )
                            })
                            .collect();
                        Arc::new(CompressedMatrix::new(
                            RowMajorMatrix::new(values, width),
                            PaddingRow::General(
                                (0..width)
                                    .map(|c| BackendVal::from_canonical_usize(71 + c * 19))
                                    .collect(),
                            ),
                            1 << h,
                        ))
                    })
                    .collect::<Vec<_>>();
                let indices = if kind == PairedBatchKind::Preprocessed {
                    vec![1]
                } else {
                    (0..matrices.len()).collect()
                };
                let values = indices
                    .iter()
                    .map(|&source| {
                        let m = &matrices[source];
                        let h = m.height().ilog2() as usize;
                        (0..m.width() / e)
                            .map(|column| {
                                (0..m.height())
                                    .map(|row| {
                                        let weight = (0..h)
                                            .map(|i| {
                                                if (row >> (h - 1 - i)) & 1 == 1 {
                                                    point[i]
                                                } else {
                                                    BackendChallenge::one() - point[i]
                                                }
                                            })
                                            .product::<BackendChallenge>();
                                        let value = if e == 1 {
                                            BackendChallenge::from_base(m.get(row, column))
                                        } else {
                                            BackendChallenge::from_base_fn(|k| {
                                                m.get(row, column * 5 + k)
                                            })
                                        };
                                        value * weight
                                    })
                                    .sum()
                            })
                            .collect()
                    })
                    .collect();
                let (root, host_commitment) = config.pcs().commit_with_options(
                    matrices.iter().map(|m| m.as_ref()).collect(),
                    MlCommitOptions::paired_with_geometry(kind, geometry),
                );
                let layout = PairedBatchLayout::with_geometry(
                    kind,
                    &matrices.iter().map(|m| m.dimensions()).collect::<Vec<_>>(),
                    geometry,
                )
                .unwrap();
                let refs = matrices
                    .iter()
                    .enumerate()
                    .map(|(i, m)| {
                        if reuse_prepared {
                            CompactSource::Compressed(Arc::clone(m))
                        } else if i == 0 {
                            CompactSource::Host(Arc::new(
                                cuda_kernels::matrix::HostMatrix::from_cpu(m),
                            ))
                        } else {
                            device.push(DeviceCompressedMatrixConcrete::from_host(
                                m,
                                stream.clone(),
                                &pool,
                            ));
                            CompactSource::Device(CompactDeviceSource::base(
                                device.last().unwrap().as_ref(),
                            ))
                        }
                    })
                    .collect();
                let committed = CompactCommitData::new(layout.clone(), refs, 2, 1).unwrap();
                let tree = if reuse_prepared && kind == PairedBatchKind::Preprocessed {
                    prepared = Some(host_commitment);
                    None
                } else {
                    let mut tree = committed.commit(&stream, &pool, false).unwrap();
                    assert_eq!(blake_digest_bytes(tree.merkle_root).as_slice(), root.as_ref());
                    if reuse_prepared {
                        tree.park_digests(&host, &stream).unwrap();
                    }
                    Some(tree)
                };
                cpu_roots.push(root);
                layouts.push(layout);
                active.push(indices);
                claims.push(values);
                sources.push(matrices);
                data.push(committed);
                trees.push(tree);
            }
            let context = MlOpeningContext { layouts: layouts.clone(), active_sources: active };
            let fri = &config.pcs().config.fri;
            let schedule = PcsSchedule::paired(
                claims.iter().flatten().map(Vec::len).sum(),
                geometry,
                layouts
                    .iter()
                    .flat_map(|l| l.pools().iter().map(|p| p.physical_log_height))
                    .max()
                    .unwrap_or(0),
                fri,
            );
            let mut driver = ProtocolDriver::new(&config);
            let proof = {
                let mut transcript =
                    driver.pcs_rounds(schedule, |c, bits| grind_blake3(c, bits, &stream, &pool));
                let inputs = trees
                    .iter()
                    .zip(&data)
                    .map(|(tree, data)| CompactInput {
                        tree: match tree {
                            Some(tree) => OriginalTree::Device(tree),
                            None => OriginalTree::Prepared(PreparedQuery::new(
                                config.pcs().input_mmcs(),
                                prepared.as_ref().unwrap().resident_data().unwrap(),
                            )),
                        },
                        data,
                        owner: None,
                    })
                    .collect::<Vec<_>>();
                let proof = pcs_open_compact_cuda::<HartSuite>(
                    &inputs,
                    &[],
                    &context,
                    &point,
                    &claims,
                    fri.grinding_bits_batching,
                    fri.grinding_bits_folding,
                    fri.grinding_bits_query,
                    fri.log_blowup,
                    fri.num_queries,
                    &stream,
                    &pool,
                    &mut transcript,
                )
                .unwrap();
                transcript.complete();
                proof
            };
            let dimensions = sources
                .iter()
                .map(|b| b.iter().map(|m| m.dimensions()).collect())
                .collect::<Vec<_>>();
            config
                .pcs()
                .verify(
                    cpu_roots.clone(),
                    &dimensions,
                    &point,
                    &claims,
                    &proof,
                    &context,
                    &mut config.challenger(),
                )
                .unwrap();
            if terminal_only {
                assert!(proof.iopp_oracles.is_empty());
            } else {
                assert!(proof.iopp_oracles.len() > 1);
            }
            if reuse_prepared {
                continue;
            }
            let mut bad_row = proof.clone();
            bad_row.query_openings.pruned.as_mut().unwrap().round_opened_values[1][0][0][0] +=
                BackendVal::one();
            assert!(config
                .pcs()
                .verify(
                    cpu_roots.clone(),
                    &dimensions,
                    &point,
                    &claims,
                    &bad_row,
                    &context,
                    &mut config.challenger()
                )
                .is_err());
            let mut bad_terminal = proof.clone();
            *bad_terminal.final_poly.last_mut().unwrap() += BackendChallenge::one();
            assert!(config
                .pcs()
                .verify(
                    cpu_roots,
                    &dimensions,
                    &point,
                    &claims,
                    &bad_terminal,
                    &context,
                    &mut config.challenger()
                )
                .is_err());
        }
    }
}
