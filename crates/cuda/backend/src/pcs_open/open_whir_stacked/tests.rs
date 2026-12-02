#[test]
fn gpu_functional_full_y_and_late_k_pass_cpu_verifier_and_mutations() {
    compare_functional(true);
}

fn compare_functional(mutations: bool) {
    use super::*;

    use crate::{
        pcs_commit::compact::CompactSource,
        pcs_config::grind_seal_blake3,
        pcs_open::{OriginalTree, PreparedQuery},
        staged_backend::{commit_device_batch, DeviceCommitDescriptor, DeviceCommitMode},
    };
    use p3_field::AbstractField;
    use p3_matrix::{
        compressed::{CompressedMatrix, PaddingRow},
        dense::RowMajorMatrix,
        Matrix,
    };
    use pcs::whir::mlpcs::{MlCommitOptions, MlPCS};
    use prover_core::{
        protocol::{
            protocol_config,
            staged::{PcsSchedule, ProtocolDriver},
            ConfigClass, SealSuite as S,
        },
        ProofProtocol,
    };
    type F = BackendVal;
    type E = BackendChallenge;
    let ext = |n| E::from_base_fn(|k| F::from_canonical_usize(n + 13 * k));
    let stream = Arc::new(CudaStream::new().unwrap());
    let pool = CudaMemPool::create_perf().unwrap();
    let config = S::default();
    let stage = protocol_config().stage(ConfigClass::Seal);
    let stacking = stage.stacking.as_ref().unwrap();
    let stack_log_height = 11;
    let matrices = (0..2)
        .map(|batch| {
            [(5usize, 7usize), (3, 4)]
                .into_iter()
                .enumerate()
                .map(|(j, (h, w))| {
                    Arc::new(CompressedMatrix::new(
                        RowMajorMatrix::new(
                            (0..((1 << h) - 2) * w)
                                .map(|i| F::from_canonical_usize(17 + i * 3 + batch * 31 + j * 7))
                                .collect(),
                            w,
                        ),
                        PaddingRow::General(
                            (0..w).map(|c| F::from_canonical_usize(71 + c)).collect(),
                        ),
                        1 << h,
                    ))
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let coefficients = matrices
        .iter()
        .enumerate()
        .map(|(b, m)| {
            m.iter()
                .map(|m| {
                    (0..m.width())
                        .map(|c| if b == 0 { E::zero() } else { ext(13 + c) })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let point = (0..5).map(|i| ext(19 + i)).collect::<Vec<_>>();
    let target = matrices
        .iter()
        .zip(&coefficients)
        .map(|(batch, a)| {
            batch
                .iter()
                .zip(a)
                .map(|(m, a)| {
                    (0..m.height())
                        .map(|r| {
                            point[..m.height().ilog2() as usize]
                                .iter()
                                .enumerate()
                                .map(|(j, &x)| {
                                    if r >> (m.height().ilog2() as usize - 1 - j) & 1 == 1 {
                                        x
                                    } else {
                                        E::one() - x
                                    }
                                })
                                .product::<E>()
                                * a.iter().enumerate().map(|(c, &a)| a * m.get(r, c)).sum::<E>()
                        })
                        .sum::<E>()
                })
                .sum::<E>()
        })
        .sum::<E>();
    let mut roots = Vec::new();
    let mut cpu_data = Vec::new();
    let mut main = None;
    for (batch_index, batch) in matrices.iter().enumerate() {
        let (root, data) = config.pcs().commit_with_options(
            batch.iter().map(Arc::as_ref).collect(),
            MlCommitOptions::stacking_log_height(stack_log_height),
        );
        roots.push(root);
        cpu_data.push(data);
        if batch_index == 0 {
            continue;
        }
        let source = batch.iter().cloned().map(CompactSource::Compressed).collect();
        main = Some(
            commit_device_batch(
                source,
                DeviceCommitDescriptor {
                    branch: cuda_kernels::ntt_mle::NttBranch::FULL,
                    log_blowup: stage.log_blowup,
                    mode: DeviceCommitMode::Stacked {
                        log_height: stack_log_height,
                        column_alignment: prover_core::protocol::SEAL_COLUMN_ALIGNMENT,
                        budget: Some(crate::staged_backend::StackedBudget {
                            encoding_bytes: 3
                                * ((1 << stack_log_height)
                                    + (1 << (stack_log_height + stage.log_blowup)))
                                * 4,
                            retain_base: false,
                        }),
                    },
                },
                stream.clone(),
                &pool,
            )
            .unwrap(),
        );
    }
    let dimensions = matrices
        .iter()
        .map(|b| b.iter().map(|m| m.dimensions()).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let prep_layout = cpu_data[0].stacked_layout().unwrap();
    let mut prep_source = crate::staged_backend::StackedMatrix::from_originals(
        matrices[0].iter().cloned().map(CompactSource::Compressed).collect(),
        stack_log_height,
        prover_core::protocol::SEAL_COLUMN_ALIGNMENT,
        stage.log_blowup,
    )
    .unwrap();
    prep_source.column_batch = 3;
    let main = main.unwrap();
    let batches = vec![
        GpuMerkleStackedRef {
            tree: OriginalTree::Prepared(PreparedQuery::new(
                config.pcs().input_mmcs(),
                cpu_data[0].resident_data().unwrap(),
            )),
            owner: None,
            source: Some(&prep_source),
            layout: prep_layout,
        },
        (&main).into(),
    ];
    let width = batches.iter().map(|batch| batch.layout.width).sum();
    let mut driver = ProtocolDriver::new(&config);
    let round_schedule =
        config.pcs().whir_round_schedule(stack_log_height, stage.log_final_poly_len).unwrap();
    let schedule = PcsSchedule::stacked(
        width,
        stack_log_height,
        &round_schedule,
        stage.grinding_bits_batching,
        stage.grinding_bits_folding,
        stage.grinding_bits_query,
        stacking.round_query_counts,
        stacking.ood_samples,
    );
    let proof = {
        let mut t = driver.pcs_rounds(schedule, |c, b| grind_seal_blake3(c, b, &stream, &pool));
        let p = pcs_open_functional_cuda::<S>(
            batches,
            &point,
            &coefficients,
            &[],
            target,
            WhirOpenParams {
                stack_log_height,
                grinding_bits_batching: stage.grinding_bits_batching,
                grinding_bits_query: stage.grinding_bits_query,
                grinding_bits_folding: stage.grinding_bits_folding,
                log_blowup: stage.log_blowup,
                round_query_counts: stacking.round_query_counts,
                round_ood_samples: stacking.ood_samples,
                round_schedule: &round_schedule,
            },
            16 << 20,
            Some(&WorkingSet::new(1 << 30)),
            &stream,
            &pool,
            &mut t,
        )
        .unwrap();
        t.complete();
        p
    };
    config
        .pcs()
        .verify_functional(
            roots.clone(),
            &dimensions,
            &point,
            &coefficients,
            target,
            &proof,
            &mut config.challenger(),
        )
        .unwrap();
    let cpu = config
        .pcs()
        .open_functional(
            matrices,
            cpu_data,
            &point,
            &coefficients,
            target,
            &mut config.challenger(),
        )
        .unwrap();
    assert_eq!(
        proof.stacking_reduction.as_ref().unwrap().physical_evaluations,
        cpu.stacking_reduction.as_ref().unwrap().physical_evaluations
    );
    let rounds = |proof: &StackingReductionProof<E>| {
        proof.sumcheck.uni_polys.iter().map(|poly| poly.coeffs.clone()).collect::<Vec<_>>()
    };
    assert_eq!(
        rounds(proof.stacking_reduction.as_ref().unwrap()),
        rounds(cpu.stacking_reduction.as_ref().unwrap()),
    );
    if !mutations {
        return;
    }
    let mut bad = proof.clone();
    bad.stacking_reduction.as_mut().unwrap().physical_evaluations[0] += E::one();
    assert!(config
        .pcs()
        .verify_functional(
            roots.clone(),
            &dimensions,
            &point,
            &coefficients,
            target,
            &bad,
            &mut config.challenger()
        )
        .is_err());
    let mut bad_point = point.clone();
    bad_point[0] += E::one();
    assert!(config
        .pcs()
        .verify_functional(
            roots,
            &dimensions,
            &bad_point,
            &coefficients,
            target,
            &proof,
            &mut config.challenger()
        )
        .is_err());
}

use p3_field::{extension::QuinticTrinomialExtensionField, AbstractExtensionField, AbstractField};
use pcs::{
    utils::eqpoly::EqPolynomial,
    whir::whir_helpers::{StackedBatchLayout, StackedSource},
};
use prover_core::KoalaBear;

#[test]
fn ext5_words_preserve_raw_montgomery_representation() {
    use p3_field::{AbstractExtensionField, AbstractField};
    let value = crate::pcs_config::BackendChallenge::from_base_slice(
        &[0, 1, 2, 3, 4].map(crate::pcs_config::BackendVal::from_canonical_u32),
    );
    assert_eq!(
        super::challenge_to_u32s(&value),
        [0, 0x01ff_fffe, 0x03ff_fffc, 0x05ff_fffa, 0x07ff_fff8]
    );
}

use super::{
    challenge_to_u32s, hybrid_batch_plan, merge_sources_for_q_device, FactorizedBatchPlan,
};

type EF = QuinticTrinomialExtensionField<KoalaBear>;

use std::collections::{BTreeMap, BTreeSet};

fn factor_keys(plan: &FactorizedBatchPlan) -> impl Iterator<Item = (usize, usize)> + '_ {
    plan.groups.iter().map(|group| (group.selector_bits as usize, group.slot as usize))
}

// Direct reference prefix scan; intentionally independent of the counter sweep.
fn reference_hybrid_geometry(layout: &StackedBatchLayout) -> super::HybridBatchGeometry {
    let mut grouped: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    for (source_idx, source) in layout.sources.iter().enumerate() {
        grouped.entry((source.selector_bits, source.slot)).or_default().push(source_idx);
    }
    let mut ranked = grouped.iter().map(|(&key, sources)| (key, sources.len())).collect::<Vec<_>>();
    ranked.sort_unstable_by(|(left_key, left_count), (right_key, right_count)| {
        right_count.cmp(left_count).then_with(|| left_key.cmp(right_key))
    });

    let mut selected = BTreeSet::new();
    let mut best_selected = BTreeSet::new();
    let mut best_width = layout.width;
    for selected_count in 1..=ranked.len() {
        selected.insert(ranked[selected_count - 1].0);
        let mut residual_columns = vec![false; layout.width];
        for source in &layout.sources {
            if !selected.contains(&(source.selector_bits, source.slot)) {
                residual_columns[source.stacked_col] = true;
            }
        }
        let residual_width = residual_columns.into_iter().filter(|used| *used).count();
        let candidate_width = selected_count + residual_width;
        if candidate_width < best_width {
            best_width = candidate_width;
            best_selected.clone_from(&selected);
        }
    }

    super::HybridBatchGeometry { grouped, selected: best_selected, width: best_width }
}

fn assert_same_hybrid_plan(layout: &StackedBatchLayout) {
    let new = super::hybrid_batch_geometry(layout);
    let old = reference_hybrid_geometry(layout);
    assert_eq!(new.selected, old.selected);
    assert_eq!(new.width, old.width);
    for cancel in [false, true] {
        let coeffs = (0..layout.sources.len())
            .map(|i| {
                if cancel && i % 3 == 2 {
                    EF::zero()
                } else {
                    EF::from_base_fn(|j| KoalaBear::from_canonical_usize(2 + i + 17 * j))
                }
            })
            .collect::<Vec<_>>();
        let mut coeffs = coeffs;
        if cancel && coeffs.len() > 1 {
            coeffs[1] = -coeffs[0];
        }
        let a = super::hybrid_batch_plan(layout, &coeffs);
        let b = super::bind_hybrid_batch_plan(layout, &coeffs, reference_hybrid_geometry(layout));
        assert_eq!(a.residual_layout, b.residual_layout);
        assert_eq!(a.residual_columns, b.residual_columns);
        assert_eq!(a.residual_source_indices, b.residual_source_indices);
        let describe = |p: &super::HybridBatchPlan| {
            p.factor.as_ref().map(|f| {
                (
                    factor_keys(f).collect::<Vec<_>>(),
                    f.groups
                        .iter()
                        .map(|g| (g.source_offset, g.source_count, g.selector_bits, g.slot))
                        .collect::<Vec<_>>(),
                    f.sources.iter().map(|s| (s.stacked_col, s.coeff)).collect::<Vec<_>>(),
                )
            })
        };
        assert_eq!(describe(&a), describe(&b));
        assert_eq!(
            super::functional_reduction_width(layout),
            a.factor.as_ref().map_or(0, |f| f.groups.len())
                + a.residual_layout.as_ref().map_or(0, |r| r.width)
        );
    }
}

#[test]
fn hybrid_geometry_preserves_ranked_prefix_and_order() {
    // Every 4-group/3-column graph, plus repeated edges and unused alignment columns.
    for mask in 0usize..1 << 12 {
        let sources = (0..12)
            .filter(|i| mask >> i & 1 != 0)
            .flat_map(|i| {
                let source = StackedSource {
                    matrix_idx: i / 3,
                    base_col: i,
                    stacked_col: i % 3,
                    selector_bits: 2,
                    slot: i / 3,
                };
                std::iter::repeat(source).take(if i % 4 == 0 { 2 } else { 1 })
            })
            .collect();
        assert_same_hybrid_plan(&StackedBatchLayout { log_height: 3, width: 5, sources });
    }
    let layout = StackedBatchLayout {
        log_height: 2,
        width: 1,
        sources: vec![
            StackedSource { matrix_idx: 0, base_col: 0, stacked_col: 0, selector_bits: 0, slot: 0 },
            StackedSource { matrix_idx: 0, base_col: 1, stacked_col: 0, selector_bits: 0, slot: 0 },
        ],
    };
    assert_same_hybrid_plan(&layout);
}

fn factor_at_row(opening: &[EF], row: usize, selector_bits: usize, slot: usize) -> EF {
    if selector_bits != 0 && row & ((1 << selector_bits) - 1) != slot {
        return EF::zero();
    }
    let prefix = row >> selector_bits;
    let prefix_len = opening.len() - selector_bits;
    if prefix_len == 0 {
        EF::one()
    } else {
        EqPolynomial::new(opening[..prefix_len].to_vec()).evals()[prefix]
    }
}

#[test]
fn mixed_factorized_and_residual_plan_is_exact() {
    let mut sources = (0..4)
        .map(|column| StackedSource {
            matrix_idx: 0,
            base_col: column,
            stacked_col: column,
            slot: 0,
            selector_bits: 0,
        })
        .collect::<Vec<_>>();
    sources.extend((0..4).map(|slot| StackedSource {
        matrix_idx: 1,
        base_col: slot,
        stacked_col: 4 + slot / 2,
        slot,
        selector_bits: 2,
    }));
    let layout = StackedBatchLayout { log_height: 3, width: 6, sources };
    let coeffs = (0..layout.sources.len())
        .map(|index| EF::from_base(KoalaBear::from_canonical_u32(index as u32 + 2)))
        .collect::<Vec<_>>();
    let plan = hybrid_batch_plan(&layout, &coeffs);
    let factor = plan.factor.as_ref().expect("wide group must factor");
    assert_eq!(factor_keys(factor).collect::<Vec<_>>(), vec![(0, 0)]);
    assert!(plan.residual_layout.is_some());
    assert_eq!(plan.residual_columns, vec![4, 5]);

    let opening = [3, 5, 7].map(|value| EF::from_base(KoalaBear::from_canonical_u32(value)));
    let height = 1usize << layout.log_height;
    let base_soa = (0..layout.width)
        .flat_map(|column| {
            (0..height).map(move |row| {
                EF::from_base(KoalaBear::from_canonical_u32(11 + (column * height + row) as u32))
            })
        })
        .collect::<Vec<_>>();

    for row in 0..height {
        let disabled = layout.sources.iter().zip(&coeffs).fold(EF::zero(), |sum, (s, c)| {
            sum + base_soa[s.stacked_col * height + row]
                * c.clone()
                * factor_at_row(&opening, row, s.selector_bits, s.slot)
        });
        let enabled_factor = factor_keys(factor).fold(EF::zero(), |sum, (bits, slot)| {
            let left = layout
                .sources
                .iter()
                .zip(&coeffs)
                .filter(|(source, _)| (source.selector_bits, source.slot) == (bits, slot))
                .fold(EF::zero(), |value, (source, coeff)| {
                    value + base_soa[source.stacked_col * height + row] * coeff.clone()
                });
            sum + left * factor_at_row(&opening, row, bits, slot)
        });
        let enabled_residual =
            plan.residual_source_indices.iter().fold(EF::zero(), |sum, &index| {
                let source = &layout.sources[index];
                sum + base_soa[source.stacked_col * height + row]
                    * coeffs[index]
                    * factor_at_row(&opening, row, source.selector_bits, source.slot)
            });
        assert_eq!(disabled, enabled_factor + enabled_residual, "row {row}");
    }
    // The ordinary full-resident consumer and bounded column ranges share
    // the builder, checked against the literal physical F/selector oracle.
    let stream = std::sync::Arc::new(cuda_kernels::cudart::stream::CudaStream::new().unwrap());
    let pool = cuda_kernels::cudart::memory_pool::CudaMemPool::create_perf().unwrap();
    let values: Vec<KoalaBear> = base_soa.iter().map(|x| x.as_base_slice()[0]).collect();
    let base = cuda_kernels::cudart::allocation::DeviceAllocation::from_host_slice(
        &values,
        Some(stream.clone()),
        Some(&pool),
    )
    .unwrap();
    let eq = super::StackedEqPrefix::build([&layout], &opening, &stream, &pool).unwrap();
    for batch in [layout.width, 3] {
        let (f, q) = super::build_factorized_pair_device(
            |consume| {
                for first in (0..layout.width).step_by(batch) {
                    consume(first, batch.min(layout.width - first), unsafe {
                        base.as_ptr().add(first * height)
                    })?;
                }
                Ok(())
            },
            factor,
            &eq,
            layout.log_height,
            &stream,
            &pool,
        )
        .unwrap();
        let f = f.to_host_vec_on(&stream).unwrap();
        let q = q.to_host_vec_on(&stream).unwrap();
        for row in 0..height {
            for (g, (bits, slot)) in factor_keys(factor).enumerate() {
                let expected = layout
                    .sources
                    .iter()
                    .zip(&coeffs)
                    .filter(|(s, _)| (s.selector_bits, s.slot) == (bits, slot))
                    .map(|(s, c)| base_soa[s.stacked_col * height + row] * *c)
                    .sum::<EF>();
                assert_eq!(f[row * factor.groups.len() + g], expected);
                assert_eq!(
                    q[row * factor.groups.len() + g],
                    factor_at_row(&opening, row, bits, slot)
                );
            }
        }
    }
}

#[test]
fn flattened_residual_q_has_one_writer_per_physical_slot() {
    let sources = (0..5)
        .map(|base_col| StackedSource {
            matrix_idx: 0,
            base_col,
            stacked_col: 0,
            slot: 0,
            selector_bits: 0,
        })
        .collect::<Vec<_>>();
    let layout = StackedBatchLayout { log_height: 1, width: 1, sources };
    let scale = EF::from_base(KoalaBear::from_canonical_u32(17));
    let coeffs =
        (0..5)
            .map(|limb| {
                scale
                    * EF::from_base_fn(|index| {
                        if index == limb {
                            KoalaBear::one()
                        } else {
                            KoalaBear::zero()
                        }
                    })
            })
            .collect::<Vec<_>>();

    let merged = merge_sources_for_q_device(&layout, &coeffs);
    assert_eq!(merged.len(), 1);
    assert_eq!(merged[0].stacked_col, 0);
    assert_eq!(merged[0].slot, 0);
    assert_eq!(merged[0].selector_bits, 0);
    assert_eq!(
        merged[0].coeff,
        challenge_to_u32s(&coeffs.iter().copied().fold(EF::zero(), |sum, coeff| sum + coeff))
    );
}

#[test]
fn flattened_limb_columns_remain_physically_distinct() {
    let sources = (0..5)
        .map(|limb| StackedSource {
            matrix_idx: 0,
            base_col: limb,
            stacked_col: limb,
            slot: 0,
            selector_bits: 0,
        })
        .collect::<Vec<_>>();
    let layout = StackedBatchLayout { log_height: 1, width: 5, sources };
    let scale = EF::from_base(KoalaBear::from_canonical_u32(17));
    let coeffs =
        (0..5)
            .map(|limb| {
                scale
                    * EF::from_base_fn(|index| {
                        if index == limb {
                            KoalaBear::one()
                        } else {
                            KoalaBear::zero()
                        }
                    })
            })
            .collect::<Vec<_>>();

    let merged = merge_sources_for_q_device(&layout, &coeffs);
    assert_eq!(merged.len(), 5);
    for (limb, source) in merged.iter().enumerate() {
        assert_eq!(source.stacked_col, limb as u32);
        assert_eq!(source.slot, 0);
        assert_eq!(source.selector_bits, 0);
        assert_eq!(source.coeff, challenge_to_u32s(&coeffs[limb]));
    }
}
