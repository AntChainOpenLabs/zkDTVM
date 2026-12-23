//! Compact child PCS material owned by the production recorder. Original AIR
//! sources remain distinct from the committed physical pools and their point.
use crate::{
    chips::transcript::merkle_path::compact::{compact_merkle_dag, CompactMerkleExtent},
    dsl::{
        error::WhirRecordError,
        system::{RecursionTranscriptEvent, RecursionTranscriptEventKind},
    },
    seal::config::{ChildOpeningProof, D_EF, EF, F},
};
use p3_field::{AbstractExtensionField, AbstractField, Field, PrimeField32, TwoAdicField};
use p3_matrix::Dimensions;
use p3_maybe_rayon::prelude::*;
use pcs::whir::{
    paired::CompactTranscriptLayout,
    transcript::{CanObserve, FieldChallenger},
    PairedBatchKind, PairedBatchLayout,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreBlockFold {
    pub level: usize,
    pub position: usize,
    pub left: EF,
    pub right: EF,
    pub value: EF,
    pub twiddle: F,
    pub challenge: EF,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreGroupedRow {
    pub group: usize,
    pub index: usize,
    pub row_height: usize,
    pub values: Vec<EF>,
    pub folds: Vec<CoreBlockFold>,
    pub leaf_demands: Vec<usize>,
    pub output_demand: usize,
}

impl CoreGroupedRow {
    pub fn new(
        group: usize,
        index: usize,
        row_height: usize,
        values: Vec<EF>,
        challenges: &[EF],
        queries: impl Iterator<Item = usize>,
    ) -> Self {
        assert!((1..=3).contains(&challenges.len()) && values.len() == 1 << challenges.len());
        let mut leaf_demands = vec![1; values.len()];
        let mut output_demand = 0;
        for position in queries {
            leaf_demands[position] += 1;
            output_demand += 1;
        }
        let folds = fold_block(&values, index, row_height, challenges);
        Self { group, index, row_height, values, folds, leaf_demands, output_demand }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreTerminalButterfly {
    pub left: EF,
    pub right: EF,
    pub left_out: EF,
    pub right_out: EF,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WhirTerminal {
    /// The sole absorbed evaluation table used by both networks.
    pub evaluations: Vec<EF>,
    pub folds: Vec<CoreBlockFold>,
    pub butterflies: Vec<CoreTerminalButterfly>,
    pub codeword: Vec<EF>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactRecord {
    pub inventory: CompactInventory,
    /// Original multilinear point, independent of the child relation protocol.
    pub original_point: Vec<EF>,
    pub opened_eval_demands: Vec<crate::dsl::system::RecursionWhirOpenedEvalPublication>,
    pub claims_tidx: usize,
    pub preparation: pcs::whir::whir_types::WhirPairedPreparation<EF>,
    pub messages: CoreMessages,
    pub challenges: Vec<EF>,
    pub queries: Vec<usize>,
    pub pool_rows: Vec<CoreInputPoolRow>,
    pub input_values: Vec<EF>,
    pub grouped_rows: Vec<CoreGroupedRow>,
    pub terminal: WhirTerminal,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreInputPoolRow {
    pub batch: usize,
    pub matrix: usize,
    pub index: usize,
    pub log_height: usize,
    pub values: Vec<F>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreMessages {
    pub polynomials: Vec<[EF; 3]>,
    pub roots: Vec<[F; 16]>,
    pub batching_pow: [F; 2],
    pub folding_pow: Vec<[F; 2]>,
    pub query_pow: [F; 2],
}

fn reverse(index: usize, bits: usize) -> usize {
    if bits == 0 {
        0
    } else {
        index.reverse_bits() >> (usize::BITS as usize - bits)
    }
}

/// The complete binary tree, including branches that no query selects.
fn fold_block(
    values: &[EF],
    index: usize,
    row_height: usize,
    challenges: &[EF],
) -> Vec<CoreBlockFold> {
    let mut current = values.to_vec();
    let mut folds = Vec::with_capacity(values.len() - 1);
    for (level, &challenge) in challenges.iter().enumerate() {
        let remaining = challenges.len() - level;
        let generator = F::two_adic_generator(row_height + remaining);
        let mut next = Vec::with_capacity(current.len() / 2);
        for (position, pair) in current.chunks_exact(2).enumerate() {
            let exponent =
                reverse(index, row_height) + (reverse(position, remaining - 1) << row_height);
            let twiddle = generator.exp_u64(exponent as u64);
            let value = (pair[0] + pair[1]) * F::from_canonical_u32(2).inverse()
                + (pair[0] - pair[1]) * (F::from_canonical_u32(2) * twiddle).inverse() * challenge;
            folds.push(CoreBlockFold {
                level,
                position,
                left: pair[0],
                right: pair[1],
                value,
                twiddle,
                challenge,
            });
            next.push(value);
        }
        current = next;
    }
    folds
}

/// Fixed, bounded evals-DFT network: four complete table copies, followed by
/// exactly f butterfly layers. The two omitted layers act on identical copies.
/// Ordering and twiddles match the existing `dft_batch_by_evals_skip(_, 2)`.
impl WhirTerminal {
    pub fn new(evaluations: &[EF], challenges: &[EF]) -> Self {
        let f = evaluations.len().ilog2() as usize;
        assert!(f <= 6 && evaluations.len() == 1 << f && challenges.len() == f);
        let mut folds = Vec::with_capacity(evaluations.len() - 1);
        let mut current = evaluations.to_vec();
        for (level, &challenge) in challenges.iter().enumerate() {
            let mut next = Vec::with_capacity(current.len() / 2);
            for (position, pair) in current.chunks_exact(2).enumerate() {
                let value = pair[0] + challenge * (pair[1] - pair[0]);
                folds.push(CoreBlockFold {
                    level,
                    position,
                    left: pair[0],
                    right: pair[1],
                    value,
                    twiddle: F::one(),
                    challenge,
                });
                next.push(value);
            }
            current = next;
        }
        let size = evaluations.len() * 4;
        let generator = F::two_adic_generator(f + 2);
        let mut codeword = evaluations.repeat(4);
        let mut butterflies = Vec::with_capacity(f * size / 2);
        for stage in 0..f {
            let block_bits = stage + 2;
            let block_size = size >> block_bits;
            let half = block_size / 2;
            for block in 0..1usize << block_bits {
                let twiddle =
                    generator.exp_u64((reverse(block, block_bits) << (f - stage - 1)) as u64);
                for offset in 0..half {
                    let left_index = block * block_size + offset;
                    let right_index = left_index + half;
                    let left = codeword[left_index];
                    let right = codeword[right_index];
                    let delta = (right - left) * twiddle;
                    let left_out = left + delta;
                    let right_out = left - delta;
                    butterflies.push(CoreTerminalButterfly { left, right, left_out, right_out });
                    codeword[left_index] = left_out;
                    codeword[right_index] = right_out;
                }
            }
        }
        WhirTerminal { evaluations: evaluations.to_vec(), folds, butterflies, codeword }
    }
}

fn exact_slots(indices: &[usize], embedded: &[u32], slots: &[u32]) -> Result<(), WhirRecordError> {
    let mut unique = indices.to_vec();
    unique.sort_unstable();
    unique.dedup();
    if unique.iter().copied().ne(embedded.iter().map(|&i| i as usize))
        || slots.len() != indices.len()
        || indices
            .iter()
            .zip(slots)
            .any(|(i, &slot)| unique.binary_search(i).unwrap() != slot as usize)
    {
        return Err(WhirRecordError::InvalidCompactProof {
            relation: "transcript query slots/indices",
        });
    }
    Ok(())
}

// Collect every slot before propagating errors: jobs borrow the admitted child's
// backing, and failing one commitment must not abandon an in-flight peer.
fn join_commitments<T: Send>(
    jobs: impl IndexedParallelIterator<Item = Result<T, WhirRecordError>>,
) -> Result<Vec<T>, WhirRecordError> {
    jobs.collect::<Vec<_>>().into_iter().collect()
}

fn expect_transcript_event(
    events: &[RecursionTranscriptEvent],
    tidx: usize,
    kind: RecursionTranscriptEventKind,
) -> Result<F, WhirRecordError> {
    let event = events.get(tidx).ok_or(WhirRecordError::MissingTranscriptEvent { tidx })?;
    if event.kind() != kind {
        return Err(WhirRecordError::TranscriptEventKindMismatch {
            tidx,
            expected: kind,
            actual: event.kind(),
        });
    }
    Ok(event.value())
}

fn read_ext_events(
    events: &[RecursionTranscriptEvent],
    tidx: usize,
    kind: RecursionTranscriptEventKind,
) -> Result<[F; D_EF], WhirRecordError> {
    let mut values = [F::zero(); D_EF];
    for (idx, value) in values.iter_mut().enumerate() {
        *value = expect_transcript_event(events, tidx + idx, kind)?;
    }
    Ok(values)
}

/// Original sources accepted by the existing Compact arithmetic and Merkle
/// recorder. No relation proof or execution witness is reachable through it.
pub(crate) struct PreparedInputPath {
    dimensions: Vec<Dimensions>,
    rows: Vec<crate::dsl::system::RecursionMerklePathRow>,
    merges: Vec<crate::chips::transcript::blake3::MergeSource>,
}

pub(crate) struct PreparedInputPaths {
    trees: Vec<PreparedInputPath>,
    iopp_extents: Vec<CompactMerkleExtent>,
    _storage: Option<prover_core::engine::working_set::Lease>,
}

pub(crate) struct MerkleExtents {
    pub inputs: Vec<(Vec<Dimensions>, CompactMerkleExtent)>,
    pub iopp: Vec<CompactMerkleExtent>,
}

impl PreparedInputPaths {
    pub(crate) fn new(
        opening: &ChildOpeningProof,
        extents: MerkleExtents,
        storage: Option<prover_core::engine::working_set::Lease>,
    ) -> Result<Self, WhirRecordError> {
        let input =
            opening.query_openings.pruned.as_ref().ok_or(WhirRecordError::InvalidCompactProof {
                relation: "missing original Merkle input",
            })?;
        if extents.inputs.len() != input.round_pruned.len()
            || extents.inputs.len() != input.round_opened_values.len()
        {
            return Err(WhirRecordError::InvalidCompactProof {
                relation: "original Merkle input count",
            });
        }
        let trees = extents
            .inputs
            .into_par_iter()
            .enumerate()
            .map(|(i, (dimensions, extent))| {
                let path = &input.round_pruned[i];
                let (rows, merges) = compact_merkle_dag(
                    0,
                    0,
                    0,
                    &dimensions,
                    &path.sorted_indices,
                    &path.siblings,
                    &path.layer_widths,
                    &input.round_opened_values[i],
                    Some(extent),
                )?;
                Ok::<_, WhirRecordError>(PreparedInputPath { dimensions, rows, merges })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { trees, iopp_extents: extents.iopp, _storage: storage })
    }
}

impl PreparedInputPath {
    fn bind(
        mut self,
        proof: usize,
        slot: usize,
        dimensions: &[Dimensions],
    ) -> Result<
        (
            Vec<crate::dsl::system::RecursionMerklePathRow>,
            Vec<crate::chips::transcript::blake3::MergeSource>,
        ),
        WhirRecordError,
    > {
        if self.dimensions != dimensions {
            return Err(WhirRecordError::InvalidCompactProof {
                relation: "prepared original Merkle geometry",
            });
        }
        // Trees are constructed with zero proof/commitment identifiers. The
        // parent assigns the slot without changing any leaf or internal hash.
        for row in &mut self.rows {
            row.proof_idx = proof;
            row.commit_id = slot;
            if !row.is_node() {
                row.unit_key = crate::chips::whir::twiddle::whir_unit_key(slot, row.unit_key);
            }
        }
        for merge in &mut self.merges {
            merge.scope[0] = proof as u32;
            merge.scope[3] = slot as u32;
            merge.scope[4] =
                crate::chips::whir::twiddle::whir_unit_key(slot, merge.scope[4] as usize) as u32;
        }
        Ok((self.rows, self.merges))
    }
}

pub(crate) struct OriginalCompactSource<'a> {
    pub prepared_inputs: Option<PreparedInputPaths>,
    pub num_queries: usize,
    pub query_bits: usize,
    pub log_blowup: usize,
    pub transcript_start: usize,
    pub inventory: CompactInventory,
    pub opening: std::sync::Arc<ChildOpeningProof>,
    pub original_point: Vec<EF>,
    /// Physical root slot, then active source position, then original column.
    pub values: &'a [Vec<Vec<EF>>],
    pub opened_eval_publications: Vec<crate::dsl::system::RecursionWhirOpenedEvalPublication>,
}

pub(crate) fn materialize_original(
    p: &mut crate::dsl::system::RecursionProofRecord,
    source: OriginalCompactSource<'_>,
) -> Result<(), WhirRecordError> {
    use RecursionTranscriptEventKind as Kind;
    let proof_idx = p.proof_idx;
    let inventory = source.inventory;
    let proof = source.opening.as_ref();
    let schedule = inventory.transcript(source.num_queries);
    admit_compact_proof(proof, &inventory, source.num_queries, &schedule)?;
    // Materialization preserves the finalized statement generation.
    let events = &p.transcript.events;
    let base = source.transcript_start;
    let rho = (0..inventory.layouts[0].geometry().prefix_bits())
        .map(|i| {
            read_ext_events(events, base + schedule.preparation.rho_offset + 5 * i, Kind::Field)
                .map(|limbs| EF::from_base_slice(&limbs))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let batch_point = (0..pcs::whir::paired::COMPACT_BATCH_EQ_BITS)
        .map(|i| {
            read_ext_events(events, base + schedule.preparation.batch_offset + 5 * i, Kind::Field)
                .map(|limbs| EF::from_base_slice(&limbs))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let air_point = source.original_point;
    let mut preparation = pcs::whir::paired::paired_preparation_witness::<F, EF>(
        &pcs::whir::MlOpeningContext {
            layouts: inventory.layouts.clone(),
            active_sources: inventory.active_sources.clone(),
        },
        &inventory.layouts.iter().map(|l| l.source_dimensions()).collect::<Vec<_>>(),
        &air_point,
        source.values,
        rho,
        batch_point,
    )
    .map_err(|_| WhirRecordError::InvalidCompactProof { relation: "Core preparation witness" })?;
    let messages = CoreMessages {
        polynomials: proof
            .sumcheck_transcript
            .uni_polys
            .iter()
            .map(|p| p.coeffs.as_slice().try_into().unwrap())
            .collect(),
        roots: proof
            .iopp_oracles
            .iter()
            .map(|root| prover_core::protocol::hash::digest_limbs(root.as_ref()))
            .collect(),
        batching_pow: proof.grinding_batching_witness.as_slice().try_into().unwrap(),
        folding_pow: proof
            .compact_folding_witnesses
            .chunks_exact(2)
            .map(|pair| [pair[0], pair[1]])
            .collect(),
        query_pow: proof.grinding_query_witness.as_slice().try_into().unwrap(),
    };
    let challenges = schedule
        .rounds
        .iter()
        .map(|r| {
            read_ext_events(events, base + r.challenge_offset, Kind::Field)
                .map(|limbs| EF::from_base_slice(&limbs))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let queries = (0..source.num_queries)
        .map(|q| {
            expect_transcript_event(
                events,
                base + schedule.queries_offset + q,
                Kind::Bits(source.query_bits as u8),
            )
            .map(|v| v.as_canonical_u32() as usize)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let physical = inventory.physical_dimensions(source.log_blowup);
    let input = proof.query_openings.pruned.as_ref().unwrap();
    let (prepared, iopp_extents, _storage) = match source.prepared_inputs {
        Some(paths) => (
            paths.trees.into_iter().map(Some).collect::<Vec<_>>(),
            paths.iopp_extents,
            paths._storage,
        ),
        None => ((0..physical.len()).map(|_| None).collect(), Vec::new(), None),
    };
    if prepared.len() != physical.len() {
        return Err(WhirRecordError::InvalidCompactProof {
            relation: "prepared Merkle input count",
        });
    }
    let inputs =
        physical.par_iter().zip(prepared).enumerate().map(|(batch, (dimensions, prepared))| {
            let depth = dimensions.iter().map(|d| d.height.ilog2() as usize).max().unwrap();
            let indices =
                queries.iter().map(|&q| q >> (source.query_bits - depth)).collect::<Vec<_>>();
            let pruned = &input.round_pruned[batch];
            exact_slots(&indices, &pruned.sorted_indices, &input.query_to_unique_slot[batch])?;
            let slot = inventory.slot(batch);
            let (rows, merges) = match prepared {
                Some(tree) => tree.bind(proof_idx, slot, dimensions)?,
                None => compact_merkle_dag(
                    proof_idx,
                    slot,
                    slot,
                    dimensions,
                    &pruned.sorted_indices,
                    &pruned.siblings,
                    &pruned.layer_widths,
                    &input.round_opened_values[batch],
                    None,
                )?,
            };
            Ok((rows, merges, Vec::new()))
        });
    let iopp = proof.iopp_pruned.as_ref().unwrap();
    let groups = schedule.roots.par_iter().enumerate().map(|(group, root)| {
        let consumed = root.first_round;
        let row_height =
            inventory.physical_height + source.log_blowup - consumed - root.folding_bits;
        let indices =
            queries.iter().map(|&q| q >> (consumed + root.folding_bits)).collect::<Vec<_>>();
        let pruned = &iopp.round_pruned_proofs[group];
        exact_slots(&indices, &pruned.sorted_indices, &iopp.query_to_unique_slot[group])?;
        let opened = &iopp.round_opened_values[group];
        if opened.iter().any(|r| r.len() != 1 || r[0].len() != 1 << root.folding_bits) {
            return Err(WhirRecordError::InvalidCompactProof {
                relation: "grouped authenticated row width",
            });
        }
        let base_rows = opened
            .iter()
            .map(|row| {
                vec![row[0].iter().flat_map(|v| v.as_base_slice().iter().copied()).collect()]
            })
            .collect::<Vec<_>>();
        let (rows, merges) = compact_merkle_dag(
            proof_idx,
            group + inventory.iopp_base(),
            group + inventory.iopp_base(),
            &[Dimensions { width: 5 << root.folding_bits, height: 1 << row_height }],
            &pruned.sorted_indices,
            &pruned.siblings,
            &pruned.layer_widths,
            &base_rows,
            iopp_extents.get(group).copied(),
        )?;
        let mut grouped_rows = Vec::with_capacity(opened.len());
        for (slot, (&index, row)) in pruned.sorted_indices.iter().zip(opened).enumerate() {
            let values = &row[0];
            grouped_rows.push(CoreGroupedRow::new(
                group,
                index as usize,
                row_height,
                values.clone(),
                &challenges[consumed..consumed + root.folding_bits],
                iopp.query_to_unique_slot[group].iter().enumerate().filter_map(|(q, &q_slot)| {
                    (q_slot as usize == slot)
                        .then_some((queries[q] >> consumed) & (values.len() - 1))
                }),
            ));
        }
        Ok((rows, merges, grouped_rows))
    });
    let parts = join_commitments(inputs.chain(groups))?;
    let mut rows = Vec::with_capacity(parts.iter().map(|(rows, _, _)| rows.len()).sum());
    let mut grouped_rows =
        Vec::with_capacity(parts.iter().map(|(_, _, groups)| groups.len()).sum());
    let mut merges = Vec::with_capacity(parts.iter().map(|(_, merges, _)| merges.len()).sum());
    for (dag, parents, groups) in parts {
        rows.extend(dag);
        merges.extend(parents);
        grouped_rows.extend(groups);
    }
    p.merkle_path.install_rows(rows, merges);
    let consumed = schedule.roots.last().map_or(0, |root| root.first_round + root.folding_bits);
    let terminal = WhirTerminal::new(&proof.final_poly, &challenges[consumed..]);
    // Retain one row per lower-height representative. The DAG walk has
    // already authenticated the aliases in the shared opening.
    let mut pool_rows = Vec::new();
    let mut row_by_key = std::collections::BTreeMap::new();
    let mut weighted = Vec::new();
    for (batch, layout) in inventory.layouts.iter().enumerate() {
        let depth = physical[batch].iter().map(|d| d.height.ilog2() as usize).max().unwrap();
        for (slot, &tall_index) in input.round_pruned[batch].sorted_indices.iter().enumerate() {
            for (matrix, pool) in layout.pools().iter().enumerate() {
                let n = pool.physical_log_height;
                let index = (tall_index as usize) >> (depth - n - source.log_blowup);
                if row_by_key.contains_key(&(batch, matrix, index)) {
                    continue;
                }
                let values = &input.round_opened_values[batch][slot][matrix];
                let coefficients = &preparation.coefficients[&n]
                    .iter()
                    .find(|((b, m), _)| *b == batch && *m == matrix)
                    .unwrap()
                    .1;
                let value = if layout.kind() == PairedBatchKind::P {
                    values
                        .chunks_exact(5)
                        .zip(coefficients)
                        .map(|(limbs, &q)| EF::from_base_fn(|i| limbs[i]) * q)
                        .sum::<EF>()
                } else {
                    values
                        .iter()
                        .zip(coefficients)
                        .map(|(&value, &q)| EF::from_base(value) * q)
                        .sum::<EF>()
                };
                row_by_key.insert((batch, matrix, index), pool_rows.len());
                pool_rows.push(CoreInputPoolRow {
                    batch: inventory.slot(batch),
                    matrix,
                    index,
                    log_height: n,
                    values: values.clone(),
                });
                weighted.push(value);
            }
        }
    }
    let input_values = queries
        .iter()
        .map(|&query| {
            let mut value = EF::zero();
            for (batch, layout) in inventory.layouts.iter().enumerate() {
                for (matrix, pool) in layout.pools().iter().enumerate() {
                    let index = query >> (inventory.physical_height - pool.physical_log_height);
                    value += weighted[row_by_key[&(batch, matrix, index)]];
                }
            }
            value
        })
        .collect();
    let mut twiddle_mults = vec![[0u32; 3]; 256];
    for group in &grouped_rows {
        let s = group.values.len().ilog2() as usize;
        let e = crate::chips::whir::group::twiddle_exponent(group.index, group.row_height, s, 0);
        for table in 0..3 {
            twiddle_mults[(e >> (8 * table)) & 255][table] += 1;
        }
    }
    p.whir.twiddle_mults = twiddle_mults;
    // Native paired preparation indexes physical root slots. AIR buses use
    // semantic roles; normalize once at this ownership boundary.
    for block in &mut preparation.blocks {
        block.batch_idx = inventory.slot(block.batch_idx);
    }
    for observation in &mut preparation.observations {
        observation.batch_idx = inventory.slot(observation.batch_idx);
    }
    for coefficients in preparation.coefficients.values_mut() {
        for ((batch, _), _) in coefficients {
            *batch = inventory.slot(*batch);
        }
    }
    p.whir.compact = Some(CompactRecord {
        inventory,
        original_point: air_point,
        claims_tidx: base,
        preparation,
        messages,
        challenges,
        opened_eval_demands: source.opened_eval_publications,
        queries,
        pool_rows,
        input_values,
        grouped_rows,
        terminal,
    });
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorePrepSource {
    pub batch: usize,
    pub source: usize,
    pub static_chip_id: usize,
    pub stable_air_id: u32,
}

pub const COMPOSITE_MAIN_SLOT: usize = prover_core::schema::composite::COLD_PREP_SLOT + 1;
pub const COMPOSITE_BATCHES: usize = COMPOSITE_MAIN_SLOT + 2;
pub const COMPOSITE_DIRECTORY_BITS: usize =
    directory_capacity(pcs::whir::paired::CompactGeometry::RECURSIVE, COMPOSITE_BATCHES).ilog2()
        as usize
        + 1;
pub const NATIVE_PREP_SLOTS: usize = 1;
pub const NATIVE_BATCHES: usize = NATIVE_PREP_SLOTS + pcs::whir::paired::MAX_COMPACT_MAIN_ROOTS + 1;

pub(super) const fn directory_capacity(
    geometry: pcs::whir::paired::CompactGeometry,
    batches: usize,
) -> usize {
    batches * (geometry.physical_log_height() + 1 - geometry.prefix_bits())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OriginalSlots {
    Native,
    Composite,
}

impl OriginalSlots {
    pub const fn count(self) -> usize {
        match self {
            Self::Native => NATIVE_BATCHES,
            Self::Composite => COMPOSITE_BATCHES,
        }
    }

    pub fn slot(self, kind: PairedBatchKind, ordinal: usize) -> usize {
        match kind {
            PairedBatchKind::Preprocessed => ordinal,
            PairedBatchKind::Main => match self {
                Self::Composite => COMPOSITE_MAIN_SLOT,
                Self::Native => NATIVE_PREP_SLOTS + ordinal,
            },
            PairedBatchKind::P => self.count() - 1,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactInventory {
    pub slots: OriginalSlots,
    pub prep: Vec<CorePrepSource>,
    /// Independent source identities in auxiliary root order.
    pub auxiliary: Vec<(usize, u32)>,
    pub layouts: Vec<PairedBatchLayout>,
    pub layout_slots: Vec<usize>,
    /// In original claim order: VK order for prep, admitted chip order for
    /// Main/P, excluding sources with no logical columns.
    pub source_chips: Vec<Vec<usize>>,
    pub active_sources: Vec<Vec<usize>>,
    pub physical_height: usize,
    pub claim_count: usize,
}

impl CompactInventory {
    pub fn slot(&self, layout: usize) -> usize {
        self.layout_slots[layout]
    }
    pub fn layout_for_slot(&self, batch: usize) -> Option<&PairedBatchLayout> {
        self.layouts
            .iter()
            .enumerate()
            .find_map(|(index, layout)| (self.slot(index) == batch).then_some(layout))
    }
    pub fn pool_count(&self, batch: usize) -> usize {
        self.layout_for_slot(batch).map_or(0, |l| l.pools().len())
    }
    pub fn iopp_base(&self) -> usize {
        self.slots.count()
    }
    pub fn transcript(&self, queries: usize) -> CompactTranscriptLayout {
        CompactTranscriptLayout::with_geometry(
            self.claim_count,
            self.physical_height,
            queries,
            self.layouts[0].geometry(),
            prover_core::protocol::COMPACT_FOLDING_POW_BITS != 0,
        )
        .expect("admitted compact Core inventory")
    }

    pub fn physical_dimensions(&self, blowup: usize) -> Vec<Vec<Dimensions>> {
        self.layouts
            .iter()
            .map(|layout| {
                layout
                    .physical_dimensions()
                    .into_iter()
                    .map(|d| Dimensions { width: d.width, height: d.height << blowup })
                    .collect()
            })
            .collect()
    }
}

pub(crate) fn produce_original_compact_transcript(
    challenger: &mut (impl FieldChallenger<F> + CanObserve<prover_core::protocol::hash::ByteDigest>),
    inventory: &CompactInventory,
    values: &[Vec<Vec<EF>>],
    proof: &ChildOpeningProof,
    num_queries: usize,
    log_blowup: usize,
    grinding_bits_batching: usize,
    grinding_bits_folding: usize,
    grinding_bits_query: usize,
) -> Result<(), String> {
    let events = inventory.transcript(num_queries);
    admit_compact_proof(proof, inventory, num_queries, &events)
        .map_err(|e| format!("Core PCS shape: {e:?}"))?;
    for batch in values {
        for source in batch {
            for &value in source {
                challenger.observe_ext_element(value);
            }
        }
    }
    challenger.observe(proof.grinding_batching_witness[0]);
    challenger.observe(proof.grinding_batching_witness[1]);
    let _ = challenger.sample_bits(grinding_bits_batching);
    for _ in
        0..inventory.layouts[0].geometry().prefix_bits() + pcs::whir::paired::COMPACT_BATCH_EQ_BITS
    {
        let _: EF = challenger.sample_ext_element();
    }
    let mut round = 0;
    for (root, event) in proof.iopp_oracles.iter().zip(&events.roots) {
        challenger.observe(*root);
        for _ in 0..event.folding_bits {
            for &c in &proof.sumcheck_transcript.uni_polys[round].coeffs {
                challenger.observe_ext_element(c);
            }
            if grinding_bits_folding != 0 {
                challenger.observe(proof.compact_folding_witnesses[2 * round]);
                challenger.observe(proof.compact_folding_witnesses[2 * round + 1]);
                let bits = pcs::whir::paired::compact_folding_pow_bits(
                    grinding_bits_folding,
                    inventory.physical_height - round,
                );
                let _ = challenger.sample_bits(bits);
            }
            let _: EF = challenger.sample_ext_element();
            round += 1;
        }
    }
    for &value in &proof.final_poly {
        challenger.observe_ext_element(value);
    }
    for poly in &proof.sumcheck_transcript.uni_polys[round..] {
        for &c in &poly.coeffs {
            challenger.observe_ext_element(c);
        }
        let _: EF = challenger.sample_ext_element();
    }
    challenger.observe(proof.grinding_query_witness[0]);
    challenger.observe(proof.grinding_query_witness[1]);
    let _ = challenger.sample_bits(grinding_bits_query);
    for _ in 0..num_queries {
        let _ = challenger.sample_bits(inventory.physical_height + log_blowup);
    }
    Ok(())
}

fn admit_compact_proof(
    proof: &ChildOpeningProof,
    inventory: &CompactInventory,
    queries: usize,
    events: &CompactTranscriptLayout,
) -> Result<(), WhirRecordError> {
    let invalid = |relation| WhirRecordError::InvalidCompactProof { relation };
    let input = proof
        .query_openings
        .pruned
        .as_ref()
        .ok_or_else(|| invalid("compact input multiproof missing"))?;
    let iopp =
        proof.iopp_pruned.as_ref().ok_or_else(|| invalid("compact IOPP multiproof missing"))?;
    if proof.stack_log_height.is_some()
        || proof.stacking_reduction.is_some()
        || proof.round_iopp.is_some()
        || !proof.ood_values.is_empty()
        || proof.iopp_oracles.len() != events.roots.len()
        || proof.final_poly.len() != events.terminal_len
        || proof.sumcheck_transcript.uni_polys.len() != inventory.physical_height
        || proof.sumcheck_transcript.uni_polys.iter().any(|p| p.coeffs.len() != 3)
        || proof.grinding_batching_witness.len() != 2
        || proof.compact_folding_witnesses.len()
            != 2 * events.rounds.iter().filter(|r| r.pow_offset.is_some()).count()
        || proof.grinding_query_witness.len() != 2
        || input.round_pruned.len() != inventory.layouts.len()
        || input.round_opened_values.len() != inventory.layouts.len()
        || input.query_to_unique_slot.len() != inventory.layouts.len()
        || input.query_to_unique_slot.iter().any(|s| s.len() != queries)
        || iopp.round_pruned_proofs.len() != events.roots.len()
        || iopp.round_opened_values.len() != events.roots.len()
        || iopp.query_to_unique_slot.len() != events.roots.len()
        || iopp.query_to_unique_slot.iter().any(|s| s.len() != queries)
    {
        return Err(invalid("compact PCS containers/schedule"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bad_commitment_slot_joins_peer_before_returning() {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Barrier,
        };
        let rendezvous = Barrier::new(if current_num_threads() > 1 { 2 } else { 1 });
        let finished = AtomicBool::new(false);
        let result = join_commitments((0..2).into_par_iter().map(|slot| {
            rendezvous.wait();
            if slot == 0 {
                exact_slots(&[3, 3], &[3], &[0, 1])
            } else {
                std::thread::sleep(std::time::Duration::from_millis(5));
                finished.store(true, Ordering::Release);
                Err(WhirRecordError::InvalidCompactProof { relation: "later slot" })
            }
        }));
        assert_eq!(
            result.unwrap_err(),
            WhirRecordError::InvalidCompactProof { relation: "transcript query slots/indices" }
        );
        assert!(finished.load(Ordering::Acquire));
    }

    fn non_base(seed: usize) -> EF {
        EF::from_base_fn(|i| F::from_canonical_usize(seed + i * 17))
    }
    // Dense MSB interpolation is independent of both recorded networks.
    fn evaluate(mut table: Vec<EF>, point: &[EF]) -> EF {
        for &r in point {
            let half = table.len() / 2;
            for i in 0..half {
                let value = table[i] + r * (table[i + half] - table[i]);
                table[i] = value;
            }
            table.truncate(half);
        }
        table[0]
    }
    #[test]
    fn terminal_network_matches_non_base_mle_and_final_sumcheck_point() {
        for f in 3..=6 {
            let table = (0..1 << f).map(|i| non_base(19 + i * 7)).collect::<Vec<_>>();
            let challenges = (0..f).map(|i| non_base(5 + i * 3)).collect::<Vec<_>>();
            let terminal = WhirTerminal::new(&table, &challenges);
            let generator = F::two_adic_generator(f + 2);
            for (j, &actual) in terminal.codeword.iter().enumerate() {
                let alpha = generator.exp_u64(reverse(j, f + 2) as u64);
                let point =
                    (0..f).rev().map(|i| EF::from_base(alpha.exp_u64(1 << i))).collect::<Vec<_>>();
                assert_eq!(actual, evaluate(table.clone(), &point));
            }
            assert_eq!(
                terminal.folds.last().unwrap().value,
                evaluate(table.clone(), &challenges.iter().rev().copied().collect::<Vec<_>>())
            );
            assert_eq!(terminal.butterflies.len(), f * (1 << (f + 1)));
        }
    }
    #[test]
    fn grouped_tree_includes_every_off_query_branch() {
        let values = (0..8).map(|i| non_base(20 + i)).collect::<Vec<_>>();
        let challenges = [non_base(3), non_base(7), non_base(11)];
        let folds = fold_block(&values, 31, 8, &challenges);
        assert_eq!(folds.len(), 7);
        for level in 0..3 {
            assert_eq!(folds.iter().filter(|r| r.level == level).count(), 1 << (2 - level));
        }
        for row in &folds {
            assert_eq!(
                row.value * (F::from_canonical_usize(2) * row.twiddle),
                (row.left + row.right) * row.twiddle + row.challenge * (row.left - row.right)
            );
        }
    }
}

impl CompactInventory {
    pub(crate) fn owned_bytes(&self) -> usize {
        use pcs::whir::whir_types::vector_owned_bytes as v;
        v(&self.prep, |_| 0)
            + v(&self.auxiliary, |_| 0)
            + v(&self.layout_slots, |_| 0)
            + v(&self.layouts, |l| l.owned_bytes())
            + v(&self.source_chips, |s| v(s, |_| 0))
            + v(&self.active_sources, |s| v(s, |_| 0))
    }
}
impl CompactRecord {
    pub(crate) fn owned_bytes(&self) -> usize {
        use pcs::whir::whir_types::vector_owned_bytes as v;
        let p = &self.preparation;
        // Coefficients use a BTree owner; reserve a node per entry in addition
        // to each retained Vec capacity (allocator metadata stays in OS reserve).
        let coefficients = p
            .coefficients
            .values()
            .map(|entries| 512 + v(entries, |(_, values)| v(values, |_| 0)))
            .sum::<usize>();
        self.inventory.owned_bytes()
            + v(&self.original_point, |_| 0)
            + v(&self.opened_eval_demands, |_| 0)
            + v(&p.rho, |_| 0)
            + v(&p.point, |_| 0)
            + v(&p.blocks, |b| v(&b.sources, |_| 0) + v(&b.values, |_| 0))
            + v(&p.observations, |_| 0)
            + coefficients
            + v(&self.messages.polynomials, |_| 0)
            + v(&self.messages.roots, |_| 0)
            + v(&self.challenges, |_| 0)
            + v(&self.queries, |_| 0)
            + v(&self.pool_rows, |row| v(&row.values, |_| 0))
            + v(&self.input_values, |_| 0)
            + v(&self.grouped_rows, |g| {
                v(&g.values, |_| 0) + v(&g.folds, |_| 0) + v(&g.leaf_demands, |_| 0)
            })
            + v(&self.terminal.evaluations, |_| 0)
            + v(&self.terminal.folds, |_| 0)
            + v(&self.terminal.butterflies, |_| 0)
            + v(&self.terminal.codeword, |_| 0)
    }
}
