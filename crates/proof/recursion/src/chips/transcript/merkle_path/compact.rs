use std::collections::{BTreeMap, BTreeSet};

use p3_field::{AbstractField, PrimeField32};
use prover_core::protocol::hash::DIGEST_LIMBS;

use crate::{
    chips::whir::twiddle::whir_unit_key,
    dsl::{
        error::WhirRecordError,
        system::{RecursionMerklePathOp, RecursionMerklePathRow},
    },
    seal::config::F,
};

fn output_digest(row: &RecursionMerklePathRow) -> [F; 16] {
    core::array::from_fn(|idx| row.output[idx])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct MerkleNodeKey {
    commit_id: usize,
    level: usize,
    idx: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct MerkleLeafKey {
    commit_id: usize,
    level: usize,
    idx: usize,
    block_idx: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct MerkleEdgeKey {
    commit_id: usize,
    level: usize,
    injects: usize,
    is_leaf: bool,
    idx: usize,
    digest: [u32; 16],
}

/// Authoritative compact Merkle event builder. It owns each distinct event
/// from first insertion onward, so no candidate vector or second union exists.
#[derive(Default)]
struct MerkleWalkMemo {
    leaves: BTreeMap<MerkleLeafKey, RecursionMerklePathRow>,
    nodes: BTreeMap<MerkleNodeKey, RecursionMerklePathRow>,
    root_counts: BTreeMap<MerkleNodeKey, usize>,
    leaf_visits: usize,
}

impl MerkleWalkMemo {
    fn insert_leaf(
        &mut self,
        proof_idx: usize,
        row: RecursionMerklePathRow,
    ) -> Result<(), WhirRecordError> {
        debug_assert!(row.is_leaf_absorb() || row.is_result());
        self.leaf_visits += 1;
        let key = MerkleLeafKey {
            commit_id: row.commit_id,
            level: row.level,
            idx: row.cur_idx,
            block_idx: row.block_idx,
        };
        match self.leaves.entry(key) {
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(row);
            }
            std::collections::btree_map::Entry::Occupied(entry) => {
                let existing = entry.get();
                if existing.unit_key != row.unit_key
                    || existing.injects != row.injects
                    || existing.input != row.input
                    || existing.before_h != row.before_h
                    || existing.output != row.output
                    || existing.chunk_mask != row.chunk_mask
                    || existing.is_leaf_last != row.is_leaf_last
                    || existing.length != row.length
                    || existing.op != row.op
                {
                    return Err(WhirRecordError::MerkleUnionNodeMismatch {
                        proof_idx,
                        commit_id: key.commit_id,
                        level: key.level,
                        idx: key.idx,
                    });
                }
            }
        }
        Ok(())
    }

    fn insert_node(
        &mut self,
        proof_idx: usize,
        row: RecursionMerklePathRow,
    ) -> Result<(), WhirRecordError> {
        debug_assert!(row.is_node());
        let mut node = row;
        let is_inject = matches!(node.op, RecursionMerklePathOp::InjectCompress);
        node.cur_idx = node.next_idx;
        node.left_idx = if is_inject { row.cur_idx } else { node.cur_idx * 2 };
        node.left_cnt = 0;
        node.right_cnt = 0;
        node.root_cnt = 0;
        let key = MerkleNodeKey { commit_id: node.commit_id, level: node.level, idx: node.cur_idx };
        if node.is_last {
            *self.root_counts.entry(key).or_default() += 1;
        }
        match self.nodes.entry(key) {
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(node);
            }
            std::collections::btree_map::Entry::Occupied(entry) => {
                let existing = entry.get();
                if existing.op != node.op
                    || existing.injects != node.injects
                    || existing.left_idx != node.left_idx
                    || existing.is_last != node.is_last
                    || existing.input != node.input
                    || existing.before_h != node.before_h
                    || existing.output != node.output
                {
                    return Err(WhirRecordError::MerkleUnionNodeMismatch {
                        proof_idx,
                        commit_id: key.commit_id,
                        level: key.level,
                        idx: key.idx,
                    });
                }
            }
        }
        Ok(())
    }

    fn into_materialized(mut self, proof_idx: usize) -> Vec<RecursionMerklePathRow> {
        let mut producer_counts = BTreeMap::<MerkleEdgeKey, usize>::new();
        for leaf in self.leaves.values() {
            if (leaf.is_result() || (leaf.is_leaf_last && leaf.length <= 1024)) && !leaf.is_last {
                *producer_counts
                    .entry(edge_key(
                        leaf.commit_id,
                        leaf.level,
                        leaf.injects,
                        true,
                        leaf.cur_idx,
                        output_digest(leaf),
                    ))
                    .or_default() += 1;
            }
        }
        for node in self.nodes.values() {
            if !node.is_last {
                *producer_counts
                    .entry(edge_key(
                        node.commit_id,
                        node.level + 1,
                        node.injects
                            + usize::from(matches!(node.op, RecursionMerklePathOp::InjectCompress)),
                        false,
                        node.cur_idx,
                        output_digest(node),
                    ))
                    .or_default() += 1;
            }
        }
        for (key, node) in self.nodes.iter_mut() {
            let left_digest = digest_from_input(node, 0);
            let right_digest = digest_from_input(node, DIGEST_LIMBS);
            let is_inject = matches!(node.op, RecursionMerklePathOp::InjectCompress);
            let right_idx = node.left_idx + 1 - usize::from(is_inject);
            node.left_cnt = producer_counts
                .get(&edge_key(
                    node.commit_id,
                    node.level,
                    node.injects,
                    node.level == 0,
                    node.left_idx,
                    left_digest,
                ))
                .copied()
                .unwrap_or(0);
            node.right_cnt = producer_counts
                .get(&edge_key(
                    node.commit_id,
                    node.level,
                    node.injects,
                    node.level == 0 || is_inject,
                    right_idx,
                    right_digest,
                ))
                .copied()
                .unwrap_or(0);
            node.root_cnt =
                if node.is_last { self.root_counts.get(key).copied().unwrap_or(0) } else { 0 };
        }
        let mut rows = self.leaves.into_values().collect::<Vec<_>>();
        let leaf_distinct = rows.len();
        let nodes = self.nodes.into_values().collect::<Vec<_>>();
        if prover_core::diag_enabled() {
            tracing::debug!(
                "recursion_merkle_dedup proof_idx={proof_idx} leaf_instances={} leaf_distinct={leaf_distinct} node_rows={} output_rows={} removed_rows={}",
                self.leaf_visits,
                nodes.len(),
                leaf_distinct + nodes.len(),
                self.leaf_visits.saturating_sub(leaf_distinct)
            );
        }
        rows.extend(nodes);
        rows
    }
}

/// Read-only extent of the canonical Merkle walk. Projected indices are
/// sorted, so equal lower-height aliases contribute one leaf, exactly as in
/// the materializer. Values/digests cannot change the walk's storage extent.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CompactMerkleExtent {
    pub rows: usize,
    pub leaf_blocks: usize,
    pub leaf_units: usize,
    pub extension_tiles: usize,
    pub nodes: usize,
    pub parents: usize,
    pub results: usize,
}
pub(crate) fn compact_merkle_extent(
    dimensions: &[p3_matrix::Dimensions],
    sorted_indices: &[u32],
) -> Result<CompactMerkleExtent, WhirRecordError> {
    let invalid = || WhirRecordError::InvalidCompactProof { relation: "Merkle preflight extent" };
    let tree = pcs::whir::paired::MixedTree::new(dimensions).map_err(|_| invalid())?;
    let depth = tree.depth;
    if depth > 24
        || sorted_indices.is_empty()
        || sorted_indices.windows(2).any(|w| w[0] >= w[1])
        || dimensions.iter().any(|d| d.width == 0 || !d.height.is_power_of_two())
        || sorted_indices.last().copied().unwrap() as usize >= 1usize << depth
    {
        return Err(invalid());
    }
    // A new projected row first appears at the highest differing bit of
    // adjacent indices, and stays distinct at every deeper level.
    let mut rows_by_height = [0usize; 25];
    rows_by_height[0] = 1;
    for pair in sorted_indices.windows(2) {
        let first_distinct = depth - (pair[0] ^ pair[1]).ilog2() as usize;
        rows_by_height[first_distinct] += 1;
    }
    for height in 1..=depth {
        rows_by_height[height] += rows_by_height[height - 1];
    }
    let projected = |height: usize| rows_by_height[height];
    let work = tree.work(projected).map_err(|_| invalid())?;
    let mut extension_tiles = 0;
    let (parents, results) = prover_core::protocol::blake3::tree_work(
        tree.leaf_geometry(projected)
            .inspect(|&(bytes, rows)| extension_tiles += rows * (bytes / 20).div_ceil(16)),
    );
    Ok(CompactMerkleExtent {
        rows: work
            .leaf_blocks
            .checked_add(work.nodes)
            .and_then(|n| n.checked_add(results))
            .ok_or_else(invalid)?,
        leaf_blocks: work.leaf_blocks,
        leaf_units: work.leaf_units,
        extension_tiles,
        nodes: work.nodes,
        parents,
        results,
    })
}

#[doc(hidden)]
pub fn compact_merkle_rows(
    proof_idx: usize,
    commit_id: usize,
    path_slot: usize,
    dimensions: &[p3_matrix::Dimensions],
    sorted_indices: &[u32],
    siblings: &[[u8; 32]],
    layer_widths: &[u32],
    opened_rows: &[Vec<Vec<F>>],
) -> Result<(Vec<RecursionMerklePathRow>, Vec<crate::chips::transcript::blake3::MergeSource>), String>
{
    compact_merkle_dag(
        proof_idx,
        commit_id,
        path_slot,
        dimensions,
        sorted_indices,
        siblings,
        layer_widths,
        opened_rows,
        None,
    )
    .map_err(|e| format!("{e:?}"))
}

pub(crate) fn compact_merkle_dag(
    proof_idx: usize,
    commit_id: usize,
    path_slot: usize,
    dimensions: &[p3_matrix::Dimensions],
    sorted_indices: &[u32],
    siblings: &[[u8; 32]],
    layer_widths: &[u32],
    opened_rows: &[Vec<Vec<F>>],
    extent: Option<CompactMerkleExtent>,
) -> Result<
    (Vec<RecursionMerklePathRow>, Vec<crate::chips::transcript::blake3::MergeSource>),
    WhirRecordError,
> {
    let mut merges = Vec::new();
    let extent = match extent {
        Some(extent) => extent,
        None => compact_merkle_extent(dimensions, sorted_indices)?,
    };
    let invalid = |relation| WhirRecordError::InvalidCompactProof { relation };
    if dimensions.is_empty()
        || dimensions.iter().any(|d| d.width == 0 || !d.height.is_power_of_two())
    {
        return Err(invalid("Merkle inventory dimensions"));
    }
    let depth = dimensions.iter().map(|d| d.height.ilog2() as usize).max().unwrap();
    if depth == 0
        || depth > 24
        || sorted_indices.is_empty()
        || sorted_indices.windows(2).any(|w| w[0] >= w[1])
        || sorted_indices.last().copied().unwrap() as usize >= 1usize << depth
        || opened_rows.len() != sorted_indices.len()
        || layer_widths.len() != depth
        || opened_rows.iter().any(|row| {
            row.len() != dimensions.len()
                || row.iter().zip(dimensions).any(|(values, dim)| values.len() != dim.width)
        })
    {
        return Err(invalid("Merkle inventory/row shape"));
    }
    let heights = dimensions.iter().map(|d| d.height.ilog2() as usize).collect::<BTreeSet<_>>();
    let levels = input_leaf_chain_levels(depth, &heights);
    let mut memo = MerkleWalkMemo::default();
    // Canonical lower-height aliases share one row and one hash, including
    // aliases that never become the BFS injection's representative.
    let mut leaves = BTreeMap::<(usize, usize), [F; DIGEST_LIMBS]>::new();
    for (count, &height) in heights.iter().rev().enumerate() {
        let matrices = dimensions
            .iter()
            .enumerate()
            .filter_map(|(m, d)| (d.height == 1usize << height).then_some(m))
            .collect::<Vec<_>>();
        let mut previous: Option<(usize, usize)> = None;
        for (slot, &index) in sorted_indices.iter().enumerate() {
            let index = index as usize >> (depth - height);
            if let Some((previous_index, representative)) = previous {
                if index == previous_index {
                    if matrices
                        .iter()
                        .any(|&m| opened_rows[slot][m] != opened_rows[representative][m])
                    {
                        return Err(invalid("inconsistent lower-height Merkle alias"));
                    }
                    continue;
                }
            }
            previous = Some((index, slot));
            let width = matrices.iter().map(|&m| dimensions[m].width).sum::<usize>();
            let mut chunks = Vec::with_capacity(width.div_ceil(8));
            let mut values = matrices.iter().flat_map(|&m| opened_rows[slot][m].iter().copied());
            for offset in (0..width).step_by(8) {
                let used = (width - offset).min(8);
                chunks.push((
                    core::array::from_fn(|i| {
                        if i < used {
                            values.next().expect("checked row width")
                        } else {
                            F::zero()
                        }
                    }),
                    core::array::from_fn(|i| i < used),
                ));
            }
            let mut leaf_merges = Vec::new();
            let rows = RecursionMerklePathRow::leaf_rows(
                proof_idx,
                whir_unit_key(path_slot, height),
                commit_id,
                (levels[&height], count.saturating_sub(1)),
                index,
                &chunks,
                &mut leaf_merges,
            );
            let digest = output_digest(rows.last().expect("nonempty row"));
            leaves.insert((height, index), digest);
            for row in rows {
                memo.insert_leaf(proof_idx, row)?;
            }
            merges.extend(leaf_merges);
        }
    }
    let mut active = sorted_indices
        .iter()
        .map(|&index| {
            let index = index as usize;
            (index, leaves[&(depth, index)])
        })
        .collect::<Vec<_>>();
    let mut sibling_cursor = 0;
    let mut chain_level = 0;
    let mut injects = 0;
    for (layer, &expected) in layer_widths.iter().enumerate() {
        let height = depth - layer - 1;
        let inject = heights.contains(&height);
        let mut emitted = 0;
        let mut parents = Vec::with_capacity(active.len().div_ceil(2));
        let mut i = 0;
        while i < active.len() {
            let (index, digest) = active[i];
            let sibling = if i + 1 < active.len() && active[i + 1].0 == index ^ 1 {
                i += 2;
                active[i - 1].1
            } else {
                let bytes = siblings
                    .get(sibling_cursor)
                    .ok_or_else(|| invalid("missing Merkle frontier digest"))?;
                sibling_cursor += 1;
                emitted += 1;
                i += 1;
                prover_core::protocol::hash::digest_limbs(bytes)
            };
            let mut row = RecursionMerklePathRow::path_compress(
                proof_idx,
                commit_id,
                chain_level,
                index,
                digest,
                sibling,
                height == 0 && !inject,
            );
            row.injects = injects;
            let mut parent = output_digest(&row);
            memo.insert_node(proof_idx, row)?;
            let parent_index = index >> 1;
            if inject {
                let mut row = RecursionMerklePathRow::inject_compress(
                    proof_idx,
                    commit_id,
                    chain_level + 1,
                    parent_index,
                    parent,
                    leaves[&(height, parent_index)],
                    height == 0,
                );
                row.injects = injects;
                parent = output_digest(&row);
                memo.insert_node(proof_idx, row)?;
            }
            parents.push((parent_index, parent));
        }
        if emitted != expected {
            return Err(invalid("Merkle frontier layer count"));
        }
        active = parents;
        chain_level += 1 + usize::from(inject);
        injects += usize::from(inject);
    }
    if sibling_cursor != siblings.len() || active.len() != 1 || active[0].0 != 0 {
        return Err(invalid("Merkle frontier consumption"));
    }
    // Root equality belongs to the AIR bus, rather than a host preflight.
    let rows = memo.into_materialized(proof_idx);
    assert!(rows.len() <= extent.rows, "Merkle walk exceeded its preflight extent");
    Ok((rows, merges))
}

fn digest_from_input(row: &RecursionMerklePathRow, offset: usize) -> [F; 16] {
    core::array::from_fn(|idx| row.input[offset + idx])
}

fn edge_key(
    commit_id: usize,
    level: usize,
    injects: usize,
    is_leaf: bool,
    idx: usize,
    digest: [F; 16],
) -> MerkleEdgeKey {
    MerkleEdgeKey {
        commit_id,
        level,
        injects,
        is_leaf,
        idx,
        digest: digest.map(|value| value.as_canonical_u32()),
    }
}

fn input_leaf_chain_levels(max_depth: usize, heights: &BTreeSet<usize>) -> BTreeMap<usize, usize> {
    let mut levels = BTreeMap::new();
    let mut chain_level = 0usize;
    if heights.contains(&max_depth) {
        levels.insert(max_depth, 0);
    }
    for source_level in 0..max_depth {
        chain_level += 1;
        let next_height = max_depth - source_level - 1;
        if heights.contains(&next_height) {
            levels.insert(next_height, chain_level);
            chain_level += 1;
        }
    }
    levels
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(seed: usize) -> [F; DIGEST_LIMBS] {
        core::array::from_fn(|i| F::from_canonical_usize(seed + i))
    }

    #[test]
    fn duplicate_merkle_coordinate_trusted_op_conflict_is_control_fatal() {
        let proof_idx = 3;
        let commit_id = 17;
        let level = 2;
        let path = RecursionMerklePathRow::path_compress(
            proof_idx,
            commit_id,
            level,
            4,
            digest(10),
            digest(20),
            false,
        );
        // Inject keeps its input index while a regular path shifts once. These two rows therefore
        // normalize to the same output coordinate (commit=17, level=2, idx=2) with conflicting
        // trusted builder-derived operations/routing.
        let inject = RecursionMerklePathRow::inject_compress(
            proof_idx,
            commit_id,
            level,
            2,
            digest(10),
            digest(20),
            false,
        );
        let mut memo = MerkleWalkMemo::default();
        memo.insert_node(proof_idx, path).expect("first coordinate is admitted");
        assert_eq!(
            memo.insert_node(proof_idx, inject),
            Err(WhirRecordError::MerkleUnionNodeMismatch { proof_idx, commit_id, level, idx: 2 })
        );
    }

    #[test]
    fn duplicate_merkle_coordinate_sibling_conflict_is_representation_fatal_baseline() {
        let proof_idx = 5;
        let commit_id = 23;
        let level = 1;
        let first = RecursionMerklePathRow::path_compress(
            proof_idx,
            commit_id,
            level,
            6,
            digest(30),
            digest(40),
            false,
        );
        let conflicting_sibling = RecursionMerklePathRow::path_compress(
            proof_idx,
            commit_id,
            level,
            6,
            digest(30),
            digest(41),
            false,
        );
        let mut memo = MerkleWalkMemo::default();
        memo.insert_node(proof_idx, first).expect("first coordinate is admitted");
        assert_eq!(
            memo.insert_node(proof_idx, conflicting_sibling),
            Err(WhirRecordError::MerkleUnionNodeMismatch { proof_idx, commit_id, level, idx: 3 })
        );
    }

    #[test]
    fn duplicate_merkle_leaf_preimage_conflict_is_representation_fatal_baseline() {
        let proof_idx = 7;
        let commit_id = 29;
        let level = 3;
        let mut chunk = core::array::from_fn(|i| F::from_canonical_usize(50 + i));
        let first = RecursionMerklePathRow::leaf_rows(
            proof_idx,
            99,
            commit_id,
            (level, 0),
            11,
            &[(chunk, [true; 8])],
            &mut Vec::new(),
        )[0];
        chunk[0] += F::one();
        let conflicting_preimage = RecursionMerklePathRow::leaf_rows(
            proof_idx,
            99,
            commit_id,
            (level, 0),
            11,
            &[(chunk, [true; 8])],
            &mut Vec::new(),
        )[0];
        let mut memo = MerkleWalkMemo::default();
        memo.insert_leaf(proof_idx, first).expect("first coordinate is admitted");
        assert_eq!(
            memo.insert_leaf(proof_idx, conflicting_preimage),
            Err(WhirRecordError::MerkleUnionNodeMismatch { proof_idx, commit_id, level, idx: 11 })
        );
    }
}
