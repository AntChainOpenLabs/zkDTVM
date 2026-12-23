//! Canonical encoder for the Seal's pruned BLAKE3 opening.
use crate::seal::config::{EF, F};
use p3_field::{AbstractExtensionField, PrimeField32};
use pcs::{merkle::PrunedBatchProof, whir::sumcheck::SumcheckInstanceProof};
use prover_core::protocol::{traits::OpeningProof, SealSuite};
use whir_verify::{
    OpeningGeometry, PrunedGeometry, FINAL_POLY_LOG_HEIGHT, FOLDING, NUM_ROUNDS, OOD_SAMPLES,
    STACK_LOG_HEIGHT,
};

type Opening = OpeningProof<SealSuite>;
type Pruned = PrunedBatchProof<u8, 32>;

pub(crate) fn geometry(widths: [usize; 2]) -> Result<OpeningGeometry, &'static str> {
    OpeningGeometry::new(widths).map_err(|_| "Seal PCS width")
}

#[cfg(test)]
mod geometry_tests {
    use super::*;
    use prover_core::ProofProtocol;

    #[test]
    fn seal_suite_matches_portable_opening_geometry() {
        let geometry = OpeningGeometry::new([1, 1]).unwrap();
        let suite = SealSuite::seal();
        let pcs = suite.pcs();
        let stack = suite.whir_stack_log_height_hint().expect("Seal stacking required");
        let rounds = pcs
            .whir_round_schedule(stack, pcs.config.fri.log_final_poly_len.min(stack))
            .expect("invalid Seal WHIR schedule");
        let queries = pcs.config.round_query_configs(rounds.len()).expect("Seal round queries");
        assert_eq!(stack, STACK_LOG_HEIGHT);
        assert_eq!(pcs.config.stacked_column_alignment, Some(whir_verify::COLUMN_ALIGNMENT));
        assert_eq!(pcs.config.fri.log_final_poly_len, FINAL_POLY_LOG_HEIGHT);
        assert_eq!(stack + pcs.config.fri.log_blowup, usize::from(geometry.inputs[0].depth));
        assert_eq!(pcs.config.round_ood_samples, OOD_SAMPLES);
        assert_eq!(rounds.len(), NUM_ROUNDS);
        for ((round, q), group) in rounds.iter().zip(queries).zip(geometry.iopp) {
            assert_eq!(round.row_log_height(), usize::from(group.depth));
            assert_eq!(round.log_folding, FOLDING);
            assert_eq!(q.num_queries, group.queries);
        }
    }
}

fn base(out: &mut Vec<u8>, value: F) {
    out.extend_from_slice(&value.as_canonical_u32().to_le_bytes());
}

fn extension(out: &mut Vec<u8>, value: EF) {
    for &coefficient in value.as_base_slice() {
        base(out, coefficient);
    }
}

fn sumchecks(
    out: &mut Vec<u8>,
    proof: &SumcheckInstanceProof<EF>,
    rounds: usize,
) -> Result<(), &'static str> {
    if proof.uni_polys.len() != rounds || proof.uni_polys.iter().any(|p| p.coeffs.len() != 3) {
        return Err("Seal sumcheck shape");
    }
    for poly in &proof.uni_polys {
        extension(out, poly.coeffs[0]);
        extension(out, poly.coeffs[2]);
    }
    Ok(())
}

fn pruned<T: Copy>(
    out: &mut Vec<u8>,
    proof: &Pruned,
    rows: &[Vec<Vec<T>>],
    slots: &[u32],
    group: PrunedGeometry,
    omitted: &[u16],
    write: impl Fn(&mut Vec<u8>, T),
) -> Result<(), &'static str> {
    let layers = group.layer_widths(&proof.sorted_indices).map_err(|_| "Seal query indices")?;
    let leaves = proof.sorted_indices.len();
    if !layers.clone().eq(proof.layer_widths.iter().copied())
        || layers.sum::<u32>() as usize != proof.siblings.len()
        || rows.len() != leaves
        || rows.iter().any(|row| row.len() != 1 || row[0].len() != group.width)
        || (!omitted.is_empty() && omitted.len() != leaves)
        || slots.len() != group.queries
        || slots.iter().any(|&slot| slot as usize >= leaves)
    {
        return Err("Seal pruned opening shape");
    }
    for sibling in &proof.siblings {
        out.extend_from_slice(sibling);
    }
    for (i, row) in rows.iter().enumerate() {
        let mask = omitted.get(i).copied().unwrap_or(0);
        for (lane, &value) in row[0].iter().enumerate() {
            if mask == 0 || mask & (1u16 << lane) == 0 {
                write(out, value);
            }
        }
    }
    Ok(())
}

pub(crate) fn encode(
    out: &mut Vec<u8>,
    proof: &Opening,
    geometry: OpeningGeometry,
) -> Result<(), &'static str> {
    let input = proof.query_openings.pruned.as_ref().ok_or("missing input pruning")?;
    let rounds = proof.round_iopp.as_ref().ok_or("missing round IOPP")?;
    let iopp = rounds.pruned.as_ref().ok_or("missing round pruning")?;
    let reduction = proof.stacking_reduction.as_ref().ok_or("missing physical y")?;
    if proof.stack_log_height != Some(STACK_LOG_HEIGHT)
        || proof.ood_values.len() != (NUM_ROUNDS - 1) * OOD_SAMPLES
        || proof.iopp_oracles.len() != NUM_ROUNDS
        || proof.final_poly.len() != 1 << FINAL_POLY_LOG_HEIGHT
        || proof.grinding_batching_witness.len() != 2
        || proof.iopp_pruned.is_some()
        || !proof.grinding_query_witness.is_empty()
        || !proof.compact_folding_witnesses.is_empty()
        || input.round_pruned.len() != 2
        || input.round_opened_values.len() != 2
        || input.query_to_unique_slot.len() != 2
        || iopp.rounds.len() != NUM_ROUNDS
        || rounds.query_witnesses.len() != NUM_ROUNDS
        || rounds.query_witnesses.iter().any(|work| work.len() != 2)
        || rounds.folding_witnesses.len() != NUM_ROUNDS
        || rounds.folding_witnesses.iter().any(|work| work.len() != 2 * FOLDING)
        || reduction.physical_evaluations.len() != geometry.physical_width()
    {
        return Err("Seal opening payload does not match the trusted geometry");
    }
    sumchecks(out, &reduction.sumcheck, STACK_LOG_HEIGHT)?;
    for &value in &reduction.physical_evaluations {
        extension(out, value);
    }
    for &value in &proof.grinding_batching_witness {
        base(out, value);
    }
    sumchecks(out, &proof.sumcheck_transcript, NUM_ROUNDS * FOLDING)?;
    for &root in &proof.iopp_oracles {
        let bytes: [u8; 32] = root.into();
        out.extend_from_slice(&bytes);
    }
    for &value in &proof.ood_values {
        extension(out, value);
    }
    for &value in
        rounds.query_witnesses.iter().flatten().chain(rounds.folding_witnesses.iter().flatten())
    {
        base(out, value);
    }
    for &value in &proof.final_poly {
        extension(out, value);
    }
    for (i, group) in geometry.inputs.into_iter().enumerate() {
        pruned(
            out,
            &input.round_pruned[i],
            &input.round_opened_values[i],
            &input.query_to_unique_slot[i],
            group,
            &[],
            base,
        )?;
    }
    let input_queries = |i: usize| {
        input.query_to_unique_slot[i]
            .iter()
            .map(|&slot| {
                input.round_pruned[i]
                    .sorted_indices
                    .get(slot as usize)
                    .copied()
                    .ok_or("Seal query slot")
            })
            .collect::<Result<Vec<_>, _>>()
    };
    let queries = input_queries(0)?;
    if input_queries(1)? != queries {
        return Err("Seal input query agreement");
    }
    for (i, (round, group)) in iopp.rounds.iter().zip(geometry.iopp).enumerate() {
        let mut masks = Vec::new();
        if i == 0 {
            masks.resize(round.pruned_proof.sorted_indices.len(), 0u16);
            if queries.len() != round.query_to_unique_slot.len() {
                return Err("Seal first folding query count");
            }
            for (&query, &slot) in queries.iter().zip(&round.query_to_unique_slot) {
                let slot = slot as usize;
                let index =
                    round.pruned_proof.sorted_indices.get(slot).ok_or("Seal first folding row")?;
                if *index != query >> FOLDING {
                    return Err("Seal first folding row agreement");
                }
                masks[slot] |= 1u16 << (query & ((1 << FOLDING) - 1));
            }
            if masks.contains(&0) {
                return Err("Seal first folding row has no query");
            }
        }
        pruned(
            out,
            &round.pruned_proof,
            &round.opened_rows,
            &round.query_to_unique_slot,
            group,
            &masks,
            extension,
        )?;
    }
    Ok(())
}
