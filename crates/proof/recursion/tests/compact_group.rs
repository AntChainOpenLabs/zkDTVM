//! Whole-row grouped fold gates, checked directly without native preflight.
use core::borrow::{Borrow, BorrowMut};
use p3_field::{AbstractExtensionField, AbstractField};
use p3_matrix::Matrix;
use recursion::{
    chips::{
        interaction_full_air::record_check::check_row,
        whir::{
            compact::{CompactInventory, CompactRecord, CoreGroupedRow, WhirTerminal},
            group::{CoreGroupAir, CoreGroupCols},
        },
        RecursionAirRows,
    },
    dsl::system::{RecursionProofRecord, RecursionRecord},
    seal::config::{EF, F},
};

fn ext(seed: usize) -> EF {
    EF::from_base_fn(|i| F::from_canonical_usize(seed + 17 * i))
}

#[test]
fn grouped_air_rejects_an_off_query_internal_fold() {
    for folds in 1..=3 {
        let height = 6 + folds;
        let challenges = (0..height).map(|i| ext(7 + 3 * i)).collect::<Vec<_>>();
        let values = (0..1 << folds).map(|i| ext(29 + 11 * i)).collect();
        let group = CoreGroupedRow::new(
            0,
            31,
            8,
            values,
            &challenges[..folds],
            std::iter::repeat(0).take(prover_core::protocol::COMPACT_NUM_QUERIES),
        );
        let terminal = WhirTerminal::new(
            &(0..64).map(|i| ext(31 + i)).collect::<Vec<_>>(),
            &challenges[folds..],
        );
        let mut proof = RecursionProofRecord::default();
        proof.whir.compact = Some(CompactRecord {
            original_point: vec![ext(5); height - 3],
            opened_eval_demands: Vec::new(),
            inventory: CompactInventory {
                slots: recursion::chips::whir::compact::OriginalSlots::Native,
                layout_slots: vec![1],
                auxiliary: Vec::new(),
                prep: Vec::new(),
                layouts: vec![pcs::whir::paired::PairedBatchLayout::new(
                    pcs::whir::paired::PairedBatchKind::Main,
                    &[p3_matrix::Dimensions { width: 1, height: 1 << (height - 3) }],
                )
                .unwrap()],
                source_chips: vec![vec![0]],
                active_sources: vec![vec![0]],
                physical_height: height,
                claim_count: 1,
            },
            claims_tidx: 0,
            preparation: pcs::whir::whir_types::WhirPairedPreparation {
                rho: vec![ext(1), ext(2), ext(3)],
                batch_point: vec![ext(4); pcs::whir::paired::COMPACT_BATCH_EQ_BITS],
                point: vec![ext(5); height],
                blocks: Vec::new(),
                observations: Vec::new(),
                events: pcs::whir::paired::PairedTranscriptLayout::new(0).unwrap(),
                coefficients: Default::default(),
            },
            messages: Default::default(),
            challenges,
            queries: vec![31 << folds; prover_core::protocol::COMPACT_NUM_QUERIES],
            grouped_rows: vec![group],
            terminal,
            pool_rows: Vec::new(),
            input_values: Vec::new(),
        });
        let record = RecursionRecord::from_raw_parts(vec![proof], None);
        let mut main = CoreGroupAir.generate_trace(&record);
        let row = main.row_slice(0);
        assert_eq!(check_row(&CoreGroupAir, &row, &[]).0, 0);
        let q: &CoreGroupCols<F> = row.as_ref().borrow();
        let demands = q.demand;
        assert_eq!(demands[0], F::from_canonical_usize(prover_core::protocol::COMPACT_NUM_QUERIES));
        assert!(demands[1..].iter().all(|v| *v == F::zero()));
        drop(row);
        let q: &mut CoreGroupCols<F> =
            main.main.values[..CoreGroupCols::<u8>::width()].borrow_mut();
        // For s>=2, node 1 belongs entirely to the branch opposite position 0.
        // For s=1, node 0 is the sole complete fold. Both must be constrained.
        q.nodes[usize::from(folds >= 2)][2] += F::one();
        assert!(check_row(&CoreGroupAir, &main.row_slice(0), &[]).0 > 0);
    }
}
