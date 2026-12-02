use recursion::chips::RecursionAirRows;
mod bus_check {
    pub use recursion::chips::interaction_full_air::record_check::{check_row, Key};
}
use bus_check::{check_row, Key};
use p3_field::{AbstractExtensionField, AbstractField, Field};
use p3_matrix::{Dimensions, Matrix};
use pcs::whir::{
    paired::{paired_preparation_witness, CompactGeometry, COMPACT_BATCH_EQ_BITS},
    MlOpeningContext, PairedBatchKind, PairedBatchLayout,
};
use recursion::{
    chips::{
        interaction_registry::{
            CORE_BATCH_EQ_CHALLENGE_SCHEMA, CORE_BATCH_EQ_LEAF_SCHEMA, CORE_BATCH_EQ_NODE_SCHEMA,
        },
        whir::{
            batch_eq::CoreBatchEqAir,
            compact::{CompactInventory, CompactRecord, OriginalSlots, WhirTerminal},
            prefix::CorePrefixAir,
        },
    },
    dsl::system::{RecursionProofRecord, RecursionRecord},
    seal::config::{EF, F},
};
use std::collections::BTreeMap;

fn ext(seed: usize) -> EF {
    EF::from_base_fn(|i| F::from_canonical_usize(seed + 13 * i))
}

fn record() -> RecursionRecord {
    let width = 8193;
    let dims = vec![vec![Dimensions { width, height: 32 }]];
    let layout =
        PairedBatchLayout::with_geometry(PairedBatchKind::Main, &dims[0], CompactGeometry::APEX)
            .unwrap();
    let layouts = vec![layout];
    let active_sources = vec![vec![0]];
    let context =
        MlOpeningContext { layouts: layouts.clone(), active_sources: active_sources.clone() };
    let point = (0..5).map(|i| ext(101 + i)).collect::<Vec<_>>();
    let values = vec![vec![(0..width).map(|i| ext(211 + i)).collect()]];
    let batch_point = std::array::from_fn::<_, COMPACT_BATCH_EQ_BITS, _>(|i| ext(41 + 9 * i));
    let preparation = paired_preparation_witness::<F, EF>(
        &context,
        &dims,
        &point,
        &values,
        [ext(3), ext(5), ext(7), ext(9), ext(13)],
        batch_point,
    )
    .unwrap();
    let mut proof = RecursionProofRecord::default();
    proof.whir.compact = Some(CompactRecord {
        original_point: point,
        inventory: CompactInventory {
            slots: OriginalSlots::Native,
            prep: Vec::new(),
            auxiliary: Vec::new(),
            layouts,
            layout_slots: vec![0],
            source_chips: vec![vec![0]],
            active_sources,
            physical_height: 10,
            claim_count: width,
        },
        claims_tidx: 0,
        preparation,
        messages: Default::default(),
        challenges: Vec::new(),
        queries: Vec::new(),
        pool_rows: Vec::new(),
        opened_eval_demands: Default::default(),
        input_values: Vec::new(),
        grouped_rows: Vec::new(),
        terminal: WhirTerminal {
            evaluations: Vec::new(),
            folds: Vec::new(),
            butterflies: Vec::new(),
            codeword: Vec::new(),
        },
    });
    RecursionRecord::from_raw_parts(vec![proof], None)
}

#[test]
fn bus_check_compact_batch_eq_binds_both_halves() {
    let record = record();
    let prefix = CorePrefixAir(CompactGeometry::APEX, None);
    let eq = CoreBatchEqAir;
    let mut totals = BTreeMap::<Key, F>::new();
    let mut accumulate = |(bad, terms): (usize, Vec<(Key, F)>)| {
        assert_eq!(bad, 0);
        for (key, mult) in terms {
            if [
                CORE_BATCH_EQ_LEAF_SCHEMA,
                CORE_BATCH_EQ_NODE_SCHEMA,
                CORE_BATCH_EQ_CHALLENGE_SCHEMA,
            ]
            .iter()
            .any(|schema| schema.interaction_idx.0 as u32 == key.1[0])
            {
                *totals.entry(key).or_default() += mult;
            }
        }
    };
    let weights = eq.generate_trace(&record);
    for i in 0..weights.stored_height() {
        accumulate(check_row(&eq, &weights.row_slice(i), &[]));
    }
    let blocks = prefix.generate_trace(&record);
    for i in 0..blocks.stored_height() {
        accumulate(check_row(&prefix, &blocks.row_slice(i), &[]));
    }
    assert!(!totals.is_empty());
    assert!(totals.values().all(|m| m.is_zero()));
}
