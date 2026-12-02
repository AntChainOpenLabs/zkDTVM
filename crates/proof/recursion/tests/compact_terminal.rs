//! Terminal AIR acceptance and lookup rejection, without native preflight.
use core::borrow::Borrow;
use p3_field::{AbstractExtensionField, AbstractField, Field, PrimeField32, TwoAdicField};
use p3_matrix::Matrix;
use prover_core::{protocol::COMPACT_NUM_QUERIES, InteractionKind};
use recursion::{
    chips::{
        interaction_full_air::record_check::{check_row, Key},
        interaction_registry::{
            BLAKE_TRANSCRIPT_EVENT_SCHEMA, CORE_PCS_GEOMETRY_SCHEMA, CORE_ROUND_CHALLENGE_SCHEMA,
            CORE_TERMINAL_VALUE_SCHEMA, RANGE_CHECKER_SCHEMA,
        },
        whir::{
            compact::{CompactInventory, CompactRecord, WhirTerminal},
            terminal::{CoreTerminalAir, CoreTerminalGeometryAir, TerminalCols},
        },
        RecursionAirRows,
    },
    dsl::system::{RecursionProgram, RecursionProofRecord, RecursionRecord},
    seal::config::{EF, F},
};
use std::collections::BTreeMap;

fn ext(seed: usize) -> EF {
    EF::from_base_fn(|i| F::from_canonical_usize(seed + 11 * i))
}
fn eval(mut table: Vec<EF>, point: &[EF]) -> EF {
    for &r in point {
        let half = table.len() / 2;
        for i in 0..half {
            table[i] = table[i] + r * (table[i + half] - table[i]);
        }
        table.truncate(half);
    }
    table[0]
}
fn key(id: usize, payload: impl IntoIterator<Item = F>) -> Key {
    (
        InteractionKind::Recursion as u32,
        [id as u32, 0]
            .into_iter()
            .chain(payload.into_iter().map(|v| v.as_canonical_u32()))
            .collect(),
    )
}
fn terminal_key(namespace: usize, stage: usize, index: usize, value: EF) -> Key {
    key(
        CORE_TERMINAL_VALUE_SCHEMA.interaction_idx.0,
        [
            F::from_canonical_usize(namespace),
            F::from_canonical_usize(stage),
            F::from_canonical_usize(index),
        ]
        .into_iter()
        .chain(value.as_base_slice().iter().copied()),
    )
}
fn fixture() -> RecursionRecord {
    let mut proof = RecursionProofRecord::default();
    let table = (0..64).map(|i| ext(13 + 7 * i)).collect::<Vec<_>>();
    let challenges = (0..7).map(|i| ext(5 + 3 * i)).collect::<Vec<_>>();
    proof.whir.compact = Some(CompactRecord {
        original_point: Vec::new(),
        opened_eval_demands: Vec::new(),
        inventory: CompactInventory {
            slots: recursion::chips::whir::compact::OriginalSlots::Native,
            layout_slots: vec![1],
            auxiliary: Vec::new(),
            prep: Vec::new(),
            layouts: vec![pcs::whir::paired::PairedBatchLayout::new(
                pcs::whir::paired::PairedBatchKind::Main,
                &[p3_matrix::Dimensions { width: 1, height: 16 }],
            )
            .unwrap()],
            source_chips: Vec::new(),
            active_sources: Vec::new(),
            physical_height: 7,
            claim_count: 0,
        },
        claims_tidx: 123,
        preparation: pcs::whir::whir_types::WhirPairedPreparation {
            rho: vec![ext(2), ext(4), ext(6)],
            batch_point: vec![ext(8); pcs::whir::paired::COMPACT_BATCH_EQ_BITS],
            point: vec![ext(9); 7],
            blocks: Vec::new(),
            observations: Vec::new(),
            events: pcs::whir::paired::PairedTranscriptLayout::new(0).unwrap(),
            coefficients: BTreeMap::new(),
        },
        messages: Default::default(),
        terminal: WhirTerminal::new(&table, &challenges[1..]),
        challenges,
        queries: (0..COMPACT_NUM_QUERIES).map(|i| (13 * i + 1) % 512).collect(),
        grouped_rows: Vec::new(),
        pool_rows: Vec::new(),
        input_values: Vec::new(),
    });
    RecursionRecord::from_raw_parts(vec![proof], None)
}

fn external(record: &RecursionRecord) -> Vec<(Key, F)> {
    let core = record.proof_records()[0].whir.compact.as_ref().unwrap();
    let table = &core.terminal.evaluations;
    let tidx = core.claims_tidx + core.inventory.transcript(core.queries.len()).terminal_offset;
    let mut out = vec![(
        key(
            CORE_PCS_GEOMETRY_SCHEMA.interaction_idx.0,
            [F::from_canonical_usize(7), F::from_canonical_usize(6), F::from_canonical_usize(tidx)],
        ),
        F::one(),
    )];
    for (stage, &r) in core.challenges[1..].iter().enumerate() {
        out.push((
            key(
                CORE_ROUND_CHALLENGE_SCHEMA.interaction_idx.0,
                [F::from_canonical_usize(stage + 1)]
                    .into_iter()
                    .chain(r.as_base_slice().iter().copied()),
            ),
            F::from_canonical_usize(32 >> stage),
        ));
    }
    for (i, v) in table.iter().enumerate() {
        for (limb, &field) in v.as_base_slice().iter().enumerate() {
            out.push((
                key(
                    BLAKE_TRANSCRIPT_EVENT_SCHEMA.interaction_idx.0,
                    [F::from_canonical_usize(tidx + 5 * i + limb), F::zero(), F::zero(), field],
                ),
                F::one(),
            ));
        }
    }
    out.push((
        terminal_key(
            0,
            6,
            0,
            eval(table.clone(), &core.challenges[1..].iter().rev().copied().collect::<Vec<_>>()),
        ),
        -F::one(),
    ));
    let generator = F::two_adic_generator(8);
    let mut query_counts = vec![0; 4 * table.len()];
    for &query in &core.queries {
        let index = query >> 1;
        query_counts[index] += 1;
        let alpha = generator.exp_u64((index.reverse_bits() >> (usize::BITS - 8)) as u64);
        let point =
            (0..6).rev().map(|bit| EF::from_base(alpha.exp_u64(1 << bit))).collect::<Vec<_>>();
        out.push((terminal_key(1, 6, index, eval(table.clone(), &point)), -F::one()));
    }
    // Absorption, the evaluation tree and the nonterminal FFT stages have
    // fixed demands. The final FFT stage supplies one count per codeword row.
    let intermediate_fft_rows = (table.len().ilog2() - 1) as usize * 2 * table.len();
    let mut byte_counts = BTreeMap::<usize, usize>::new();
    let mut demands = |demand: usize, count: usize| {
        *byte_counts.entry(demand).or_default() += count;
        *byte_counts.entry(COMPACT_NUM_QUERIES - demand).or_default() += count;
    };
    demands(5, table.len());
    demands(0, 2 * table.len() - 1);
    demands(1, table.len() - 1 + 2 * intermediate_fft_rows);
    for count in query_counts {
        demands(count, 1);
    }
    out.extend(byte_counts.into_iter().map(|(byte, count)| {
        (
            (
                InteractionKind::Recursion as u32,
                vec![RANGE_CHECKER_SCHEMA.interaction_idx.0 as u32, byte as u32, 8],
            ),
            F::from_canonical_usize(count),
        )
    }));
    out
}

fn check(record: &RecursionRecord, expected: &[(Key, F)]) -> (usize, usize) {
    let air = CoreTerminalAir;
    let main = air.generate_trace(record);
    let mut residual = BTreeMap::<Key, F>::new();
    let mut gates = 0;
    for i in 0..main.height() {
        let (bad, terms) = check_row(&air, &main.row_slice(i), &[]);
        gates += bad;
        for (key, count) in terms {
            *residual.entry(key).or_default() += count;
        }
    }
    let geometry = CoreTerminalGeometryAir::default();
    let fixed = geometry.generate_preprocessed_trace(&RecursionProgram::default()).unwrap();
    let rom = geometry.generate_trace(record);
    for i in 0..rom.height() {
        let (bad, terms) = check_row(&geometry, &rom.row_slice(i), &fixed.row_slice(i));
        gates += bad;
        for (key, count) in terms {
            *residual.entry(key).or_default() += count;
        }
    }
    for (key, count) in expected {
        *residual.entry(key.clone()).or_default() += *count;
    }
    (gates, residual.values().filter(|v| !v.is_zero()).count())
}

#[test]
fn terminal_air_binds_both_consumers_to_the_absorbed_table() {
    let mut record = fixture();
    let expected = external(&record);
    assert_eq!(check(&record, &expected), (0, 0));
    // Recompute the entire codeword consumer from a changed table, preserving
    // its local arithmetic. Absorption and final sumcheck consumer stay fixed.
    // Only the actual lookup seams reject this internally consistent network.
    let mut proof = record.proof_records()[0].clone();
    let core = proof.whir.compact.as_mut().unwrap();
    let mut changed = core.terminal.evaluations.clone();
    changed[17] += EF::one();
    let other = WhirTerminal::new(&changed, &core.challenges[1..]);
    core.terminal.butterflies = other.butterflies;
    record = RecursionRecord::from_raw_parts(vec![proof], None);
    let (gates, residual) = check(&record, &expected);
    assert_eq!(gates, 0);
    assert!(residual > 0, "one terminal consumer must not use an independent table");
}

#[test]
fn terminal_air_rejects_a_changed_butterfly_output() {
    let record = fixture();
    let air = CoreTerminalAir;
    let mut main = air.generate_trace(&record);
    let width = TerminalCols::<u8>::width();
    let index = main
        .main
        .values
        .chunks_exact(width)
        .position(|row| {
            let q: &TerminalCols<F> = row.borrow();
            q.active == F::one() && q.right_out.iter().any(|v| !v.is_zero())
        })
        .unwrap();
    let row = &mut main.main.values[index * width..(index + 1) * width];
    let q: &mut TerminalCols<F> = core::borrow::BorrowMut::borrow_mut(row);
    q.right_out[3] += F::one();
    // The row carries the geometry authenticated by the separate immutable ROM.
    assert!(check_row(&air, &main.row_slice(index), &[]).0 > 0);
}
