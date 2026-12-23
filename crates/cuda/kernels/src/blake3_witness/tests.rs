use super::*;
use p3_field::AbstractField;
use std::borrow::BorrowMut;

#[test]
fn native_compression_spans_match_rows_and_xor_demand() {
    // Small valid spans exercise both writers without constructing the
    // recursive workload at which the production cost model splits.
    let (n, layout) = (11, Layout { heights: [8, 4, 0] });
    let inputs = (0..n as u32)
        .map(|i| {
            (
                CompressionInput {
                    cv: std::array::from_fn(|j| 0x14311429u32.wrapping_mul(i + j as u32 + 1)),
                    block: std::array::from_fn(|j| {
                        0xfbf4a4ebu32.wrapping_mul(3 * i + j as u32 + 1)
                    }),
                    counter: i,
                    block_len: 1 + i as u8 % 64,
                    flags: 64 | i as u8 % 16,
                },
                30 + i,
            )
        })
        .collect::<Vec<_>>();
    let stream = Arc::new(CudaStream::new().unwrap());
    let pool = CudaMemPool::create_perf().unwrap();
    let host = WorkingSet::new(16 << 20);
    let mut xor = XorByteCounts::default();
    let result = write_compressions(
        &inputs,
        layout,
        Some(&mut xor),
        &host,
        COUNTS * 8 + WIDTH * 32 + (WIDTH + 256) * 3,
        0,
        &stream,
        &pool,
    )
    .unwrap();
    let replicas = write_compressions(
        &inputs,
        layout,
        None,
        &host,
        COUNTS * 8 + WIDTH * 32 + (WIDTH + 256) * 3,
        1 << 20,
        &stream,
        &pool,
    )
    .unwrap();
    let mut replicas = replicas.into_iter();
    let mut expected_counts = XorByteCounts::default();
    for ((name, raw), (expected_name, batch, _)) in result.iter().zip(layout.spans(&inputs)) {
        assert_eq!(*name, expected_name);
        let WitnessRows::Host(raw) = raw else { panic!("expected host backing") };
        let matrix = PackedMatrix::from_native(raw, &stream, &pool);
        let values = matrix
            .row_window(0, batch.len(), true, stream.clone(), &pool)
            .values
            .to_host_vec_on(&stream)
            .unwrap();
        let (replica_name, WitnessRows::Resident(replica, ())) = replicas.next().unwrap() else {
            panic!("expected resident replica")
        };
        assert_eq!(replica_name, *name);
        assert_eq!(
            replica
                .row_window(0, batch.len(), true, stream.clone(), &pool)
                .values
                .to_host_vec_on(&stream)
                .unwrap(),
            values
        );
        let dummy =
            CompressionInput { cv: [0; 8], block: [0; 16], counter: 0, block_len: 0, flags: 0 };
        for (i, (input, count)) in batch.iter().copied().chain([(dummy, 0)]).enumerate() {
            let mut row = vec![F::zero(); WIDTH];
            let weight = if i < batch.len() { 1 } else { matrix.total_height - batch.len() };
            blake3_air::blake3::populate(
                row.as_mut_slice().borrow_mut(),
                &input,
                F::from_canonical_u32(count),
                |a, b, p| expected_counts.record_count(a, b, p, weight as u32),
            );
            for (column, value) in row.into_iter().enumerate() {
                assert_eq!(
                    values[column * (batch.len() + 1) + i],
                    value,
                    "{name} row {i} column {column}"
                );
            }
        }
    }
    assert!(replicas.next().is_none());
    assert_eq!(xor.trace::<F>().values, expected_counts.trace::<F>().values);
}

#[test]
fn controller_tiles_and_padding_match_cpu() {
    use blake3_air::transcript::TranscriptInputSource;
    use p3_matrix::Matrix;
    let stream = Arc::new(CudaStream::new().unwrap());
    let pool = CudaMemPool::create_perf().unwrap();
    let host = WorkingSet::new(32 << 20);
    let make = || Sources {
        blocks: &[],
        state: Vec::new(),
        merges: &[],
        input: (0..18)
            .map(|i| {
                let result = i == 17;
                TranscriptInputSource {
                    result,
                    length: 1032,
                    proof_idx: 2,
                    flush_idx: 1,
                    block_idx: if result { 0 } else { i },
                    have_seed: true,
                    total_observations: 250,
                    processed: (16 * i).saturating_sub(8).min(250),
                    observe_start_tidx: 9,
                    old_seed: [23; 32],
                    before_h: [i as u8; 32],
                    after_h: [31; 32],
                    end: if result { 0 } else { ((i + 1) * 64).min(1032) },
                    observed: if result { 0 } else { 3 },
                    fields: if result { [0; 16] } else { [i as u32 + 1; 16] },
                    first_message: if result {
                        [0; 8]
                    } else {
                        std::array::from_fn(|j| {
                            u32::from_le_bytes(std::array::from_fn(|k| (i + 4 * j + k) as u8))
                        })
                    },
                }
            })
            .collect(),
    };
    let mut reference = Demand::default();
    let expected = controllers::cpu(make(), &mut reference);
    // Three rows per transfer. The last tile consists entirely of padding.
    let capacity = (COUNTS + 4096 + 2 * CONSTANT_HEIGHT) * 8
        + 12 * (WIDTHS.into_iter().max().unwrap() + INPUT_WORDS);
    for (resident, collect) in [(0, true), (1 << 20, true), (1 << 20, false)] {
        let mut demand = Demand::default();
        let rows = write_controllers(
            &[make()],
            None,
            collect.then_some(&mut demand),
            &host,
            capacity,
            resident,
            &stream,
            &pool,
        )
        .unwrap();
        for (kind, (actual, cpu)) in rows.into_iter().zip(&expected).enumerate() {
            let matrix = match actual {
                WitnessRows::Host(raw) => {
                    assert_eq!(resident, 0);
                    PackedMatrix::from_native(&raw, &stream, &pool)
                }
                WitnessRows::Resident(matrix, pad) => {
                    assert_ne!(resident, 0);
                    assert_eq!(pad, controllers::padding(kind));
                    matrix
                }
            };
            let n = matrix.rows;
            let values = matrix
                .row_window(0, n, true, stream.clone(), &pool)
                .values
                .to_host_vec_on(&stream)
                .unwrap();
            for c in 0..cpu.width() {
                for r in 0..=n {
                    assert_eq!(values[c * (n + 1) + r], cpu.get(r, c), "kind={kind} c={c} r={r}");
                }
            }
        }
        if !collect {
            continue;
        }
        assert_eq!(demand.constants, reference.constants);
        assert_eq!(demand.xor.native_counts(), reference.xor.native_counts());
        assert_eq!(demand.masks.native_counts(), reference.masks.native_counts());
        let providers = write_providers(demand, &host, 32 << 10, &stream, &pool).unwrap();
        assert!(providers.iter().any(|p| matches!(p, WitnessRows::Host(_))));
        assert!(providers.iter().any(|p| matches!(p, WitnessRows::Resident(..))));
        for (provider, expected) in providers.into_iter().zip([
            reference
                .constants
                .as_flattened()
                .iter()
                .map(|v| v.as_canonical_u32())
                .collect::<Vec<_>>(),
            reference.xor.native_counts().to_vec(),
            reference.masks.native_counts().to_vec(),
        ]) {
            let m = match provider {
                WitnessRows::Host(raw) => PackedMatrix::from_native(&raw, &stream, &pool),
                WitnessRows::Resident(m, pad) => {
                    assert!(pad.iter().all(|v| *v == F::zero()));
                    m
                }
            };
            let values = m
                .row_window(0, m.rows, true, stream.clone(), &pool)
                .values
                .to_host_vec_on(&stream)
                .unwrap();
            let width = expected.len() / m.rows;
            for (i, value) in expected.iter().enumerate() {
                assert_eq!(values[i % width * (m.rows + 1) + i / width].as_canonical_u32(), *value);
            }
            for c in 0..width {
                assert_eq!(values[c * (m.rows + 1) + m.rows], F::zero());
            }
        }
    }
}
