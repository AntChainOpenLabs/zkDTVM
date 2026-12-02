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
        &mut xor,
        &host,
        COUNTS * 8 + WIDTH * 32 + (WIDTH + 256) * 3,
        0,
        &stream,
        &pool,
    )
    .unwrap();
    let mut expected_counts = XorByteCounts::default();
    for ((name, raw), (expected_name, batch, _)) in result.iter().zip(layout.spans(&inputs)) {
        assert_eq!(*name, expected_name);
        let CompressionRows::Host(raw) = raw else { panic!("expected host backing") };
        let matrix = PackedMatrix::from_native(raw, &stream, &pool);
        let values = matrix
            .row_window(0, batch.len(), true, stream.clone(), &pool)
            .values
            .to_host_vec_on(&stream)
            .unwrap();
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
    assert_eq!(xor.trace::<F>().values, expected_counts.trace::<F>().values);
}
