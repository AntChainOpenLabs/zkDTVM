//! Byte-for-byte parity test between CUDA `blake2f_witness.cu` and CPU `blake2f_round_cpu_reference`,
//! covering full 10-round rows, truncated tail rows (`delta < 10`), multi-segment calls (> 64 rows),
//! exact Facts byte counts and identical planes without counting.

use cuda_backend::device::Device;
use prover::diagnostics::blake2f_round_cpu_reference;
use prover_core::engine::working_set::WorkingSet;

#[test]
fn blake2f_gpu_witness_matches_cpu_byte_for_byte() {
    let make_call = |step: u32, seed: u64, rounds: u32| -> (u32, [u64; 16], [u64; 16], u32) {
        let v: [u64; 16] = core::array::from_fn(|i| {
            0x6a09e667f3bcc908u64
                .wrapping_add((i as u64).wrapping_mul(0x9e3779b97f4a7c15))
                .wrapping_add(seed)
        });
        let m: [u64; 16] = core::array::from_fn(|i| {
            0x0123456789abcdefu64
                .wrapping_mul((i as u64) + 1)
                .wrapping_add(0xfeedfacecafebeef ^ seed)
        });
        (step, v, m, rounds)
    };

    // Mixed workload: single tail rows (delta=1, 9), exact single full row (10),
    // 1 full + tail (12), exact 64-row segment (640), 1 full + 1 partial segment (647),
    // 2 full + partial segment with step > 65535 (1303).
    let calls = vec![
        make_call(17, 1, 1),
        make_call(29, 2, 9),
        make_call(41, 3, 10),
        make_call(53, 4, 12),
        make_call(77, 5, 640),
        make_call(101, 6, 647),
        make_call(0x0003_1234, 7, 1303),
    ];

    let (segments, total_rows, widths, cpu_bytes, cpu_bins) =
        blake2f_round_cpu_reference(&calls).expect("CPU Blake2fRound reference");

    // Independently restart from each captured state, including for the third segment.
    let mut actual = segments.iter();
    let mut offset = 0;
    for &(step, initial, message, rounds) in &calls {
        let rows = rounds.div_ceil(10);
        for row in (0..rows).step_by(64) {
            let segment = actual.next().unwrap();
            let mut expected = initial;
            if row != 0 {
                abi::blake2f::compress_rounds(&mut expected, &message, row * 10);
            }
            let length = (rows - row).min(64);
            let delta = if row + length == rows { (rounds - 1) % 10 + 1 } else { 10 };
            assert_eq!(segment.step, step);
            assert_eq!(segment.v_start, expected);
            assert_eq!(segment.m, message);
            assert_eq!(segment.row_offset, offset + row);
            assert_eq!(u32::from(segment.round_blk), row);
            assert_eq!(u32::from(segment.row_count), length);
            assert_eq!(u32::from(segment.last_delta), delta);
        }
        offset += rows;
    }
    assert!(actual.next().is_none());

    let device = Device::new(0, WorkingSet::new(16usize << 30)).expect("CUDA single device");

    // 1. Facts pass (count_bytes = true): exact byte-for-byte plane parity + exact ByteCounts.
    let (gpu_bytes, gpu_bins) = device
        .blake2f_witness_to_host_for_test(&segments, total_rows, widths.clone(), true)
        .expect("GPU Blake2fRound facts pass");
    assert_eq!(gpu_bytes.len(), cpu_bytes.len(), "packed plane byte length mismatch");
    if gpu_bytes != cpu_bytes {
        let first = gpu_bytes.iter().zip(&cpu_bytes).position(|(a, b)| a != b).unwrap();
        panic!(
            "GPU vs CPU packed bytes mismatch at byte offset {first}: gpu={} cpu={}",
            gpu_bytes[first], cpu_bytes[first]
        );
    }
    assert_eq!(gpu_bins.unwrap(), cpu_bins, "GPU vs CPU ByteCounts mismatch");

    let (replay_bytes, replay_bins) = device
        .blake2f_witness_to_host_for_test(&segments, total_rows, widths, false)
        .expect("GPU Blake2fRound replay pass");
    assert_eq!(replay_bytes, cpu_bytes, "Replay packed bytes mismatch");
    assert!(replay_bins.is_none());
}
