use super::*;
use cuda_kernels::cudart::{memory_pool::CudaMemPool, stream::CudaStream};
use prover_core::engine::{
    raw::{Packed, PackedBytes},
    working_set::WorkingSet,
};
use std::sync::Arc;

#[derive(Clone)]
struct Tape(E, Vec<E>);
impl SumcheckTranscript<E> for Tape {
    fn observe(&mut self, value: E) {
        self.1.push(value);
        self.0 = (self.0 + E::two() + value).cube();
    }
    fn sample(&mut self) -> E {
        self.0 = (self.0 + E::one()).cube();
        self.0
    }
}

#[test]
fn packed_twist_matches_original() {
    let height = 8192;
    let initial = std::array::from_fn(|k| [F::from_canonical_usize(k), F::one()]);
    let mut state = initial;
    let stride = 2 * (height + 1);
    let mut bytes = vec![0; stride * MAIN_WIDTH];
    for row in 0..height {
        let mut set = |col: usize, v: u16| {
            let i = col * stride + row * 2;
            bytes[i..i + 2].copy_from_slice(&v.to_le_bytes());
        };
        let dst = (row / 3 + 1) % REGISTERS;
        for (p, k) in [dst, row % REGISTERS, dst].into_iter().enumerate() {
            let base = p * 10;
            if p != 1 || row % 4 != 0 {
                set(base + k / 8, 1);
            }
            if k & 6 != 0 {
                set(base + 3 + (k & 6) / 2, 1);
            }
            set(base + 7, (k & 1) as u16);
            for (i, x) in state[k].iter().enumerate() {
                set(base + 8 + i, x.as_canonical_u32() as u16);
            }
        }
        if row % 5 != 0 {
            set(30, 1);
            state[dst] = [F::from_canonical_usize(row + 3), F::from_canonical_usize(2 * row)];
        }
        for (i, x) in state[dst].iter().enumerate() {
            set(31 + i, x.as_canonical_u32() as u16);
        }
    }
    let packed = Packed {
        id: prover_core::engine::raw::MatrixId::fresh(),
        bytes: PackedBytes::Owned(Arc::new(bytes)),
        widths: vec![2; MAIN_WIDTH],
        offsets: (0..MAIN_WIDTH).map(|i| i * stride).collect(),
        stored: height,
        height,
        lease: None,
        decode: |_| unreachable!(),
    };
    let mut references = [19, 29]
        .map(|seed| Tape(E::from_base_fn(|i| F::from_canonical_usize(i + seed)), Vec::new()));
    let mut actual = references.clone();
    for tape in &mut references {
        twist::prove_original(height, |r, c| packed.get(r, c), &initial, &state, tape).unwrap();
    }
    let stream = Arc::new(CudaStream::new().unwrap());
    let pool = CudaMemPool::create_perf().unwrap();
    let host = WorkingSet::new(64 << 20);
    let d = Terminal {
        stream: &stream,
        pool: &pool,
        host: &host,
        bytes: 64 << 20,
        multiprocessors: 170,
        gates: None,
        prepared: None,
        companion: None,
    };
    let input = TwistInput { rows: Rows::Packed(&packed), initial: &initial, final_: &state };
    d.prove_twist_batch(&[input.clone(), input], 0, &mut actual).unwrap();
    for (tape, reference) in actual.into_iter().zip(references) {
        assert_eq!(tape.1, reference.1);
    }
}
