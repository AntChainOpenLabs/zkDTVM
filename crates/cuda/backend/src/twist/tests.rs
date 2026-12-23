use super::*;
use cuda_kernels::cudart::{memory_pool::CudaMemPool, stream::CudaStream};
use prover_core::engine::{
    raw::{plane_bytes, MatrixId, Packed, PackedBytes},
    twist::PORT_COLUMNS,
    working_set::WorkingSet,
};
use std::sync::Arc;

const WORD_START: usize = PORT_COLUMNS - WORD_LIMBS;
const WRITE_COLUMN: usize = READ_PORTS * PORT_COLUMNS;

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

#[derive(Clone)]
struct EdgeTape {
    inner: Tape,
    samples: Vec<E>,
    force_zero: bool,
}

impl SumcheckTranscript<E> for EdgeTape {
    fn observe(&mut self, value: E) {
        self.inner.observe(value);
    }

    fn sample(&mut self) -> E {
        let mut value = self.inner.sample();
        // eta and three port weights precede the MSB-first time coordinates.
        if self.force_zero && (4..=6).contains(&self.samples.len()) {
            value = E::zero();
        }
        self.samples.push(value);
        value
    }
}

fn check_packed_members(height: usize, edge: bool) {
    const FIRST: usize = 10;

    let members = [(height - 69, 5usize), (height * 3 / 4 + 34, 17)].map(|(stored, salt)| {
        let mut initial = std::array::from_fn(|k| {
            [k, salt, 0xffff - k, 0x8000 + k * salt].map(F::from_canonical_usize)
        });
        initial[0] = [F::zero(); WORD_LIMBS];
        let mut state = initial;
        let mut widths = vec![4u8; FIRST];
        widths.extend((0..MAIN_WIDTH).map(|col| {
            let read_limb = col < WRITE_COLUMN && col % PORT_COLUMNS >= WORD_START;
            if read_limb || col > WRITE_COLUMN {
                2
            } else {
                0
            }
        }));
        let mut bytes = Vec::<u8>::new();
        let offsets = widths
            .iter()
            .map(|&w| {
                let i = bytes.len().next_multiple_of(4);
                bytes.resize(i + plane_bytes(w.into(), stored + 1), 0);
                i
            })
            .collect::<Vec<_>>();
        for row in 0..stored {
            let mut set = |col: usize, v: u16| {
                let i = offsets[FIRST + col];
                if widths[FIRST + col] == 0 {
                    assert!(v < 2);
                    bytes[i + row / 8] |= (v as u8) << (row % 8);
                } else {
                    bytes[i + 2 * row..i + 2 * row + 2].copy_from_slice(&v.to_ne_bytes());
                }
            };
            let dst = (row / 3 + salt) % (REGISTERS - 1) + 1;
            for (p, k) in [dst, row % REGISTERS, dst].into_iter().enumerate() {
                let base = p * PORT_COLUMNS;
                // Exercise a disabled old port with nonzero low selector bits.
                // A disabled nonwriter leaves its observed value unchanged.
                if !(edge && p == 2 && row % 5 == 0 && (8..16).contains(&k)) {
                    set(base + (k >> 4), 1);
                }
                for b in 0..3 {
                    set(base + 4 + b, ((k >> (3 - b)) & 1) as u16);
                }
                set(base + 7, (k & 1) as u16);
                for (i, x) in state[k].iter().enumerate() {
                    set(base + WORD_START + i, x.as_canonical_u32() as u16);
                }
            }
            if row % 5 != 0 {
                set(WRITE_COLUMN, 1);
                state[dst] = [row + salt, 2 * row + salt, 0xffff - row, row ^ 0xaaaa]
                    .map(F::from_canonical_usize);
            }
            for (i, x) in state[dst].iter().enumerate() {
                set(WRITE_COLUMN + 1 + i, x.as_canonical_u32() as u16);
            }
        }
        let packed = Packed {
            id: MatrixId::fresh(),
            bytes: PackedBytes::Owned(Arc::new(bytes)),
            widths,
            offsets,
            stored,
            height,
            lease: None,
            decode: |_| unreachable!(),
        };
        (packed, initial, state)
    });
    let mut references = [19, 29].map(|seed| EdgeTape {
        inner: Tape(E::from_base_fn(|i| F::from_canonical_usize(i + seed)), Vec::new()),
        samples: Vec::new(),
        force_zero: edge && seed == 19,
    });
    let mut actual = references.clone();
    for (tape, (packed, initial, state)) in references.iter_mut().zip(&members) {
        twist::prove_original(height, |r, c| packed.get(r, FIRST + c), initial, state, tape)
            .unwrap();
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
    let inputs = members.each_ref().map(|(packed, initial, state)| TwistInput {
        rows: Rows::Packed(packed),
        initial,
        final_: state,
    });
    d.prove_twist_batch(&inputs, FIRST, &mut actual).unwrap();
    for (tape, reference) in actual.into_iter().zip(references) {
        assert_eq!(tape.inner.1, reference.inner.1);
        assert_eq!(tape.samples, reference.samples);
    }
}

#[test]
fn packed_twist_matches_original() {
    let height = 8192;
    let initial =
        std::array::from_fn(|k| [k, 1, 0xffff - k, 0x8000 + k].map(F::from_canonical_usize));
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
            let base = p * PORT_COLUMNS;
            set(base + (k >> 4), 1);
            for b in 0..3 {
                set(base + 4 + b, ((k >> (3 - b)) & 1) as u16);
            }
            set(base + 7, (k & 1) as u16);
            for (i, x) in state[k].iter().enumerate() {
                set(base + WORD_START + i, x.as_canonical_u32() as u16);
            }
        }
        if row % 5 != 0 {
            set(WRITE_COLUMN, 1);
            state[dst] =
                [row + 3, 2 * row, 0xffff - row, row ^ 0xaaaa].map(F::from_canonical_usize);
        }
        for (i, x) in state[dst].iter().enumerate() {
            set(WRITE_COLUMN + 1 + i, x.as_canonical_u32() as u16);
        }
    }
    let packed = Packed {
        id: MatrixId::fresh(),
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

#[test]
fn packed_twist_offset_padding_and_distinct_members() {
    check_packed_members(8192, false);
}

#[test]
fn packed_twist_minimum_gpu_height() {
    check_packed_members(2 * GRAIN, true);
}

#[test]
fn packed_twist_eight_row_boundary() {
    check_packed_members(16384, true);
    check_packed_members(32768, true);
}
