//! Keccak permutation calls bind four state slices to guest RAM. A four-byte offset
//! leaves two 16-bit limbs outside the state at each end.
use super::*;
use crate::bytes::air::u8_range_pair_precompute_lc;
use rv64::native_record::KeccakPermRecord;

const LANES: usize = 25;
const CELLS: usize = LANES + 1;

#[derive(AlignedBorrow)]
#[repr(C)]
struct Row<T> {
    active: T,
    step: [T; 2],
    upper_half: T,
    address: span::Address<T, LANES>,
    before: [[T; 4]; CELLS],
    after: [[T; 8]; CELLS],
}

pub(crate) const WIDTH: usize = size_of::<Row<u8>>();

pub(crate) fn build<AB: NativeAirBuilder>(b: &mut AB) {
    let main = main_row(b.main(), WIDTH);
    let r: &Row<_> = main.as_slice().borrow();
    let live = r.active.clone();
    let upper = r.upper_half.clone();
    span::boolean(b, live.clone());
    b.assert_zero(upper.clone() * (upper.clone() - live.clone()));
    r.address.eval(b, live.clone());
    let mut ptr = register::<AB>(r.address.cell::<AB>(0));
    ptr[0] = ptr[0].clone() + constant::<AB>(4) * upper.clone();
    receive(
        b,
        r.step.clone(),
        SyscallCode::KECCAK_PERMUTE,
        AB::zero_maybe(),
        ptr,
        core::array::from_fn(|_| AB::zero_maybe()),
        live.clone(),
    );

    let after: [[_; 4]; CELLS] = core::array::from_fn(|i| {
        core::array::from_fn(|j| {
            r.after[i][2 * j].clone() + constant::<AB>(256) * r.after[i][2 * j + 1].clone()
        })
    });
    for phase in [0, 24] {
        for slice in 0..4 {
            for (start, weight) in [(0, live.clone() - upper.clone()), (2, upper.clone())] {
                let state = if phase == 0 {
                    (0..LANES)
                        .map(|lane| {
                            let at = start + 4 * lane + slice;
                            r.before[at / 4][at % 4].clone()
                        })
                        .collect()
                } else {
                    crate::precompiles::direct::keccak::linked_bytes(slice, |lane, j| {
                        let at = 2 * start + 8 * lane + j;
                        r.after[at / 8][at % 8].clone()
                    })
                };
                let fields = r
                    .step
                    .iter()
                    .cloned()
                    .chain([constant::<AB>(phase), constant::<AB>(slice as u32)])
                    .chain(state);
                b.request_lookup(
                    constant::<AB>(Relation::KeccakRound as u32),
                    fields,
                    weight,
                    phase == 0,
                );
            }
        }
    }
    for i in 0..CELLS {
        let selected = if i == LANES { upper.clone() } else { live.clone() };
        send_cell(
            b,
            r.step.clone(),
            constant::<AB>(i as u32),
            r.address.cell::<AB>(i),
            WriteKind::SubWrite,
            r.before[i].clone(),
            after[i].clone(),
            selected.clone(),
        );
        for v in r.after[i].chunks_exact(2) {
            u8_range_pair_precompute_lc(b, v[0].clone(), v[1].clone());
            b.send(selected.clone());
        }
    }
    for (i, j) in [(0, 0), (0, 1), (LANES, 2), (LANES, 3)] {
        b.assert_zero(upper.clone() * (after[i][j].clone() - r.before[i][j].clone()));
    }
}

pub fn storage_widths() -> Vec<u8> {
    let mut widths = vec![2; WIDTH];
    widths[core::mem::offset_of!(Row<u8>, after)..].fill(1);
    widths[0] = 1;
    widths[core::mem::offset_of!(Row<u8>, upper_half)] = 1;
    let carry = core::mem::offset_of!(Row<u8>, address) + 3;
    widths[carry..carry + 2 * LANES].fill(1);
    widths
}

#[derive(Clone, Debug)]
pub struct Call {
    step: u32,
    ptr: u64,
    state: [u64; LANES],
    effects: Vec<CellEffect>,
}

impl Call {
    pub fn new(
        step: u32,
        ptr: u64,
        unused: u64,
        read_cell: impl FnMut(u64) -> u64,
    ) -> Result<Self, &'static str> {
        Self::from_capture(step, ptr, unused, None, read_cell)
    }

    pub fn from_capture(
        step: u32,
        ptr: u64,
        unused: u64,
        captured: Option<rv64::native_record::CapturedPermutation>,
        mut read_cell: impl FnMut(u64) -> u64,
    ) -> Result<Self, &'static str> {
        if !ptr.is_multiple_of(4) || unused != 0 {
            return Err("invalid RV64 KECCAK_PERMUTE arguments");
        }
        span::check_span(ptr, 8 * LANES)?;
        let base = ptr & !7;
        let split = ptr & 4 != 0;
        let count = LANES + usize::from(split);
        let before: Vec<u64> = (0..count).map(|i| read_cell(base + 8 * i as u64)).collect();
        let state = core::array::from_fn(|i| {
            if split {
                (before[i] >> 32) | (before[i + 1] << 32)
            } else {
                before[i]
            }
        });
        let output = crate::numeric::permutation_output(state, captured)?;
        let effects = (0..count)
            .map(|i| {
                let after = if !split {
                    output[i]
                } else {
                    let low = if i == 0 { before[i] as u32 } else { (output[i - 1] >> 32) as u32 };
                    let high = if i == LANES { (before[i] >> 32) as u32 } else { output[i] as u32 };
                    u64::from(low) | (u64::from(high) << 32)
                };
                CellEffect {
                    step,
                    address: base + 8 * i as u64,
                    site: i as u16,
                    write_kind: WriteKind::SubWrite,
                    before: before[i],
                    after,
                }
            })
            .collect();
        Ok(Self { step, ptr, state, effects })
    }

    pub fn device_record(&self) -> rv64::witness::KeccakCall {
        let mut record = rv64::witness::KeccakCall {
            address: self.ptr,
            step: self.step,
            count: self.effects.len() as u32,
            ..Default::default()
        };
        for (i, e) in self.effects.iter().enumerate() {
            record.before[i] = e.before;
            record.after[i] = e.after;
        }
        record
    }
    pub fn effects(&self) -> &[CellEffect] {
        &self.effects
    }

    pub fn permutation(&self) -> KeccakPermRecord {
        // The round writer reads only `step` and `state_in`. This controller binds the guest address.
        KeccakPermRecord { step: self.step, addr: 0, state_in: self.state }
    }

    pub fn owned_bytes(&self) -> usize {
        self.effects.capacity() * size_of::<CellEffect>()
    }
}

pub fn trace_chunks(
    chunks: &[&[Call]],
    collect_bytes: bool,
) -> Result<(HostTrace, Option<ByteCounts>), &'static str> {
    let n = chunks.iter().map(|s| s.len()).sum::<usize>();
    if n == 0 || n > (1 << 23) {
        return Err("RV64 Keccak controller trace height");
    }
    let mut bytes = collect_bytes.then(ByteCounts::default);
    let mut values = vec![F::zero(); n.checked_mul(WIDTH).ok_or("RV64 Keccak trace size")?];
    fn fill(values: &mut [F], chunks: &[&[Call]], bytes: &mut impl ByteRecord) {
        for (fields, call) in
            values.chunks_exact_mut(WIDTH).zip(chunks.iter().flat_map(|s| s.iter()))
        {
            let row: &mut Row<F> = fields.borrow_mut();
            row.active = F::one();
            row.upper_half = F::from_bool(call.ptr & 4 != 0);
            row.step = limbs(u64::from(call.step));
            row.address.fill(call.ptr & !7, bytes);
            for (i, event) in call.effects.iter().enumerate() {
                row.before[i] = limbs(event.before);
                row.after[i] = event.after.to_le_bytes().map(F::from_canonical_u8);
                bytes.add_u8_range_checks(&event.after.to_le_bytes());
            }
        }
    }
    if let Some(counts) = &mut bytes {
        fill(&mut values, chunks, counts);
    } else {
        fill(&mut values, chunks, &mut crate::bytes::NoopByteRecord);
    }
    Ok((
        CompressedMatrix::new(
            RowMajorMatrix::new(values, WIDTH),
            PaddingRow::Zero { width: WIDTH },
            n.next_power_of_two(),
        )
        .into(),
        bytes,
    ))
}
