use super::*;
use ::protocol::{
    bus::{BusTuple, HintFrameTuple},
    interaction::native_request::Relation,
};

/// A frame of `length` bytes occupies `ceil(length / 8)` RAM cells.
/// Check the equation limb by limb so the full byte length cannot wrap in the field.
#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct FrameCommon<T> {
    pub guest_step: [T; 2],
    pub length: [T; 2],
    pub total: [T; 2],
    pub padding: [T; 7],
    pub carry: T,
}

pub(super) fn frame_ranges<T: Clone>(q: &FrameCommon<T>) -> [(T, usize); 7] {
    [
        (q.guest_step[0].clone(), 16),
        (q.guest_step[1].clone(), 16),
        (q.total[0].clone(), 16),
        (q.total[1].clone(), 13),
        (q.carry.clone(), 4),
        (q.length[0].clone(), 16),
        (q.length[1].clone(), 15),
    ]
}

pub(super) fn frame_constraints<AB: NativeAirBuilder>(
    b: &mut AB,
    q: &FrameCommon<AB::VarMaybeExt>,
    active: AB::VarMaybeExt,
) {
    for (i, flag) in q.padding.iter().enumerate() {
        b.assert_zero(flag.clone() * (flag.clone() - c::<AB>(1)));
        if i != 0 {
            b.assert_zero(flag.clone() * (c::<AB>(1) - q.padding[i - 1].clone()));
        }
    }
    let [low, high] = q.length.clone();
    b.assert_zero(
        active.clone()
            * (c::<AB>(8) * q.total[0].clone() + c::<AB>(65536)
                - low
                - q.padding.iter().cloned().sum::<AB::VarMaybeExt>()
                - c::<AB>(65536) * q.carry.clone()),
    );
    b.assert_zero(active * (c::<AB>(8) * q.total[1].clone() + q.carry.clone() - c::<AB>(1) - high));
}

pub(super) fn range_denominator<AB: NativeAirBuilder>(
    b: &AB,
    value: AB::VarMaybeExt,
    bits: usize,
) -> AB::VarExt {
    b.lookup_denominator(
        c::<AB>(InteractionKind::Byte as u32),
        [
            c::<AB>(if bits == 16 { ByteOpcode::U16Range } else { ByteOpcode::BitRange } as u32),
            value,
            c::<AB>(0),
            c::<AB>(if bits == 16 { 0 } else { bits as u32 }),
            c::<AB>(0),
        ],
    )
}

pub(super) fn word_denominators<AB: NativeAirBuilder>(
    b: &AB,
    word: &[AB::VarMaybeExt; 8],
) -> Vec<AB::VarExt> {
    word.chunks_exact(2)
        .map(|pair| {
            b.lookup_denominator(
                c::<AB>(InteractionKind::Byte as u32),
                [
                    c::<AB>(ByteOpcode::U8Range as u32),
                    c::<AB>(0),
                    c::<AB>(0),
                    pair[0].clone(),
                    pair[1].clone(),
                ],
            )
        })
        .collect()
}

pub(super) fn fill_common(q: &mut FrameCommon<F>, guest_step: u32, length: u32) {
    let total = u64::from(length).div_ceil(8);
    q.guest_step = limbs(guest_step);
    q.length = limbs(length);
    q.total = limbs(total as u32);
    let padding = (8 * total - u64::from(length)) as usize;
    q.padding = core::array::from_fn(|i| F::from_bool(i < padding));
    let carry =
        (8 * (total as i64 & 65535) - i64::from(length & 65535) - padding as i64) / 65536 + 1;
    q.carry = F::from_canonical_u32(carry as u32);
}

pub(super) fn record_ranges(
    ranges: impl IntoIterator<Item = (F, usize)>,
    bytes: &mut impl ByteRecord,
) {
    for (value, bits) in ranges {
        if bits == 16 {
            bytes.add_u16_range_check(value.as_u32() as u16);
        } else {
            bytes.add_bit_range_check(value.as_u32() as u16, bits as u8);
        }
    }
}

#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct FrameCols<T> {
    pub active: T,
    pub common: FrameCommon<T>,
    pub pointer: [T; 3],
    pub start: [T; 3],
    pub empty: IsZeroOperation<T>,
    pub nonempty: T,
}

pub const FRAME_WIDTH: usize = size_of::<FrameCols<u8>>();

pub(super) fn address_limbs(address: u64) -> [u16; 3] {
    core::array::from_fn(|i| (address >> (16 * i)) as u16)
}

#[derive(Clone, Copy)]
pub struct FrameAir;
impl<F: Field> BaseAir<F> for FrameAir {
    fn width(&self) -> usize {
        FRAME_WIDTH
    }
}

impl<AB: NativeAirBuilder> NativeAir<AB> for FrameAir {
    fn width(&self) -> usize {
        FRAME_WIDTH
    }
    fn required_max_beta_power(&self) -> usize {
        17
    }
    fn build(&self, b: &mut AB) {
        {
            let main = b.main().to_vec();
            let q: &FrameCols<AB::VarMaybeExt> = main.as_slice().borrow();
            for (value, bits) in frame_ranges(&q.common) {
                b.retain_precomputed(range_denominator(b, value, bits));
            }
            // InputCalls checks four-byte alignment even for empty reads.
            // Nonempty frames also require an eight-byte-aligned cell address.
            let inv8: AB::VarMaybeExt = AB::F::from_canonical_u8(8).inverse().into();
            b.retain_precomputed(range_denominator(b, q.pointer[0].clone() * inv8, 13));
        }
        {
            let main = b.project_columns((0..FRAME_WIDTH).map(RowColumn::Main));
            let row = main.row_slice(0);
            let q: &FrameCols<AB::VarMaybeExt> = row.as_ref().borrow();
            for _ in 0..frame_ranges(&q.common).len() {
                b.send(q.active.clone());
            }
            b.send(q.nonempty.clone());
        }
        {
            let main = b.project_columns((0..FRAME_WIDTH).map(RowColumn::Main));
            let row = main.row_slice(0);
            let q: &FrameCols<AB::VarMaybeExt> = row.as_ref().borrow();
            b.assert_zero(q.active.clone() * (q.active.clone() - c::<AB>(1)));
            let frame = HintFrameTuple {
                step: q.common.guest_step.clone(),
                pointer: q.pointer.clone(),
                length: q.common.length.clone(),
            };
            b.retain_global_request(
                Relation::HintFrame,
                frame.fields().collect(),
                q.active.clone(),
                true,
            );
            let edge = |offset: &[AB::VarMaybeExt; 2], address: [AB::VarMaybeExt; 3]| {
                q.common
                    .guest_step
                    .iter()
                    .chain(&q.common.length)
                    .chain(&q.common.total)
                    .chain(offset)
                    .cloned()
                    .chain(address)
                    .collect()
            };
            let zero = [c::<AB>(0), c::<AB>(0)];
            b.retain_request_pair(
                Relation::HintFrameEdge,
                edge(&zero, q.start.clone()),
                edge(&q.common.total, core::array::from_fn(|_| c::<AB>(0))),
                q.active.clone(),
                false,
            );
            frame_constraints(b, &q.common, q.active.clone());
            is_zero_op_gate_constraints(
                b,
                scalar(&q.common.total),
                q.empty.inverse.clone(),
                q.empty.result.clone(),
                q.active.clone(),
            );
            b.assert_zero(q.empty.result.clone() * (c::<AB>(1) - q.active.clone()));
            b.assert_eq(q.nonempty.clone(), q.active.clone() - q.empty.result.clone());
            for i in 0..3 {
                b.assert_eq(q.start[i].clone(), q.nonempty.clone() * q.pointer[i].clone());
            }
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub struct Frame {
    pub guest_step: u32,
    pub pointer: u64,
    pub length: u32,
}

impl Frame {
    /// Empty frames only require four-byte alignment. For nonempty frames,
    /// check every occupied cell fits in the 48-bit address space.
    pub fn validate(&self) -> Result<(), &'static str> {
        if u64::from(self.length) > abi::consts::MAX_HINT_FRAME_BYTES
            || !self.pointer.is_multiple_of(4)
        {
            return Err("invalid hint frame length or alignment");
        }
        if self.length != 0 {
            let last_offset = u64::from(self.length.div_ceil(8) - 1) * 8;
            if self.pointer < 32
                || !self.pointer.is_multiple_of(8)
                || self.pointer.checked_add(last_offset).is_none_or(|last| last >= 1 << 48)
            {
                return Err("hint frame outside aligned 48-bit RAM");
            }
        }
        Ok(())
    }
}

impl FrameAir {
    pub fn trace(
        &self,
        frames: &[Frame],
        bytes: &mut impl ByteRecord,
    ) -> Result<CompressedMatrix<F>, &'static str> {
        if frames.len() > 1 << LOG_CAPACITY {
            return Err("Input frame capacity");
        }
        for frame in frames {
            frame.validate()?;
        }
        let mut values = vec![F::zero(); frames.len() * FRAME_WIDTH];
        for (row, frame) in values.chunks_exact_mut(FRAME_WIDTH).zip(frames) {
            let q: &mut FrameCols<F> = row.borrow_mut();
            q.active = F::one();
            fill_common(&mut q.common, frame.guest_step, frame.length);
            q.pointer = address_limbs(frame.pointer).map(F::from_canonical_u16);
            q.empty.populate(frame.length.div_ceil(8));
            q.nonempty = F::from_bool(frame.length != 0);
            if frame.length != 0 {
                q.start = q.pointer;
                bytes.add_bit_range_check((frame.pointer as u16) / 8, 13);
            }
            record_ranges(frame_ranges(&q.common), bytes);
        }
        Ok(CompressedMatrix::new(
            RowMajorMatrix::new(values, FRAME_WIDTH),
            PaddingRow::Zero { width: FRAME_WIDTH },
            frames.len().max(1).next_power_of_two(),
        ))
    }
}

#[test]
fn frame_span_includes_the_last_partial_cell() {
    let valid = |pointer, length| Frame { guest_step: 1, pointer, length }.validate().is_ok();
    let last_cell = (1u64 << 48) - 8;
    assert!(valid(4, 0));
    assert!(!valid(2, 0));
    for len in [1, 4, 7, 8, 9] {
        assert!(!valid(36, len));
        assert!(valid((1u64 << 32) - 8, len));
        assert_eq!(valid(last_cell, len), len <= 8);
    }
    assert!(!valid(u64::MAX - 7, 9));
    let max_length = abi::consts::MAX_HINT_FRAME_BYTES as u32;
    assert!(valid(32, max_length));
    assert!(!valid(32, max_length + 1));
}
