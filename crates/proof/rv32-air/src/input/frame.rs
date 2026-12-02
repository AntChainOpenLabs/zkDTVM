use super::*;
use ::protocol::{
    bus::{BusTuple, HintFrameTuple},
    interaction::native_request::Relation,
};

/// The ceil(length/4) relation is an integer limb equation. Reducing a full
/// u32 length through F would also admit values shifted by the field order.
#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct FrameCommon<T> {
    pub guest_step: [T; 2],
    pub length: [T; 2],
    pub total: [T; 2],
    pub padding: [T; 3],
    pub carry: T,
}
pub(super) fn frame_ranges<T: Clone>(q: &FrameCommon<T>) -> Vec<(T, usize)> {
    vec![
        (q.guest_step[0].clone(), 16),
        (q.guest_step[1].clone(), 16),
        (q.total[0].clone(), 16),
        (q.total[1].clone(), 13),
        (q.carry.clone(), 3),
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
            * (c::<AB>(4) * q.total[0].clone() + c::<AB>(65536)
                - low
                - q.padding.iter().cloned().sum::<AB::VarMaybeExt>()
                - c::<AB>(65536) * q.carry.clone()),
    );
    b.assert_zero(active * (c::<AB>(4) * q.total[1].clone() + q.carry.clone() - c::<AB>(1) - high));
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
    word: &Word<AB::VarMaybeExt>,
) -> Vec<AB::VarExt> {
    word.0
        .chunks_exact(2)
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
    let total = u64::from(length).div_ceil(4);
    q.guest_step = limbs(guest_step);
    q.length = limbs(length);
    q.total = limbs(total as u32);
    let padding = (4 * total - u64::from(length)) as usize;
    q.padding = core::array::from_fn(|i| F::from_bool(i < padding));
    let carry =
        (4 * (total as i64 & 65535) - i64::from(length & 65535) - padding as i64) / 65536 + 1;
    q.carry = F::from_canonical_u32(carry as u32);
}
pub(super) fn record_frame_ranges(q: &FrameCommon<F>, bytes: &mut impl ByteRecord) {
    for (value, bits) in frame_ranges(q) {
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
    pub pointer: Word<T>,
    pub start: Word<T>,
    pub quarter: T,
    pub empty: IsZeroOperation<T>,
    pub nonempty: T,
    pub last_word_address: T,
}
pub(super) const LAST_WORD: u32 = abi::consts::GUEST_MEMORY_LIMIT as u32;

pub(super) fn pointer_limbs<AB: NativeAirBuilder>(
    address: &Word<AB::VarMaybeExt>,
) -> [AB::VarMaybeExt; 2] {
    core::array::from_fn(|i| address[2 * i].clone() + c::<AB>(256) * address[2 * i + 1].clone())
}

pub(super) fn constrain_last_word<AB: NativeAirBuilder>(
    builder: &mut AB,
    [low, high]: [AB::VarMaybeExt; 2],
    last_word: AB::VarMaybeExt,
    active: AB::VarMaybeExt,
) {
    builder.assert_zero(last_word.clone() * (active - last_word.clone()));
    // The highest legal word starts exactly at the field's last page boundary.
    builder.assert_zero(last_word.clone() * low);
    builder.assert_zero(last_word * (high - c::<AB>(LAST_WORD >> 16)));
}

pub const FRAME_WIDTH: usize = size_of::<FrameCols<u8>>();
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
            for (value, bits) in frame_ranges(&q.common).into_iter().chain([(q.quarter.clone(), 6)])
            {
                b.retain_precomputed(range_denominator(b, value, bits));
            }
            for denominator in word_denominators(b, &q.pointer) {
                b.retain_precomputed(denominator);
            }
            let [_, high] = pointer_limbs::<AB>(&q.pointer);
            precompute_pointer_high(b, high - q.last_word_address.clone());
        }
        {
            let main = b.project_columns((0..FRAME_WIDTH).map(RowColumn::Main));
            let row = main.row_slice(0);
            let q: &FrameCols<AB::VarMaybeExt> = row.as_ref().borrow();
            for _ in 0..frame_ranges(&q.common).len() + 3 {
                b.send(q.active.clone());
            }
            b.send(q.nonempty.clone());
            b.send(q.nonempty.clone());
        }
        {
            let main = b.project_columns((0..FRAME_WIDTH).map(RowColumn::Main));
            let row = main.row_slice(0);
            let q: &FrameCols<AB::VarMaybeExt> = row.as_ref().borrow();
            b.assert_zero(q.active.clone() * (q.active.clone() - c::<AB>(1)));
            let frame = HintFrameTuple {
                step: q.common.guest_step.clone(),
                pointer: pointer_limbs::<AB>(&q.pointer),
                length: q.common.length.clone(),
            };
            b.retain_global_request(
                Relation::HintFrame,
                frame.fields().collect(),
                q.active.clone(),
                true,
            );
            let edge = |offset: &[AB::VarMaybeExt; 2], address: [AB::VarMaybeExt; 2]| {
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
                edge(&zero, pointer_limbs::<AB>(&q.start)),
                edge(&q.common.total, zero.clone()),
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
            b.assert_zero(
                q.active.clone() * (q.pointer[0].clone() - c::<AB>(4) * q.quarter.clone()),
            );
            for i in 0..4 {
                b.assert_eq(q.start[i].clone(), q.nonempty.clone() * q.pointer[i].clone());
            }
            constrain_last_word(
                b,
                pointer_limbs::<AB>(&q.pointer),
                q.last_word_address.clone(),
                q.nonempty.clone(),
            );
        }
    }
}
#[derive(Clone, Copy, Eq, PartialEq)]
pub struct Frame {
    pub guest_step: u32,
    pub pointer: u32,
    pub length: u32,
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
        let mut values = vec![F::zero(); frames.len() * FRAME_WIDTH];
        for (row, frame) in values.chunks_exact_mut(FRAME_WIDTH).zip(frames) {
            let q: &mut FrameCols<F> = row.borrow_mut();
            q.active = F::one();
            fill_common(&mut q.common, frame.guest_step, frame.length);
            q.pointer = frame.pointer.into();
            q.quarter = F::from_canonical_u8((frame.pointer as u8) / 4);
            q.empty.populate(frame.length.div_ceil(4));
            q.nonempty = F::from_bool(frame.length != 0);
            if frame.length != 0 {
                q.start = q.pointer;
                q.last_word_address = F::from_bool(frame.pointer == LAST_WORD);
                record_pointer_high(
                    bytes,
                    (frame.pointer >> 16) as u16 - u16::from(frame.pointer == LAST_WORD),
                );
            }
            record_frame_ranges(&q.common, bytes);
            bytes.add_u8_range_checks(&frame.pointer.to_le_bytes());
            bytes.add_bit_range_check(u16::from(frame.pointer as u8 / 4), 6);
        }
        Ok(CompressedMatrix::new(
            RowMajorMatrix::new(values, FRAME_WIDTH),
            PaddingRow::Zero { width: FRAME_WIDTH },
            frames.len().max(1).next_power_of_two(),
        ))
    }
}
