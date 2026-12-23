use super::*;
use ::protocol::{
    bus::{BusTuple, RamEffectTuple},
    interaction::native_request::Relation,
};

const ADDRESS_LOWER_BOUND: [u16; 3] = [31, 0, 0];
pub const WORDS_PER_SEGMENT: usize = 16;
pub const WORDS_LOG_CAPACITY: usize = 19;
pub const WORDS_NAME: &str = "InputWords";

/// Number of eight-byte cells that fit in this segment without crossing a 64 KiB page.
pub fn word_segment_len(address: u64, remaining: usize) -> usize {
    let cells_in_page = (usize::from(u16::MAX - address as u16) / 8) + 1;
    remaining.min(cells_in_page).min(WORDS_PER_SEGMENT)
}

/// A row owns consecutive offsets and addresses in one frame. The frame
/// lookup carries only the row's two endpoints. The terminal edge drops the
/// address, so the last legal word need not have an in-range successor.
#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct WordCols<T> {
    pub active: T,
    pub common: FrameCommon<T>,
    pub offset: [T; 2],
    pub next: [T; 2],
    pub slack: [T; 2],
    pub last: T,
    pub address: [T; 3],
    pub after_address: [T; 3],
    pub address_carry: [T; 2],
    pub live: [T; WORDS_PER_SEGMENT],
    pub values: [[T; 4]; WORDS_PER_SEGMENT],
    pub tail_bytes: [T; 8],
    pub minimum: FieldLtU16<T, Length<2>>,
}

pub const WORD_WIDTH: usize = size_of::<WordCols<u8>>();
const _: () = assert!(WORD_WIDTH == 121);

fn word_ranges<T: Clone>(q: &WordCols<T>) -> impl Iterator<Item = (T, usize)> + '_ {
    frame_ranges(&q.common).into_iter().chain(
        [&q.offset, &q.next, &q.slack]
            .into_iter()
            .flat_map(|pair| [(pair[0].clone(), 16), (pair[1].clone(), 13)]),
    )
}

#[derive(Clone, Copy)]
pub struct WordsAir;
impl<F: Field> BaseAir<F> for WordsAir {
    fn width(&self) -> usize {
        WORD_WIDTH
    }
}

impl<AB: NativeAirBuilder> NativeAir<AB> for WordsAir {
    fn width(&self) -> usize {
        WORD_WIDTH
    }
    fn required_max_beta_power(&self) -> usize {
        17
    }
    fn build(&self, b: &mut AB) {
        let main = b.main().to_vec();
        let q: &WordCols<AB::VarMaybeExt> = main.as_slice().borrow();
        let one = c::<AB>(1);
        let active = q.active.clone();
        let nonlast = active.clone() - q.last.clone();
        let words = q.live.iter().cloned().sum::<AB::VarMaybeExt>();
        let last_lo = q.address[0].clone() + c::<AB>(8) * (words.clone() - active.clone());
        let edge = |offset, address| {
            q.common
                .guest_step
                .iter()
                .chain(&q.common.length)
                .chain(&q.common.total)
                .chain(offset)
                .chain(address)
                .cloned()
                .collect()
        };
        b.retain_request_pair(
            Relation::HintFrameEdge,
            edge(&q.next, &q.after_address),
            edge(&q.offset, &q.address),
            active.clone(),
            false,
        );
        for (i, (value, live)) in q.values.iter().zip(&q.live).enumerate() {
            let tuple = RamEffectTuple {
                step: q.common.guest_step.clone(),
                site: c::<AB>(0),
                address: [
                    q.address[0].clone() + c::<AB>((8 * i) as u32),
                    q.address[1].clone(),
                    q.address[2].clone(),
                ],
                operation: c::<AB>(rv64::witness::HINT_KIND.into()),
                before: core::array::from_fn(|_| c::<AB>(0)),
                after: value.clone(),
            };
            b.retain_global_request(
                Relation::HintImport,
                tuple.fields().collect(),
                live.clone(),
                false,
            );
        }
        let ranges = word_ranges(q)
            .chain([(last_lo, 16)])
            .chain(q.address.iter().chain(&q.after_address).map(|x| (x.clone(), 16)));
        for (value, bits) in ranges {
            let opcode = if bits == 16 { ByteOpcode::U16Range } else { ByteOpcode::BitRange };
            let d = range_denominator(b, value, bits);
            b.byte_lookup_opcodes(d, &[opcode], active.clone(), true);
        }
        for (word, live) in q.values.iter().zip(&q.live) {
            for value in word {
                let d = range_denominator(b, value.clone(), 16);
                b.byte_lookup_opcodes(d, &[ByteOpcode::U16Range], live.clone(), true);
            }
        }
        for d in word_denominators(b, &q.tail_bytes) {
            b.byte_lookup_opcodes(d, &[ByteOpcode::U8Range], q.last.clone(), true);
        }
        q.minimum.precompute(b);
        for _ in 0..2 {
            b.send(active.clone());
        }
        for flag in [active.clone(), q.last.clone()]
            .into_iter()
            .chain(q.address_carry.iter().cloned())
            .chain(q.live.iter().cloned())
        {
            b.assert_zero(flag.clone() * (flag - one.clone()));
        }
        frame_constraints(b, &q.common, q.active.clone());
        b.assert_eq(q.live[0].clone(), q.active.clone());
        for live in q.live.windows(2) {
            b.assert_zero(live[1].clone() * (c::<AB>(1) - live[0].clone()));
        }
        b.assert_zero(q.last.clone() * (one.clone() - active.clone()));
        b.assert_zero(active.clone() * (scalar(&q.offset) + words.clone() - scalar(&q.next)));
        b.assert_zero(
            active.clone()
                * (scalar(&q.common.total) - scalar(&q.next) - nonlast.clone() - scalar(&q.slack)),
        );
        b.assert_zero(q.last.clone() * scalar(&q.slack));
        let mut delta = c::<AB>(8) * words;
        for i in 0..3 {
            let out = q.address_carry.get(i).cloned().unwrap_or_else(AB::zero_maybe);
            b.assert_zero(
                nonlast.clone()
                    * (q.address[i].clone() + delta
                        - q.after_address[i].clone()
                        - c::<AB>(65536) * out.clone()),
            );
            b.assert_zero(q.last.clone() * q.after_address[i].clone());
            delta = out;
        }
        for limb in 0..4 {
            let selected = q
                .values
                .iter()
                .enumerate()
                .map(|(slot, word)| {
                    let next = q.live.get(slot + 1).cloned().unwrap_or_else(AB::zero_maybe);
                    (q.live[slot].clone() - next) * word[limb].clone()
                })
                .sum::<AB::VarMaybeExt>();
            let split =
                q.tail_bytes[2 * limb].clone() + c::<AB>(256) * q.tail_bytes[2 * limb + 1].clone();
            b.assert_zero(q.last.clone() * (selected - split));
        }
        for (i, flag) in q.common.padding.iter().enumerate() {
            b.assert_zero(flag.clone() * q.tail_bytes[7 - i].clone());
        }
        q.minimum.eval(b, &ADDRESS_LOWER_BOUND.map(|v| c::<AB>(v.into())), &q.address, active);
    }
}

#[derive(Clone, Copy)]
pub struct InputWord {
    pub frame: Frame,
    pub offset: u32,
    pub address: u64,
    pub value: u64,
}

impl WordsAir {
    pub fn trace(
        &self,
        words: &[InputWord],
        bytes: Option<&mut rv64::byte::ByteCounts>,
    ) -> Result<CompressedMatrix<F>, &'static str> {
        const ROWS_PER_BATCH: usize = 128;

        let segments = Self::segments(words)?;
        let mut values = vec![F::zero(); segments.len() * WORD_WIDTH];
        let grain = ROWS_PER_BATCH * WORD_WIDTH;
        if let Some(bytes) = bytes {
            crate::bytes::try_fill_rows(
                bytes,
                &mut values,
                &segments,
                grain,
                ROWS_PER_BATCH,
                |delta, (_, (rows, group))| -> Result<(), &'static str> {
                    Self::fill(rows, group, delta);
                    Ok(())
                },
            )?;
        } else {
            use p3_maybe_rayon::prelude::*;
            values.par_chunks_mut(grain).zip(segments.par_chunks(ROWS_PER_BATCH)).for_each(
                |(rows, group)| Self::fill(rows, group, &mut crate::bytes::NoopByteRecord),
            );
        }
        Ok(Self::matrix(values, segments.len()))
    }

    fn segments(words: &[InputWord]) -> Result<Vec<&[InputWord]>, &'static str> {
        let segments = words
            .chunk_by(|left, right| {
                left.frame == right.frame
                    && left.offset.checked_add(1) == Some(right.offset)
                    && left.address.checked_add(8) == Some(right.address)
            })
            .flat_map(|mut run| {
                std::iter::from_fn(move || {
                    let first = run.first()?;
                    let (segment, rest) = run.split_at(word_segment_len(first.address, run.len()));
                    run = rest;
                    Some(segment)
                })
            })
            .collect::<Vec<_>>();
        if segments.len() > 1 << WORDS_LOG_CAPACITY {
            return Err("Input segment capacity");
        }
        // Validate the whole packet before publishing any Byte demand.
        for segment in &segments {
            let first = &segment[0];
            first.frame.validate()?;
            let total = first.frame.length.div_ceil(8);
            let next = first
                .offset
                .checked_add(segment.len() as u32)
                .filter(|&next| next <= total)
                .ok_or("Input segment offset")?;
            if first.frame.pointer.checked_add(u64::from(first.offset) * 8) != Some(first.address) {
                return Err("Input segment address disagrees with frame offset");
            }
            let tail_bytes = first.frame.length as usize % 8;
            if next == total
                && tail_bytes != 0
                && segment.last().unwrap().value >> (8 * tail_bytes) != 0
            {
                return Err("nonzero hint frame padding");
            }
        }
        Ok(segments)
    }

    fn fill(rows: &mut [F], segments: &[&[InputWord]], bytes: &mut impl ByteRecord) {
        for (row, segment) in rows.chunks_exact_mut(WORD_WIDTH).zip(segments) {
            let first = &segment[0];
            let total = first.frame.length.div_ceil(8);
            let count = segment.len() as u32;
            let next = first.offset + count;
            let q: &mut WordCols<F> = row.borrow_mut();
            q.active = F::one();
            fill_common(&mut q.common, first.frame.guest_step, first.frame.length);
            q.offset = limbs(first.offset);
            q.next = limbs(next);
            let nonlast = u32::from(next != total);
            q.slack = limbs(total - next - nonlast);
            q.last = F::from_bool(next == total);
            let address = address_limbs(first.address);
            q.address = address.map(F::from_canonical_u16);
            let last_address_low = u32::from(first.address as u16) + 8 * (count - 1);
            bytes.add_u16_range_check(last_address_low as u16);
            for (i, word) in segment.iter().enumerate() {
                q.live[i] = F::one();
                let limbs = core::array::from_fn(|j| (word.value >> (16 * j)) as u16);
                q.values[i] = limbs.map(F::from_canonical_u16);
                for limb in limbs {
                    bytes.add_u16_range_check(limb);
                }
            }
            let mut after = [0; 3];
            if nonlast != 0 {
                // The full span is already checked, including the next live cell.
                after = address_limbs(first.address + u64::from(8 * count));
                q.after_address = after.map(F::from_canonical_u16);
                q.address_carry = core::array::from_fn(|i| F::from_bool(after[i] < address[i]));
            } else {
                let tail = segment.last().unwrap().value.to_le_bytes();
                q.tail_bytes = tail.map(F::from_canonical_u8);
                bytes.add_u8_range_checks(&tail);
            }
            q.minimum.populate(&ADDRESS_LOWER_BOUND, &address, bytes);
            record_ranges(word_ranges(q), bytes);
            for limb in address.into_iter().chain(after) {
                bytes.add_u16_range_check(limb);
            }
        }
    }

    fn matrix(values: Vec<F>, count: usize) -> CompressedMatrix<F> {
        CompressedMatrix::new(
            RowMajorMatrix::new(values, WORD_WIDTH),
            PaddingRow::Zero { width: WORD_WIDTH },
            count.max(1).next_power_of_two(),
        )
    }
}
