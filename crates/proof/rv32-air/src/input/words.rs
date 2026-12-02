use super::*;
use ::protocol::{
    bus::{BusTuple, RamEffectTuple},
    interaction::native_request::Relation,
};

pub const WORDS_PER_SEGMENT: usize = 16;
pub const WORDS_LOG_CAPACITY: usize = 19;
pub const WORDS_NAME: &str = "InputWords";

/// Maximum number of consecutive word addresses in this segment's 64 KiB page.
pub fn word_segment_len(address: u32, remaining: usize) -> usize {
    let in_page = (usize::from(u16::MAX - address as u16) / 4) + 1;
    remaining.min(in_page).min(WORDS_PER_SEGMENT)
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
    pub address: [T; 2],
    pub after_address: [T; 2],
    pub address_carry: T,
    pub live: [T; WORDS_PER_SEGMENT],
    pub values: [[T; 2]; WORDS_PER_SEGMENT],
    pub tail_bytes: Word<T>,
    pub last_word_address: T,
    pub minimum: FieldLtU16<T, Length<1>>,
}
pub const WORD_WIDTH: usize = size_of::<WordCols<u8>>();
const _: () = assert!(WORD_WIDTH == 78);

fn word_ranges<T: Clone>(q: &WordCols<T>) -> Vec<(T, usize)> {
    frame_ranges(&q.common)
        .into_iter()
        .chain(
            [&q.offset, &q.next, &q.slack]
                .into_iter()
                .flat_map(|pair| [(pair[0].clone(), 16), (pair[1].clone(), 13)]),
        )
        .collect()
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
        let last_lo = q.address[0].clone() + c::<AB>(4) * (words.clone() - active.clone());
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
                address: [q.address[0].clone() + c::<AB>((4 * i) as u32), q.address[1].clone()],
                operation: c::<AB>(3),
                before: [c::<AB>(0), c::<AB>(0)],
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
            .into_iter()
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
        precompute_pointer_high(b, q.address[1].clone() - q.last_word_address.clone());
        q.minimum.precompute(b);
        for _ in 0..4 {
            b.send(active.clone());
        }
        for flag in [active.clone(), q.last.clone(), q.address_carry.clone()]
            .into_iter()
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
        let base = c::<AB>(65536);
        b.assert_zero(
            nonlast.clone()
                * (q.address[0].clone() + c::<AB>(4) * words.clone()
                    - q.after_address[0].clone()
                    - base * q.address_carry.clone()),
        );
        b.assert_zero(
            nonlast * (q.address[1].clone() + q.address_carry.clone() - q.after_address[1].clone()),
        );
        for limb in 0..2 {
            b.assert_zero(q.last.clone() * q.after_address[limb].clone());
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
            b.assert_zero(flag.clone() * q.tail_bytes[3 - i].clone());
        }
        constrain_last_word(b, q.address.clone(), q.last_word_address.clone(), active.clone());
        b.assert_zero(q.last_word_address.clone() * (words - q.active.clone()));
        q.minimum.eval(b, &[c::<AB>(31), c::<AB>(0)], &q.address, q.active.clone());
    }
}
#[derive(Clone, Copy)]
pub struct InputWord {
    pub frame: Frame,
    pub offset: u32,
    pub address: u32,
    pub value: u32,
}
impl WordsAir {
    pub fn trace(
        &self,
        words: &[InputWord],
        bytes: &mut impl ByteRecord,
    ) -> Result<CompressedMatrix<F>, &'static str> {
        let segments = words
            .chunk_by(|left, right| {
                left.frame == right.frame
                    && left.offset.checked_add(1) == Some(right.offset)
                    && left.address.checked_add(4) == Some(right.address)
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
        let mut values = vec![F::zero(); segments.len() * WORD_WIDTH];
        for (row, segment) in values.chunks_exact_mut(WORD_WIDTH).zip(&segments) {
            let word = &segment[0];
            let count = segment.len() as u32;
            let total = word.frame.length.div_ceil(4);
            let next = word
                .offset
                .checked_add(count)
                .filter(|&next| next <= total)
                .ok_or("Input segment offset")?;
            let q: &mut WordCols<F> = row.borrow_mut();
            q.active = F::one();
            fill_common(&mut q.common, word.frame.guest_step, word.frame.length);
            q.offset = limbs(word.offset);
            q.next = limbs(next);
            let nonlast = u32::from(next != total);
            q.slack = limbs(total - next - nonlast);
            q.last = F::from_bool(next == total);
            q.address = limbs(word.address);
            let last_lo = u32::from(word.address as u16) + 4 * (count - 1);
            bytes.add_u16_range_check(last_lo as u16);
            for (i, word) in segment.iter().enumerate() {
                q.live[i] = F::one();
                q.values[i] = limbs(word.value);
                bytes.add_u16_range_check(word.value as u16);
                bytes.add_u16_range_check((word.value >> 16) as u16);
            }
            let mut after_address = 0;
            if nonlast != 0 {
                after_address =
                    word.address.checked_add(4 * count).ok_or("Input segment address overflow")?;
                q.after_address = limbs(after_address);
                q.address_carry = F::from_bool(u32::from(word.address as u16) + 4 * count >= 65536);
            } else {
                let tail = segment.last().unwrap().value;
                q.tail_bytes = tail.into();
                bytes.add_u8_range_checks(&tail.to_le_bytes());
            }
            let at_last = word.address == LAST_WORD;
            q.last_word_address = F::from_bool(at_last);
            record_pointer_high(bytes, (word.address >> 16) as u16 - u16::from(at_last));
            q.minimum.populate(
                &[31, 0],
                &[word.address as u16, (word.address >> 16) as u16],
                bytes,
            );
            record_frame_ranges(&q.common, bytes);
            for (value, bits) in word_ranges(q).into_iter().skip(frame_ranges(&q.common).len()) {
                if bits == 16 {
                    bytes.add_u16_range_check(value.as_u32() as u16);
                } else {
                    bytes.add_bit_range_check(value.as_u32() as u16, bits as u8);
                }
            }
            for value in [word.address, after_address] {
                bytes.add_u16_range_check(value as u16);
                bytes.add_u16_range_check((value >> 16) as u16);
            }
        }
        Ok(CompressedMatrix::new(
            RowMajorMatrix::new(values, WORD_WIDTH),
            PaddingRow::Zero { width: WORD_WIDTH },
            segments.len().max(1).next_power_of_two(),
        ))
    }
}
