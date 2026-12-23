use super::*;
use ::protocol::sha256::{compression_round, schedule_word, SHA_COMPRESS_K};
use p3_matrix::dense::RowMajorMatrix;
use prover_core::engine::{
    raw::HostTrace,
    trace::{CompressedMatrix, PaddingRow},
};
use rv64::{
    byte::{ByteCounts, ByteRecord},
    syscalls::SyscallCode,
};
use std::collections::BTreeMap;

pub struct Call {
    step: u32,
    kind: Kind,
    schedule_pointer: u64,
    state_pointer: u64,
    words: Vec<u32>,
    effects: Vec<CellEffect>,
}

fn check_span(pointer: u64, words: u64) -> Result<(), &'static str> {
    if pointer & 3 != 0 || !(32..=(1u64 << 48) - 4 * words).contains(&pointer) {
        return Err("RV64 SHA buffer alignment or address range");
    }
    Ok(())
}

fn selected(cell: u64, pointer: u64) -> u32 {
    (cell >> ((pointer & 4) * 8)) as u32
}

impl Call {
    pub fn new(
        step: u32,
        code: SyscallCode,
        immediate: u16,
        arg0: u64,
        arg1: u64,
        read_cell: impl FnMut(u64) -> u64,
    ) -> Result<Self, &'static str> {
        Self::from_execution(step, code, immediate, arg0, arg1, None, read_cell)
    }

    pub fn from_execution(
        step: u32,
        code: SyscallCode,
        immediate: u16,
        arg0: u64,
        arg1: u64,
        captured: Option<&[u32]>,
        mut read_cell: impl FnMut(u64) -> u64,
    ) -> Result<Self, &'static str> {
        let kind = match (code, immediate) {
            (SyscallCode::SHA_EXTEND, 0) if arg1 == 0 => Kind::ShaExtend,
            (SyscallCode::SHA_COMPRESS, 0) => Kind::ShaCompress,
            _ => return Err("unsupported RV64 SHA call"),
        };
        if captured.is_some_and(|r| r.len() != if kind == Kind::ShaCompress { 8 } else { 48 }) {
            return Err("invalid SHA result width");
        }
        check_span(arg0, 64)?;
        if kind == Kind::ShaCompress {
            check_span(arg1, 8)?;
        }
        let mut words = vec![0; if kind == Kind::ShaCompress { 80 } else { 64 }];
        // Two successive extend rounds issue four and five RAM events, in either order.
        let events = if kind == Kind::ShaExtend { (48 / 2) * 9 } else { 64 + 8 };
        let mut effects = Vec::with_capacity(events);
        let mut touched = BTreeMap::new();
        // Compression snapshots h before reading the schedule. These
        // words are authenticated against the previous values of the writes.
        if kind == Kind::ShaCompress {
            for (i, word) in words[64..72].iter_mut().enumerate() {
                let ptr = arg1 + 4 * i as u64;
                *word =
                    selected(*touched.entry(ptr & !7).or_insert_with(|| read_cell(ptr & !7)), ptr);
            }
        }
        let mut access = |site: usize, pointer: u64, value: Option<u32>| {
            let address = pointer & !7;
            let cell = touched.entry(address).or_insert_with(|| read_cell(address));
            let before = *cell;
            let shift = (pointer & 4) * 8;
            if let Some(value) = value {
                *cell = (before & !(u64::from(u32::MAX) << shift)) | (u64::from(value) << shift);
            }
            effects.push(CellEffect {
                address,
                step,
                site: site as u16,
                write_kind: if value.is_some() { WriteKind::SubWrite } else { WriteKind::Read },
                before,
                after: *cell,
            });
            before
        };
        if kind == Kind::ShaExtend {
            for i in 16..64 {
                let site = (i - 16) * 5;
                let ptr = |delta: usize| arg0 + 4 * (i - delta) as u64;
                let next = access(site, ptr(15), None);
                words[i - 15] = selected(next, ptr(15));
                words[i - 2] = selected(access(site + 1, ptr(2), None), ptr(2));
                let first = if ptr(16) & 4 == 0 { next } else { access(site + 2, ptr(16), None) };
                words[i - 16] = selected(first, ptr(16));
                words[i - 7] = selected(access(site + 3, ptr(7), None), ptr(7));
                words[i] = captured.map_or_else(
                    || schedule_word(words[i - 15], words[i - 2], words[i - 16], words[i - 7]),
                    |r| r[i - 16],
                );
                access(site + 4, ptr(0), Some(words[i]));
            }
        } else {
            for (i, word) in words[..64].iter_mut().enumerate() {
                let ptr = arg0 + 4 * i as u64;
                *word = selected(access(i, ptr, None), ptr);
            }
            let initial: [u32; 8] = words[64..72].try_into().expect("eight initial hash words");
            let output = if let Some(result) = captured {
                result.try_into().unwrap()
            } else {
                let mut working = initial;
                for (word, k) in words[..64].iter().zip(SHA_COMPRESS_K) {
                    compression_round(&mut working, *word, k);
                }
                core::array::from_fn::<_, 8, _>(|i| initial[i].wrapping_add(working[i]))
            };
            for (i, value) in output.into_iter().enumerate() {
                access(64 + i, arg1 + 4 * i as u64, Some(value));
                words[72 + i] = value;
            }
        }
        Ok(Self { step, kind, schedule_pointer: arg0, state_pointer: arg1, words, effects })
    }
    pub fn kind(&self) -> Kind {
        self.kind
    }
    pub fn effects(&self) -> &[CellEffect] {
        &self.effects
    }
    pub fn owned_bytes(&self) -> usize {
        self.words.capacity() * size_of::<u32>() + self.effects.capacity() * size_of::<CellEffect>()
    }
}

fn limbs<const N: usize>(value: u64) -> [F; N] {
    core::array::from_fn(|i| F::from_canonical_u16((value >> (16 * i)) as u16))
}

fn carries(base: u64, index: usize, effect: &CellEffect) -> [F; 2] {
    let pointer = base + 4 * index as u64;
    debug_assert_eq!(pointer & !7, effect.address);
    let offset = 4 * index as i32 - (pointer & 4) as i32;
    let lo = ((i32::from(base as u16) + offset) >> 16) as u32;
    [F::from_canonical_u32(lo), F::from_canonical_u32((u32::from((base >> 16) as u16) + lo) >> 16)]
}

impl WriteSlot<F> {
    fn new(base: u64, index: usize, effect: &CellEffect) -> Self {
        Self {
            carry: carries(base, index, effect),
            update: Update { before: limbs(effect.before), after: limbs(effect.after) },
        }
    }
}

pub fn trace_chunks(
    k: Kernel,
    chunks: &[&[Call]],
    collect_bytes: bool,
) -> Result<(HostTrace, Option<ByteCounts>), &'static str> {
    let n = chunks.iter().map(|s| s.len()).sum::<usize>();
    let calls = chunks.iter().flat_map(|s| s.iter());
    if n == 0 || k.kind == Kind::Keccak || calls.clone().any(|call| call.kind != k.kind) {
        return Err("expected active homogeneous RV64 SHA calls");
    }
    let width = width(k);
    let count = n.checked_mul(k.rows_per_call()).ok_or("RV64 SHA row count")?;
    if count > 1 << 23 {
        return Err("RV64 SHA row capacity");
    }
    let mut bytes = collect_bytes.then(ByteCounts::default);
    let mut values = vec![F::zero(); count.checked_mul(width).ok_or("RV64 SHA trace size")?];
    use crate::bytes::{fill_parallel, ByteBatch};
    use p3_maybe_rayon::prelude::*;
    let stride = width * k.rows_per_call();
    let mut rest = values.as_mut_slice();
    let mut work = chunks
        .iter()
        .flat_map(|chunk| chunk.chunks(64))
        .map(|batch| {
            let group = rest.split_off_mut(..batch.len() * stride).expect("checked SHA extent");
            (group, batch)
        })
        .collect::<Vec<_>>();
    if let Some(counts) = &mut bytes {
        if work.len() == 1 {
            fill_batch(k, width, &mut ByteBatch::Serial(counts), work.pop().unwrap());
        } else {
            fill_parallel(counts, work.into_par_iter(), |bytes, _: &mut (), item| {
                fill_batch(k, width, bytes, item);
            });
        }
    } else {
        work.into_par_iter().for_each(|item| {
            fill_batch(k, width, &mut crate::bytes::NoopByteRecord, item);
        });
    }
    let trace = CompressedMatrix::new(
        RowMajorMatrix::new(values, width),
        PaddingRow::Zero { width },
        count.next_power_of_two(),
    );
    Ok((trace.into(), bytes))
}

fn fill_batch(
    k: Kernel,
    width: usize,
    bytes: &mut impl ByteRecord,
    (group, batch): (&mut [F], &[Call]),
) {
    let stride = width * k.rows_per_call();
    for (rows, call) in group.chunks_exact_mut(stride).zip(batch) {
        let header = Header {
            active: F::one(),
            step: limbs(u64::from(call.step)),
            schedule: limbs(call.schedule_pointer),
        };
        if k.controller {
            if k.kind == Kind::ShaExtend {
                let h: &mut Header<_> = rows.borrow_mut();
                *h = header;
            } else {
                let r: &mut CompressController<_> = rows.borrow_mut();
                r.header = header;
                r.state_pointer = limbs(call.state_pointer);
                r.upper_half = F::from_bool(call.state_pointer & 4 != 0);
                for i in 0..8 {
                    let initial = call.words[64 + i];
                    let result = call.words[72 + i];
                    r.initial[i] = limbs(u64::from(initial));
                    r.working[i] = limbs(u64::from(result.wrapping_sub(initial)));
                    r.result[i] = limbs(u64::from(result));
                    bytes.add_u16_range_check(result as u16);
                    bytes.add_u16_range_check((result >> 16) as u16);
                    let write = WriteSlot::new(call.state_pointer, i, &call.effects[64 + i]);
                    if i == 0 {
                        r.first = write.update;
                    } else {
                        r.rest[i - 1] = write;
                    }
                }
            }
        } else {
            let low = u32::from(call.schedule_pointer as u16);
            let upper = limbs(call.schedule_pointer >> 16);
            if k.kind == Kind::ShaExtend {
                let mut effects = call.effects.iter();
                extend_air::ShaExtendAir.words_to_rows(low, &call.words, rows, width, bytes);
                for (j, row) in rows.chunks_exact_mut(width).enumerate() {
                    let i = 16 + j;
                    let (core, tail) = row.split_at_mut(NUM_SHA_EXTEND_COLS);
                    let r: &mut ShaExtendCols<_> = core.borrow_mut();
                    [r.step_lo, r.step_hi] = header.step;
                    let m: &mut ExtendMemory<_> = tail.borrow_mut();
                    m.pointer_upper = upper;
                    let upper_half = (call.schedule_pointer + 4 * i as u64) & 4 != 0;
                    m.upper_half = F::from_bool(upper_half);
                    let first = effects.next().expect("extend round first read");
                    for (site, delta) in SHA_EXTEND_ACCESS_DELTAS[..4].iter().copied().enumerate() {
                        let effect = if site == 0 || (site == 2 && !upper_half) {
                            first
                        } else {
                            effects.next().expect("extend round read")
                        };
                        let carry = carries(call.schedule_pointer, i - delta, effect);
                        if site % 2 == 0 {
                            let neighbor =
                                if site == 0 { effect.before >> 32 } else { effect.before };
                            m.boundaries[site / 2] =
                                BoundaryRead { carry, neighbor: limbs(neighbor) };
                        } else {
                            m.reads[site / 2] = ReadSlot { carry, cell: limbs(effect.before) };
                        }
                    }
                    m.write = WriteSlot::new(
                        call.schedule_pointer,
                        i,
                        effects.next().expect("extend round write"),
                    );
                    bytes.add_u8_range_check(j as u8, (63 - i) as u8);
                }
                debug_assert!(effects.next().is_none());
            } else {
                compress_air::ShaCompressAir.words_to_rows(low, &call.words, rows, width, bytes);
                for (i, row) in rows.chunks_exact_mut(width).enumerate() {
                    let (core, tail) = row.split_at_mut(NUM_SHA_COMPRESS_COLS);
                    let r: &mut ShaCompressCols<_> = core.borrow_mut();
                    [r.step_lo, r.step_hi] = header.step;
                    let m: &mut CompressMemory<_> = tail.borrow_mut();
                    m.pointer_upper = upper;
                    let e = &call.effects[i];
                    m.read = Read {
                        upper_half: F::from_bool((call.schedule_pointer + 4 * i as u64) & 4 != 0),
                        carry: carries(call.schedule_pointer, i, e),
                        cell: limbs(e.before),
                    };
                }
            }
        }
    }
}
