//! Fixed-width copies and scalar writes to the existing word RAM.
use super::{c, ram, Effect, Event, WitnessValue};
use crate::bytes::air::bit_range_precompute_lc;
use abi::memory_precompile::{zext256, MEMORY_STREAM_WRITE_SITE, SLOT_WORDS};
use core::{
    borrow::{Borrow, BorrowMut},
    mem::{offset_of, size_of},
};
use derive::AlignedBorrow;
use p3_field::AbstractField;
use prover_core::ir::air::NativeAirBuilder;
use rv32::{byte::ByteRecord, native_record::WriteKind, syscalls::SyscallCode};

#[derive(Clone, Copy)]
pub(crate) enum SlotOp {
    Copy,
    Store,
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct CopyAddress<T> {
    lo: T,
    hi: T,
    carry: [T; 3],
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct CopyRow<T> {
    active: T,
    step: [T; 2],
    dst: CopyAddress<T>,
    src: CopyAddress<T>,
    words: [[T; 2]; SLOT_WORDS],
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct StoreRow<T> {
    active: T,
    step: [T; 2],
    block_lo: T,
    hi: T,
    first_page: T,
    value: [T; 2],
}

const _: () = assert!(size_of::<CopyRow<u8>>() == 29 && size_of::<StoreRow<u8>>() == 8);

impl<T: AbstractField> CopyAddress<T> {
    fn pair<AB: NativeAirBuilder<VarMaybeExt = T>>(&self, pair: usize) -> [T; 2] {
        let carry = if pair == 0 { AB::zero_maybe() } else { self.carry[pair - 1].clone() };
        [
            self.lo.clone() + c::<AB>(pair as u32) - c::<AB>(8192) * carry.clone(),
            self.hi.clone() + carry,
        ]
    }

    fn word<AB: NativeAirBuilder<VarMaybeExt = T>>(&self, word: usize) -> [T; 2] {
        let [lo, hi] = self.pair::<AB>(word / 2);
        [c::<AB>(8) * lo + c::<AB>(4 * (word % 2) as u32), hi]
    }

    fn precompute<AB: NativeAirBuilder<VarMaybeExt = T>>(&self, b: &mut AB) {
        // The call binds the base limb. RamOrigin supplies canonical word addresses
        // for all live effects, so each carry is uniquely determined by the low limb.
        bit_range_precompute_lc(b, self.lo.clone(), c::<AB>(13));
    }

    fn eval<AB: NativeAirBuilder<VarMaybeExt = T>>(&self, b: &mut AB) {
        let one = AB::one_maybe();
        for flag in &self.carry {
            b.assert_zero(flag.clone() * (flag.clone() - one.clone()));
        }
    }
}

struct CopyAddressValues {
    lo: u16,
    hi: u16,
    carry: [u16; 3],
}

impl CopyAddressValues {
    fn new(address: u32, bytes: &mut impl ByteRecord) -> Self {
        let lo = (address as u16) / 8;
        let hi = (address >> 16) as u16;
        let carry = core::array::from_fn(|i| (lo + i as u16 + 1) / 8192);
        bytes.add_bit_range_check(lo, 13);
        Self { lo, hi, carry }
    }

    fn fill<T: WitnessValue>(self, row: &mut CopyAddress<T>) {
        row.lo = T::integer(self.lo.into());
        row.hi = T::integer(self.hi.into());
        row.carry = self.carry.map(|value| T::integer(value.into()));
    }
}

impl SlotOp {
    pub(crate) fn width(self) -> usize {
        match self {
            Self::Copy => size_of::<CopyRow<u8>>(),
            Self::Store => size_of::<StoreRow<u8>>(),
        }
    }

    pub(crate) fn storage_widths(self) -> Vec<u8> {
        let mut widths = vec![2; self.width()];
        widths[0] = 1;
        match self {
            Self::Copy => {
                let flag = offset_of!(CopyAddress<u8>, carry);
                for offset in [offset_of!(CopyRow<u8>, dst), offset_of!(CopyRow<u8>, src)] {
                    widths[offset + flag..offset + size_of::<CopyAddress<u8>>()].fill(1);
                }
            }
            Self::Store => widths[offset_of!(StoreRow<u8>, first_page)] = 1,
        }
        widths
    }

    pub(crate) fn build<AB: NativeAirBuilder>(self, b: &mut AB) {
        let main = b.main().to_vec();
        let zero = AB::zero_maybe();
        let one = AB::one_maybe();
        let active = main[0].clone();
        b.assert_zero(active.clone() * (active.clone() - one));
        let (step, code, imm, dst, arg1) = match self {
            Self::Copy => {
                let row: &CopyRow<_> = main.as_slice().borrow();
                (
                    &row.step,
                    SyscallCode::MEMCPY_STREAM_IMM as u32,
                    31,
                    row.dst.word::<AB>(0),
                    row.src.word::<AB>(0),
                )
            }
            Self::Store => {
                let row: &StoreRow<_> = main.as_slice().borrow();
                (
                    &row.step,
                    SyscallCode::STORE_U32_ZEXT256 as u32,
                    0,
                    [c::<AB>(32) * row.block_lo.clone(), row.hi.clone()],
                    row.value.clone(),
                )
            }
        };
        b.retain_request_lookup(
            c::<AB>(crate::relations::Relation::NumericCall as u32),
            [
                step[0].clone(),
                step[1].clone(),
                c::<AB>(code),
                c::<AB>(imm),
                dst[0].clone(),
                dst[1].clone(),
                arg1[0].clone(),
                arg1[1].clone(),
                c::<AB>(code),
                c::<AB>(imm),
            ],
        );
        b.recv(active.clone());
        match self {
            Self::Copy => {
                let row: &CopyRow<_> = main.as_slice().borrow();
                for addr in [&row.src, &row.dst] {
                    addr.precompute(b);
                    addr.eval(b);
                    b.send(active.clone());
                }
                for (word, limbs) in row.words.iter().enumerate() {
                    // Copy the two authenticated source limbs verbatim to the write.
                    ram(
                        b,
                        step,
                        c::<AB>(word as u32),
                        row.src.word::<AB>(word),
                        WriteKind::Read,
                        limbs.clone(),
                        limbs.clone(),
                    );
                    b.send(active.clone());
                    ram(
                        b,
                        step,
                        c::<AB>((MEMORY_STREAM_WRITE_SITE + word) as u32),
                        row.dst.word::<AB>(word),
                        WriteKind::FullOverwrite,
                        [zero.clone(), zero.clone()],
                        limbs.clone(),
                    );
                    b.send(active.clone());
                }
            }
            Self::Store => {
                let row: &StoreRow<_> = main.as_slice().borrow();
                let first_page = row.first_page.clone();
                bit_range_precompute_lc(b, row.block_lo.clone() - first_page.clone(), c::<AB>(11));
                b.send(active.clone());
                bit_range_precompute_lc(
                    b,
                    row.hi.clone() + first_page.clone() - AB::one_maybe(),
                    c::<AB>(15),
                );
                b.send(active.clone());
                bit_range_precompute_lc(b, row.hi.clone() + c::<AB>(256), c::<AB>(15));
                b.send(active.clone());
                b.assert_zero(first_page.clone() * (first_page.clone() - AB::one_maybe()));
                b.assert_zero(first_page.clone() * row.hi.clone());
                // CPU a0 supplies the canonical low u16. This excludes block 2048.
                for word in 0..SLOT_WORDS {
                    let site = c::<AB>(word as u32);
                    ram(
                        b,
                        step,
                        site.clone(),
                        [dst[0].clone() + c::<AB>(4) * site, dst[1].clone()],
                        WriteKind::FullOverwrite,
                        [zero.clone(), zero.clone()],
                        if word == 0 { row.value.clone() } else { [zero.clone(), zero.clone()] },
                    );
                    b.send(active.clone());
                }
            }
        }
    }

    pub(crate) fn populate<T: WitnessValue>(
        self,
        output: &mut [T],
        event: &Event,
        bytes: &mut impl ByteRecord,
    ) {
        let limbs = |word: u32| [word as u16, (word >> 16) as u16];
        let lift = |limb: u16| T::integer(limb.into());
        let step = limbs(event.step).map(lift);
        match self {
            Self::Copy => {
                let row: &mut CopyRow<_> = output.borrow_mut();
                row.active = T::flag(true);
                row.step = step;
                CopyAddressValues::new(event.arg0, bytes).fill(&mut row.dst);
                CopyAddressValues::new(event.arg1, bytes).fill(&mut row.src);
                for (output, &word) in row.words.iter_mut().zip(event.words) {
                    let limbs = limbs(word);
                    *output = limbs.map(lift);
                }
            }
            Self::Store => {
                let row: &mut StoreRow<_> = output.borrow_mut();
                row.active = T::flag(true);
                row.step = step;
                let block_lo = (event.arg0 as u16) / 32;
                let hi = (event.arg0 >> 16) as u16;
                let first_page = u16::from(hi == 0);
                bytes.add_bit_range_check(block_lo - first_page, 11);
                bytes.add_bit_range_check(hi + first_page - 1, 15);
                bytes.add_bit_range_check(hi + 256, 15);
                row.block_lo = lift(block_lo);
                row.hi = lift(hi);
                row.first_page = lift(first_page);
                row.value = limbs(event.arg1).map(lift);
            }
        }
    }

    pub(crate) fn effects<E>(
        self,
        event: &Event,
        mut consume: impl FnMut(Effect) -> Result<(), E>,
    ) -> Result<(), E> {
        let destination = zext256(event.arg1);
        let (write_site, words) = match self {
            Self::Copy => {
                let words = &event.words[..SLOT_WORDS];
                for (word, &value) in words.iter().enumerate() {
                    consume(Effect {
                        address: event.arg1 + 4 * word as u32,
                        step: event.step,
                        site: word as u16,
                        write_kind: WriteKind::Read,
                        before: value,
                        after: value,
                    })?;
                }
                (MEMORY_STREAM_WRITE_SITE, words)
            }
            Self::Store => (0, destination.as_slice()),
        };
        for (word, &value) in words.iter().enumerate() {
            consume(Effect {
                address: event.arg0 + 4 * word as u32,
                step: event.step,
                site: (write_site + word) as u16,
                write_kind: WriteKind::FullOverwrite,
                before: 0,
                after: value,
            })?;
        }
        Ok(())
    }
}
