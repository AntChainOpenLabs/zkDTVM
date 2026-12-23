//! Fixed Byte and BitVec dictionary with one frequency trace per request scope.
use crate::{
    bytes::{byte_air::ByteChipAir, columns::NUM_BYTE_PREPROCESSED_COLS},
    SourceProfile,
};
use ::protocol::chip::{ChipIdentity, HartChip};
use p3_air::BaseAir;
use p3_maybe_rayon::prelude::*;
use prover_core::KoalaBear as F;
use prover_core::{
    engine::trace::CompressedMatrix,
    ir::air::{AirSchema, NativeAir, NativeAirBuilder},
};
use rv64::byte::{ByteCounts, ByteDelta, ByteLookupEvent, ByteRecord, ByteScratch};
use std::cell::RefCell;

thread_local! {
    static BYTE_SCRATCH: RefCell<ByteScratch> = RefCell::new(ByteScratch::default());
}

pub(crate) struct NoopByteRecord;

impl ByteRecord for NoopByteRecord {
    fn add_byte_lookup_event(&mut self, _: ByteLookupEvent) {}
}

pub(crate) enum ByteBatch<'a, 'b> {
    Serial(&'a mut ByteCounts),
    Parallel(&'a mut ByteDelta<'b>),
}

impl ByteRecord for ByteBatch<'_, '_> {
    #[inline]
    fn add_byte_lookup_event(&mut self, event: ByteLookupEvent) {
        match self {
            Self::Serial(counts) => counts.add_byte_lookup_event(event),
            Self::Parallel(delta) => delta.add_byte_lookup_event(event),
        }
    }
}

pub(crate) fn fill_parallel<I, S>(
    counts: &mut ByteCounts,
    batches: impl ParallelIterator<Item = I>,
    fill: impl Fn(&mut ByteBatch<'_, '_>, &mut S, I) + Sync + Send,
) where
    I: Send,
    S: Default,
{
    let destination = counts.atomic_bins();
    batches.for_each_init(S::default, |scratch, item| {
        BYTE_SCRATCH.with_borrow_mut(|cache| {
            let mut delta = ByteDelta::new(destination, cache);
            fill(&mut ByteBatch::Parallel(&mut delta), scratch, item);
        });
    });
}

pub(crate) fn try_fill_parallel<I, S, E>(
    counts: &mut ByteCounts,
    batches: impl ParallelIterator<Item = I>,
    fill: impl Fn(&mut ByteBatch<'_, '_>, &mut S, I) -> Result<(), E> + Sync + Send,
) -> Result<(), E>
where
    I: Send,
    S: Default,
    E: Send,
{
    let destination = counts.atomic_bins();
    batches.try_for_each_init(S::default, |scratch, item| {
        BYTE_SCRATCH.with_borrow_mut(|cache| {
            let mut delta = ByteDelta::new(destination, cache);
            fill(&mut ByteBatch::Parallel(&mut delta), scratch, item)
        })
    })
}

pub(crate) fn try_fill_rows<F: Send, E: Sync, Err: Send>(
    counts: &mut ByteCounts,
    rows: &mut [F],
    events: &[E],
    row_grain: usize,
    event_grain: usize,
    fill: impl Fn(&mut ByteBatch<'_, '_>, (usize, (&mut [F], &[E]))) -> Result<(), Err> + Sync + Send,
) -> Result<(), Err> {
    if events.len() <= event_grain {
        fill(&mut ByteBatch::Serial(counts), (0, (rows, events)))
    } else {
        let batches =
            rows.par_chunks_mut(row_grain).zip(events.par_chunks(event_grain)).enumerate();
        try_fill_parallel(counts, batches, |bytes, _: &mut (), batch| fill(bytes, batch))
    }
}

pub const NAME: &str = "RequestByte";
pub use ::protocol::native_request::BYTE_LOG_HEIGHT as LOG_HEIGHT;

#[derive(Clone, Copy)]
pub struct ByteAir;

impl ByteAir {
    pub fn source_profile(self) -> SourceProfile {
        SourceProfile {
            mandatory: true,
            maximum_height: LOG_HEIGHT,
            exact_height: Some(LOG_HEIGHT),
        }
    }
}

impl BaseAir<F> for ByteAir {
    fn width(&self) -> usize {
        BaseAir::<F>::width(&ByteChipAir)
    }
}

impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for ByteAir {
    fn width(&self) -> usize {
        BaseAir::<F>::width(self)
    }
    fn required_max_beta_power(&self) -> usize {
        <ByteChipAir as NativeAir<AB>>::required_max_beta_power(&ByteChipAir)
    }
    fn build(&self, builder: &mut AB) {
        ByteChipAir.build(builder)
    }
}

impl AirSchema<F> for ByteAir {
    fn native_lookup_keys(&self) -> bool {
        true
    }
    fn identity(&self) -> ChipIdentity {
        ChipIdentity::Hart(HartChip::RequestByte)
    }
    fn max_trace_log_height(&self) -> usize {
        LOG_HEIGHT
    }
    fn preprocessed_width(&self) -> usize {
        NUM_BYTE_PREPROCESSED_COLS
    }
}

impl ByteAir {
    pub fn trace(&self, counts: &ByteCounts) -> CompressedMatrix<F> {
        ByteChipAir::trace_from_counts(counts)
    }
}
