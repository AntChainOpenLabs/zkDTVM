//! Compact BLAKE3 transcripts for native proving and recursion capture.
//! Capture starts before suite initialization. Records retain observation ranges
//! and digest cursors instead of copying every flush input into another byte Vec.
use crate::{
    engine::working_set::{RecordCredit, WorkingSetError},
    protocol::{
        hash::{commitment_fields, suite_identity, ByteDigest, FS_INIT_VERSION},
        Challenge, Val,
    },
};
use p3_field::{AbstractExtensionField, AbstractField, PrimeField32};
use pcs::whir::transcript::{
    CanObserve, CanSample, CanSampleBits, FieldChallenger, GrindingChallenger,
};
use serde::{Deserialize, Serialize};
use std::{ops::Range, sync::Arc};
use whir_verify::{Blake3Transcript, BufferedInput, Sample, TranscriptSink};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TranscriptAction {
    Observe(u32),
    Field(u32),
    Bits { bits: u8, value: u32 },
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TranscriptEventKind {
    Observe,
    Field,
    Bits(u8),
}
impl TranscriptEvent {
    pub fn kind(&self) -> TranscriptEventKind {
        match self.action {
            TranscriptAction::Observe(_) => TranscriptEventKind::Observe,
            TranscriptAction::Field(_) => TranscriptEventKind::Field,
            TranscriptAction::Bits { bits, .. } => TranscriptEventKind::Bits(bits),
        }
    }
    pub fn value(&self) -> Val {
        Val::from_canonical_u32(match self.action {
            TranscriptAction::Observe(v) | TranscriptAction::Field(v) => v,
            TranscriptAction::Bits { value, .. } => value,
        })
    }
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptEvent {
    pub action: TranscriptAction,
    /// All candidates for this sample, including rejected field candidates.
    pub candidates: Range<usize>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptFlush {
    /// Sample event that caused this flush; observations never flush.
    pub event: usize,
    /// Consecutive Observe events appended after the previous flush's full seed.
    pub observations: Range<usize>,
    pub digest: [u8; 32],
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptCandidate {
    pub flush: usize,
    pub lane: u8,
}
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlakeTranscriptRecord {
    pub events: Vec<TranscriptEvent>,
    pub flushes: Vec<TranscriptFlush>,
    pub candidates: Vec<TranscriptCandidate>,
}
impl BlakeTranscriptRecord {
    pub fn candidate_word(&self, index: usize) -> u32 {
        let c = self.candidates[index];
        let digest = &self.flushes[c.flush].digest;
        let end = 31 - 4 * usize::from(c.lane);
        u32::from_le_bytes([digest[end], digest[end - 1], digest[end - 2], digest[end - 3]])
    }
    /// Exact hash input, reconstructed on demand from the canonical event owner.
    pub fn flush_input(&self, index: usize) -> Vec<u8> {
        let f = &self.flushes[index];
        let mut input = Vec::with_capacity(32 + 4 * f.observations.len());
        if index > 0 {
            input.extend(self.flushes[index - 1].digest);
        }
        for event in &self.events[f.observations.clone()] {
            let TranscriptAction::Observe(value) = event.action else {
                panic!("flush range contains a sample")
            };
            input.extend(value.to_le_bytes());
        }
        input
    }
}

#[derive(Clone, Default)]
struct RecordSink {
    record: BlakeTranscriptRecord,
    pending: Range<usize>,
    sample_start: usize,
    credit: Option<Arc<RecordCredit>>,
    overflow: Option<WorkingSetError>,
}

fn record_push<T>(
    vec: &mut Vec<T>,
    value: T,
    bytes_per_slot: usize,
    credit: Option<&RecordCredit>,
) -> Result<(), WorkingSetError> {
    if vec.len() == vec.capacity() {
        let additional = vec.capacity().max(64);
        if let Some(credit) = credit {
            credit.reserve_growth(
                additional.checked_mul(bytes_per_slot).ok_or(WorkingSetError::SizeOverflow)?,
            )?;
        }
        vec.reserve_exact(additional);
    }
    vec.push(value);
    Ok(())
}

impl TranscriptSink for RecordSink {
    type Input = BufferedInput;

    fn on_observe(&mut self, word: u32) {
        if self.overflow.is_some() {
            return;
        }
        let event = self.record.events.len();
        if self.pending.is_empty() {
            self.pending.start = event;
        }
        self.pending.end = event + 1;
        let end = self.record.candidates.len();
        self.overflow = record_push(
            &mut self.record.events,
            TranscriptEvent { action: TranscriptAction::Observe(word), candidates: end..end },
            4 * std::mem::size_of::<TranscriptEvent>(),
            self.credit.as_deref(),
        )
        .err();
    }

    fn on_flush(&mut self, digest: [u8; 32], _bytes: usize) {
        if self.overflow.is_some() {
            return;
        }
        let event = self.record.events.len();
        self.overflow = record_push(
            &mut self.record.flushes,
            TranscriptFlush { event, observations: self.pending.clone(), digest },
            1024,
            self.credit.as_deref(),
        )
        .err();
        self.pending = event..event;
    }

    fn on_candidate(&mut self, lane: u8) {
        if self.overflow.is_some() {
            return;
        }
        let flush = self.record.flushes.len() - 1;
        self.overflow = record_push(
            &mut self.record.candidates,
            TranscriptCandidate { flush, lane },
            4 * std::mem::size_of::<TranscriptCandidate>(),
            self.credit.as_deref(),
        )
        .err();
    }

    fn on_sample(&mut self, sample: Sample) {
        if self.overflow.is_some() {
            return;
        }
        let action = match sample {
            Sample::Field(word) => TranscriptAction::Field(word),
            Sample::Bits { bits, value } => TranscriptAction::Bits { bits, value },
        };
        let end = self.record.candidates.len();
        self.overflow = record_push(
            &mut self.record.events,
            TranscriptEvent { action, candidates: self.sample_start..end },
            4 * std::mem::size_of::<TranscriptEvent>(),
            self.credit.as_deref(),
        )
        .err();
        self.sample_start = end;
    }
}

#[derive(Clone, Default)]
struct Sink<const RECORD: bool> {
    record: RecordSink,
}

impl<const RECORD: bool> TranscriptSink for Sink<RECORD> {
    type Input = BufferedInput;

    fn on_observe(&mut self, word: u32) {
        if RECORD {
            self.record.on_observe(word);
        }
    }

    fn on_flush(&mut self, digest: [u8; 32], _bytes: usize) {
        if RECORD {
            self.record.on_flush(digest, _bytes);
        }
    }

    fn on_candidate(&mut self, lane: u8) {
        if RECORD {
            self.record.on_candidate(lane);
        }
    }

    fn on_sample(&mut self, sample: Sample) {
        if RECORD {
            self.record.on_sample(sample);
        }
    }
}

/// Compact transcript with the suite prefix and field-valued commitment framing.
#[derive(Clone)]
pub struct BlakeChallenger<const RECORD: bool>(Blake3Transcript<Sink<RECORD>>);
pub type ByteChallenger = BlakeChallenger<false>;
pub type RecordingBlakeChallenger = BlakeChallenger<true>;

impl<const RECORD: bool> Default for BlakeChallenger<RECORD> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const RECORD: bool> BlakeChallenger<RECORD> {
    pub fn grinding_input(&self) -> &[u8] {
        self.0.input().bytes()
    }

    pub fn new() -> Self {
        Self::from_suite_identity(suite_identity())
    }

    pub fn from_suite_identity(identity: [u8; 32]) -> Self {
        Self::with_record_credit(identity, None)
    }

    pub fn with_record_credit(identity: [u8; 32], credit: Option<Arc<RecordCredit>>) -> Self {
        let mut challenger = Self(Blake3Transcript::new(Sink {
            record: RecordSink { credit, ..RecordSink::default() },
        }));
        challenger.observe(Val::from_canonical_u32(protocol::PCS_SUITE_TAG));
        challenger.observe(Val::from_canonical_u32(FS_INIT_VERSION));
        challenger.observe(ByteDigest::from(identity));
        challenger
    }
}

impl BlakeChallenger<true> {
    pub fn record(&self) -> &BlakeTranscriptRecord {
        &self.0.sink().record.record
    }

    pub fn check_recording(&self) -> Result<(), WorkingSetError> {
        match &self.0.sink().record.overflow {
            Some(error) => Err(error.clone()),
            None => Ok(()),
        }
    }

    pub fn into_record(self) -> Result<BlakeTranscriptRecord, WorkingSetError> {
        let RecordSink { record, overflow, .. } = self.0.into_sink().record;
        match overflow {
            Some(error) => Err(error),
            None => Ok(record),
        }
    }
}

impl<const RECORD: bool> CanObserve<Val> for BlakeChallenger<RECORD> {
    fn observe(&mut self, value: Val) {
        self.0.observe_word(value.as_canonical_u32());
    }
}
impl<const RECORD: bool> CanObserve<ByteDigest> for BlakeChallenger<RECORD> {
    fn observe(&mut self, value: ByteDigest) {
        self.observe_slice(&commitment_fields(&value));
    }
}
impl<const RECORD: bool> CanSample<Val> for BlakeChallenger<RECORD> {
    fn sample(&mut self) -> Val {
        Val::from_canonical_u32(self.0.sample_field())
    }
}
impl<const RECORD: bool> CanSample<Challenge> for BlakeChallenger<RECORD> {
    fn sample(&mut self) -> Challenge {
        Challenge::from_base_fn(|_| CanSample::<Val>::sample(self))
    }
}
impl<const RECORD: bool> CanSampleBits<usize> for BlakeChallenger<RECORD> {
    fn sample_bits(&mut self, bits: usize) -> usize {
        assert!(bits <= 30, "BLAKE transcript supports at most 30 sampled bits");
        self.0.sample_bits(bits as u8) as usize
    }
}
impl<const RECORD: bool> FieldChallenger<Val> for BlakeChallenger<RECORD> {}
impl<const RECORD: bool> GrindingChallenger for BlakeChallenger<RECORD> {
    type Witness = Val;
    fn try_grind(&mut self, bits: usize) -> Option<Val> {
        let start = std::time::Instant::now();
        let mut prefix = crate::protocol::blake3::Purpose::Transcript.hasher();
        prefix.update(self.grinding_input());
        let nonce = pcs::whir::transcript::try_minimum_witness(bits, Val::ORDER_U32, |nonce| {
            let mut state = prefix.clone();
            state.update(&nonce.to_le_bytes());
            *state.finalize().as_bytes()
        })?;
        let witness = Val::from_canonical_u32(nonce);
        assert!(self.check_witness(bits, witness));
        pcs::whir::profile::add_ms("open.grind_blake_ms", start.elapsed().as_millis());
        Some(witness)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::*;

    #[test]
    fn failed_first_flush_returns_recording_budget_error() {
        let bytes = 64 * 4 * std::mem::size_of::<TranscriptEvent>();
        let working_set = crate::engine::working_set::WorkingSet::new(bytes);
        let discovery = working_set.discover(0).unwrap();
        let mut transcript = RecordingBlakeChallenger::with_record_credit(
            suite_identity(),
            Some(discovery.record_credit()),
        );
        assert!(transcript.check_recording().is_ok());
        let _: Val = transcript.sample();
        assert!(matches!(transcript.into_record(), Err(WorkingSetError::BudgetExceeded { .. })));
    }

    #[test]
    fn blake3_record_and_standard_flush_oracle() {
        use crate::protocol::blake3::Purpose;
        let mut recorded = RecordingBlakeChallenger::new();
        let mut native = ByteChallenger::new();
        for count in [0, 247, 248, 249, 256, 300] {
            for i in 0..count {
                let v = Val::from_canonical_usize(i * 7919);
                recorded.observe(v);
                native.observe(v);
            }
            for _ in 0..73 {
                let r: Val = recorded.sample();
                assert_eq!(r, CanSample::<Val>::sample(&mut native));
            }
            for bits in [0, 7, 30] {
                assert_eq!(recorded.sample_bits(bits), native.sample_bits(bits));
            }
        }
        let record = recorded.into_record().unwrap();
        for (index, flush) in record.flushes.iter().enumerate() {
            let bytes = record.flush_input(index);
            assert_eq!(flush.digest, ::blake3::derive_key(Purpose::Transcript.context(), &bytes));
        }
        assert!(record.events.iter().any(|event| event.candidates.len() > 1));
    }
}
