//! Transcript replay for bounded original-proof readers.

use crate::{
    dsl::circuit::{Input, Variable as V},
    seal::config::{EF, F},
};
use p3_field::{AbstractExtensionField, AbstractField, Field};
use pcs::whir::transcript::{CanObserve, CanSampleBits, FieldChallenger};
use prover_core::{
    engine::sumcheck::SumcheckTranscript,
    ir::program::Known,
    protocol::{
        hash::ByteDigest,
        transcript::{RecordingBlakeChallenger, TranscriptAction},
    },
};

pub type RecordingSuite =
    prover_core::protocol::CompactProtocol<prover_core::protocol::CoreStage, true>;
/// A bounded verifier list may omit observations and samples. Cursor movement
/// and event multiplicity are constrained wires, while the compiled program
/// retains the same slots for every permitted list length.
pub struct BoundedTranscript {
    pub proof: usize,
    pub challenger: RecordingBlakeChallenger,
    pub cursor: V,
    enabled: V,
    materialize: bool,
}
pub struct ScatteredObservation {
    pub enabled: V,
    /// Relative event position derived by the trusted metadata reader.
    pub offset: V,
    pub value: V,
}
impl BoundedTranscript {
    /// An absent original-root group has no transcript, including its suite seed.
    pub fn for_suite(
        proof: usize,
        enabled: V,
        identity: [u8; 32],
        credit: Option<std::sync::Arc<prover_core::engine::working_set::RecordCredit>>,
    ) -> Result<Self, prover_core::engine::working_set::WorkingSetError> {
        let challenger = RecordingBlakeChallenger::with_record_credit(identity, credit);
        challenger.check_recording()?;
        for (event, item) in challenger.record().events.iter().enumerate() {
            let TranscriptAction::Observe(value) = item.action else {
                unreachable!("initial prefix only observes")
            };
            crate::dsl::circuit::bind_when(
                crate::chips::interaction_registry::BLAKE_TRANSCRIPT_EVENT_SCHEMA,
                false,
                enabled,
                [
                    V::from_canonical_usize(proof),
                    V::from_canonical_usize(event),
                    V::zero(),
                    V::zero(),
                    V::from_canonical_u32(value),
                ],
            );
        }
        let cursor = enabled * V::from_canonical_usize(challenger.record().events.len());
        Ok(Self { proof, challenger, cursor, enabled, materialize: true })
    }
    pub fn fresh_with_credit(
        proof: usize,
        credit: Option<std::sync::Arc<prover_core::engine::working_set::RecordCredit>>,
    ) -> Result<Self, prover_core::engine::working_set::WorkingSetError> {
        let challenger = RecordingBlakeChallenger::with_record_credit(
            <RecordingSuite as prover_core::ProofProtocol>::suite_identity(),
            credit,
        );
        challenger.check_recording()?;
        for (event, item) in challenger.record().events.iter().enumerate() {
            let TranscriptAction::Observe(value) = item.action else {
                unreachable!("initial prefix only observes")
            };
            let input = V::input(
                EF::from_canonical_u32(value),
                Input::Transcript { proof, event, kind: 0, limbs: 1 },
            );
            (input - V::constant(EF::from_canonical_u32(value))).assert_zero();
        }
        let cursor = V::from_canonical_usize(challenger.record().events.len());
        Ok(Self { proof, challenger, cursor, enabled: V::one(), materialize: true })
    }

    pub fn for_reader(
        proof: usize,
        materialize: bool,
        credit: Option<std::sync::Arc<prover_core::engine::working_set::RecordCredit>>,
    ) -> Result<Self, prover_core::engine::working_set::WorkingSetError> {
        let mut tape = Self::fresh_with_credit(proof, credit)?;
        tape.materialize = materialize;
        Ok(tape)
    }

    pub fn materializes(&self) -> bool {
        self.materialize
    }
    pub fn observe_base(&mut self, enabled: V, value: V) {
        use crate::dsl::circuit::bind_when;
        let enabled = self.enabled * enabled;
        let base: F = value.value().as_base_slice()[0];
        if self.materialize && !enabled.value().is_zero() {
            self.challenger.observe(base);
        }
        bind_when(
            crate::chips::interaction_registry::BLAKE_TRANSCRIPT_EVENT_SCHEMA,
            false,
            enabled,
            [V::from_canonical_usize(self.proof), self.cursor, V::zero(), V::zero(), value],
        );
        self.cursor += enabled;
    }
    pub fn observe_ext(&mut self, enabled: V, value: V) {
        let enabled = self.enabled * enabled;
        if self.materialize && !enabled.value().is_zero() {
            self.challenger.observe_ext_element(value.value());
        }
        crate::dsl::circuit::bind_transcript(
            enabled,
            [V::from_canonical_usize(self.proof), self.cursor, V::zero()],
            value,
        );
        self.cursor += enabled * V::from_canonical_usize(5);
    }
    /// Fixed registry slots can publish a variable canonical order. The
    /// reader derives offsets from constrained ranks/lengths; witness sorting
    /// only constructs the ordinary sequential transcript. Every published
    /// observation is consumed at its proved cursor, and the group advances
    /// by its exact active observation count.
    pub fn observe_scattered(
        &mut self,
        fields: &[ScatteredObservation],
        length: V,
    ) -> Result<(), &'static str> {
        use crate::dsl::circuit::bind_when;
        use p3_field::PrimeField32;
        let mut ordered = Vec::new();
        let mut count = V::zero();
        for field in fields {
            (field.enabled * (field.enabled - V::one())).assert_zero();
            count += field.enabled;
            if self.materialize
                && !self.enabled.value().is_zero()
                && !field.enabled.value().is_zero()
            {
                let offset = field.offset.value();
                let offset: &[F] = offset.as_base_slice();
                let value = field.value.value();
                let value: &[F] = value.as_base_slice();
                if offset[1..].iter().any(|v| !v.is_zero())
                    || value[1..].iter().any(|v| !v.is_zero())
                {
                    return Err("non-base transcript observation");
                }
                ordered.push((offset[0].as_canonical_u32() as usize, value[0]));
            }
        }
        (length - count).assert_zero();
        ordered.sort_unstable_by_key(|&(offset, _)| offset);
        for (index, (offset, value)) in ordered.into_iter().enumerate() {
            if index != offset {
                return Err("transcript observation group is not contiguous");
            }
            self.challenger.observe(value);
        }
        for field in fields {
            bind_when(
                crate::chips::interaction_registry::BLAKE_TRANSCRIPT_EVENT_SCHEMA,
                false,
                self.enabled * field.enabled,
                [
                    V::from_canonical_usize(self.proof),
                    self.cursor + field.offset,
                    V::zero(),
                    V::zero(),
                    field.value,
                ],
            );
        }
        self.cursor += self.enabled * length;
        Ok(())
    }
    pub fn sample_ext(&mut self, enabled: V) -> V {
        let enabled = self.enabled * enabled;
        let value = if !self.materialize || enabled.value().is_zero() {
            EF::zero()
        } else {
            self.challenger.sample_ext_element()
        };
        let value = V::input(value, Input::Private);
        crate::dsl::circuit::bind_transcript(
            enabled,
            [V::from_canonical_usize(self.proof), self.cursor, V::one()],
            value,
        );
        self.cursor += enabled * V::from_canonical_usize(5);
        (value * (V::one() - enabled)).assert_zero();
        value
    }
    pub fn check_lookup_work(&mut self, nonce: V, bits: usize) {
        self.observe_base(V::one(), nonce);
        if self.materialize && !self.enabled.value().is_zero() {
            let _ = self.challenger.sample_bits(bits);
        }
        crate::dsl::circuit::bind_when(
            crate::chips::interaction_registry::BLAKE_TRANSCRIPT_EVENT_SCHEMA,
            false,
            self.enabled,
            [
                V::from_canonical_usize(self.proof),
                self.cursor,
                V::two(),
                V::from_canonical_usize(bits),
                V::zero(),
            ],
        );
        self.cursor += self.enabled;
    }
    pub fn scope(&mut self, enabled: V) -> ConditionalTranscript<'_> {
        ConditionalTranscript { tape: self, enabled }
    }
    pub fn digest(&mut self, root: &[V; 16]) {
        self.digest_when(V::one(), root);
    }
    pub fn digest_when(&mut self, enabled: V, root: &[V; 16]) {
        for word in [protocol::PCS_COMMITMENT_TAG, 1, 16] {
            self.observe_base(enabled, V::from_canonical_u32(word));
        }
        for &value in root {
            self.observe_base(enabled, value);
        }
    }
}

impl prover_core::engine::twist::BoundedTape<V> for BoundedTranscript {
    fn observe(&mut self, enabled: V, value: V) {
        self.observe_ext(enabled, value);
    }
    fn sample(&mut self, enabled: V) -> V {
        self.sample_ext(enabled)
    }
}

/// The same observation/sample slots exist for every shape. Only their proved
/// enable and transcript cursor change; skipped slots publish no BLAKE event.
pub struct ConditionalTranscript<'a> {
    tape: &'a mut BoundedTranscript,
    enabled: V,
}
impl SumcheckTranscript<V> for ConditionalTranscript<'_> {
    fn observe(&mut self, value: V) {
        self.tape.observe_ext(self.enabled, value);
    }
    fn sample(&mut self) -> V {
        self.tape.sample_ext(self.enabled)
    }
}

fn input(value: EF) -> V {
    V::input(value, Input::Private)
}
fn scalar(value: F) -> V {
    input(EF::from_base(value))
}
pub fn digest_variables(root: ByteDigest) -> [V; 16] {
    prover_core::protocol::hash::digest_limbs::<F>(root.as_ref()).map(scalar)
}
pub(crate) fn known(public: &[V], alpha: V, beta: V, k: Known, first: V, last: V, index: V) -> V {
    match k {
        Known::Public(i) => public[i],
        Known::Alpha => alpha,
        Known::BetaPower(i) => beta.exp_u64(i as u64),
        Known::First => first,
        Known::Last => last,
        Known::Index => index,
        Known::IndexLimb { .. } => V::zero(),
        Known::Scope => V::zero(),
    }
}
