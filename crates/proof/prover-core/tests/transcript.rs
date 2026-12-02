use p3_field::{AbstractField, PrimeField32};
use pcs::whir::transcript::{CanObserve, CanSample, CanSampleBits, GrindingChallenger};
use prover_core::protocol::{hash::*, transcript::ByteChallenger, Val};

#[test]
fn captured_flushes_candidates_and_formal_pow_match_native() {
    use prover_core::protocol::transcript::{BlakeChallenger, TranscriptAction};
    let identity = core::array::from_fn(|i| i as u8);
    let mut native = ByteChallenger::from_suite_identity(identity);
    let mut recorded = BlakeChallenger::<true>::from_suite_identity(identity);
    for i in 0..4096u32 {
        if i % 17 == 0 {
            let value = Val::from_canonical_u32(i * 100003);
            native.observe(value);
            recorded.observe(value);
        }
        if i % 11 == 0 {
            let bits = ((i / 11) % 31) as usize;
            assert_eq!(native.sample_bits(bits), recorded.sample_bits(bits));
        } else {
            assert_eq!(
                CanSample::<Val>::sample(&mut native),
                CanSample::<Val>::sample(&mut recorded)
            );
        }
    }
    let nonce = Val::from_canonical_u32(5);
    native.observe(nonce);
    recorded.observe(nonce);
    let old_events = recorded.record().events.len();
    let witness = recorded.grind(8);
    assert!(native.check_witness(8, witness));
    assert_eq!(
        recorded.record().events.len(),
        old_events + 2,
        "only the chosen witness and bits check are formal events"
    );
    assert_eq!(CanSample::<Val>::sample(&mut native), CanSample::<Val>::sample(&mut recorded));
    let record = recorded.into_record().unwrap();
    assert_eq!(record.events[0].action, TranscriptAction::Observe(protocol::PCS_SUITE_TAG));
    assert_eq!(record.events[1].action, TranscriptAction::Observe(FS_INIT_VERSION));
    assert_eq!(record.flushes[0].observations.start, 0);
    let mut rejected = 0;
    for (index, flush) in record.flushes.iter().enumerate() {
        assert_eq!(
            blake3::derive_key(BlakePurpose::Transcript.context(), &record.flush_input(index)),
            flush.digest
        );
        assert!(!matches!(record.events[flush.event].action, TranscriptAction::Observe(_)));
    }
    let mut cursor = 0;
    for (event_index, event) in record.events.iter().enumerate() {
        assert_eq!(event.candidates.start, cursor);
        cursor = event.candidates.end;
        for (i, c) in record.candidates[event.candidates.clone()].iter().enumerate() {
            if i > 0 {
                let before = record.candidates[event.candidates.start + i - 1];
                assert!(
                    (before.flush == c.flush && before.lane + 1 == c.lane)
                        || (before.lane == 7 && c.lane == 0 && before.flush + 1 == c.flush)
                );
            }
            assert!(record.flushes[c.flush].event <= event_index);
        }
        match event.action {
            TranscriptAction::Observe(_) => assert!(event.candidates.is_empty()),
            TranscriptAction::Field(value) => {
                assert!(!event.candidates.is_empty());
                for index in event.candidates.start..event.candidates.end - 1 {
                    assert!(record.candidate_word(index) & 0x7fffffff >= Val::ORDER_U32);
                    rejected += 1;
                }
                let accepted = record.candidate_word(event.candidates.end - 1) & 0x7fffffff;
                assert!(accepted < Val::ORDER_U32);
                assert_eq!(value, accepted);
            }
            TranscriptAction::Bits { bits, value } => {
                assert_eq!(event.candidates.len(), 1);
                assert_eq!(
                    value,
                    record.candidate_word(event.candidates.start) & ((1u32 << bits) - 1)
                );
            }
        }
    }
    assert_eq!(cursor, record.candidates.len());
    assert!(rejected > 0);
}
