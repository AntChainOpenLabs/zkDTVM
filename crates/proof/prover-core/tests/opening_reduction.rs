//! Compare the register proof with a literal timeline.
#[test]
fn twist_matches_literal_register_timeline() {
    use p3_field::{AbstractExtensionField, AbstractField};
    use prover_core::{
        engine::{
            multilinear::eq_table,
            sumcheck::SumcheckTranscript,
            twist::{self, Operand, Row},
        },
        protocol::{Challenge, Val},
    };

    #[derive(Clone)]
    struct Tape(Challenge);
    impl SumcheckTranscript<Challenge> for Tape {
        fn observe(&mut self, value: Challenge) {
            self.0 = (self.0 + value + Challenge::two()).cube();
        }
        fn sample(&mut self) -> Challenge {
            self.0 = (self.0 + Challenge::one()).cube();
            self.0
        }
    }
    let mut state = [[Val::zero(); 2]; 32];
    state[3] = [Val::from_canonical_u16(2), Val::from_canonical_u16(17)];
    let initial = state;
    let mut timeline = Vec::new();
    let rows = (0..8)
        .map(|i| {
            timeline.push(state);
            let registers = [3, if i % 2 == 0 { 21 } else { 3 }, if i % 3 == 0 { 3 } else { 21 }];
            let reads = registers.map(|register| Operand {
                register,
                value: state[usize::from(register)],
                enabled: true,
            });
            let write = (i != 2)
                .then(|| [Val::from_canonical_usize(i + 13), Val::from_canonical_usize(900 - i)]);
            if let Some(value) = write {
                state[usize::from(registers[2])] = value;
            }
            Row { reads, write }
        })
        .collect::<Vec<_>>();
    let source_tape = Tape(Challenge::from_base_fn(|i| Val::from_canonical_usize(19 + i)));
    let (proof, opened) = twist::prove(&rows, &initial, &state, &mut source_tape.clone()).unwrap();
    let replay = twist::replay(
        3,
        &proof,
        &initial.map(|word| word.map(Challenge::from_base)),
        &state.map(|word| word.map(Challenge::from_base)),
        &mut source_tape.clone(),
        |left, right| {
            assert_eq!(left, right);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(replay.address, opened.address);
    assert_eq!(replay.read_point, opened.read_point);
    assert_eq!(replay.write_point, opened.write_point);
    let address = eq_table(&replay.address);
    let literal = timeline
        .iter()
        .zip(eq_table(&replay.read_point))
        .map(|(registers, time)| {
            let value = registers
                .iter()
                .zip(&address)
                .map(|(&[low, high], &weight)| {
                    weight * (Challenge::from_base(low) + replay.eta * Challenge::from_base(high))
                })
                .sum::<Challenge>();
            time * value
        })
        .sum::<Challenge>();
    assert_eq!(proof.read_state, literal);
}
