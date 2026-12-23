//! Compare the register proof with a literal timeline.

#[test]
fn twist_matches_literal_register_timeline() {
    use core::borrow::BorrowMut;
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

    let mut state = [[Val::zero(); twist::WORD_LIMBS]; twist::REGISTERS];
    state[3] = [Val::from_canonical_u16(2), Val::from_canonical_u16(17), Val::one(), Val::two()];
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
            let write = (i != 2).then(|| {
                [
                    Val::from_canonical_usize(i + 13),
                    Val::from_canonical_usize(900 - i),
                    Val::from_canonical_usize(i * i),
                    Val::two(),
                ]
            });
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
                .map(|(limbs, &weight)| {
                    weight
                        * limbs.iter().rev().fold(Challenge::zero(), |acc, &limb| {
                            Challenge::from_base(limb) + replay.eta * acc
                        })
                })
                .sum::<Challenge>();
            time * value
        })
        .sum::<Challenge>();
    assert_eq!(proof.read_state, literal);

    // Evaluate the read and write openings directly on the register columns.
    let matrix = rows
        .iter()
        .map(|row| {
            let mut columns = [Val::zero(); twist::MAIN_WIDTH];
            let registers: &mut twist::RegisterColumns<Val> = columns.as_mut_slice().borrow_mut();
            registers.write_row(*row);
            columns
        })
        .collect::<Vec<_>>();
    for claim in opened.main_openings(0, 0) {
        let eq = eq_table(&claim.point);
        for factor in claim.factors {
            let mut value = factor.constant;
            for (column, coefficient) in factor.terms {
                value += coefficient
                    * matrix
                        .iter()
                        .zip(&eq)
                        .map(|(row, &weight)| weight * Challenge::from_base(row[column]))
                        .sum::<Challenge>();
            }
            assert_eq!(value, factor.value);
        }
    }

    for factor in 0..6 {
        let mut bad = proof.clone();
        bad.read_ports[1][factor] += Challenge::one();
        assert!(twist::replay(
            3,
            &bad,
            &initial.map(|word| word.map(Challenge::from_base)),
            &state.map(|word| word.map(Challenge::from_base)),
            &mut source_tape.clone(),
            |left, right| if left == right { Ok(()) } else { Err("invalid") }
        )
        .is_err());
    }

    // CpuFull stores effect limbs in these slots relative to the register block.
    // Vary their values and check that no opening references them.
    const REUSED_COLUMNS: [usize; 8] = [0, 2, 3, 12, 14, 15, 26, 27];
    let mut state = [[Val::zero(); twist::WORD_LIMBS]; twist::REGISTERS];
    let initial = state;
    let table = (0usize..128)
        .map(|i| {
            // Exercise all five address bits, then a microstep without an old
            // destination read (row 126) and an all-zero padding row (127).
            let live = i < 126;
            let mut columns = [Val::zero(); twist::MAIN_WIDTH];
            let dst = if live { (i * 13) % 32 } else { 0 };
            let addresses = if live {
                [i % 32, (i * 5 + 7) % 32, dst]
            } else if i == 126 {
                [12, 13, 0]
            } else {
                [0; 3]
            };
            let mut reads = addresses.map(|register| Operand {
                register: register as u8,
                enabled: true,
                value: state[register],
            });
            reads[2].enabled = live;
            let write = (live && dst != 0 && i % 3 != 1).then(|| {
                core::array::from_fn(|limb| Val::from_canonical_usize(i * 11 + 103 * limb))
            });
            if let Some(value) = write {
                state[dst] = value;
            }
            let registers: &mut twist::RegisterColumns<Val> = columns.as_mut_slice().borrow_mut();
            registers.write_row(Row { reads, write });
            if live {
                for column in REUSED_COLUMNS {
                    columns[column] = Val::from_canonical_usize(130 + i + column);
                }
            } else if i == 127 {
                columns.fill(Val::zero());
            }
            columns
        })
        .collect::<Vec<_>>();
    let (proof, claims) = twist::prove_original(
        table.len(),
        |row, column| table[row][column],
        &initial,
        &state,
        &mut source_tape.clone(),
    )
    .unwrap();
    for claim in claims.main_openings(0, 0) {
        let eq = eq_table(&claim.point);
        for factor in claim.factors {
            let mut value = factor.constant;
            for (column, coefficient) in factor.terms {
                assert!(!REUSED_COLUMNS.contains(&column));
                value += coefficient
                    * table
                        .iter()
                        .zip(&eq)
                        .map(|(row, &weight)| weight * Challenge::from_base(row[column]))
                        .sum::<Challenge>();
            }
            assert_eq!(factor.value, value);
        }
    }

    let accepts = |candidate: &twist::Proof<Challenge>| {
        twist::replay(
            7,
            candidate,
            &initial.map(|word| word.map(Challenge::from_base)),
            &state.map(|word| word.map(Challenge::from_base)),
            &mut source_tape.clone(),
            twist::checked,
        )
        .is_ok()
    };
    assert!(accepts(&proof));
    assert_eq!((twist::WRITE_FACTORS, twist::WRITE_ROUND_VALUES), (6, 8));
    for factor in 0..twist::WRITE_FACTORS {
        let mut bad = proof.clone();
        bad.write_port[factor] += Challenge::one();
        assert!(!accepts(&bad));
    }
    for round in 0..7 {
        for sample in 0..twist::WRITE_ROUND_VALUES {
            let mut bad = proof.clone();
            bad.write_rounds[round][sample] += Challenge::one();
            assert!(!accepts(&bad));
        }
        let mut bad = proof.clone();
        bad.read_rounds[round][7] += Challenge::one();
        assert!(!accepts(&bad));
    }
}
