use p3_field::AbstractField;
use prover_core::{
    engine::{
        gkr::{self, Denominators, LeafBlock, LeafRun, LeafSource, Multiplicity},
        sumcheck::SumcheckTranscript,
    },
    protocol::{Challenge as E, Val as F},
};

struct Leaves {
    runs: Vec<LeafRun<E>>,
    values: Vec<[E; 2]>,
}

impl LeafSource<E> for Leaves {
    fn runs(&self) -> &[LeafRun<E>] {
        &self.runs
    }

    fn read(&self, run: usize, offset: usize, len: usize) -> LeafBlock<E> {
        let start = self.runs[run].start + offset;
        let slice = &self.values[start..start + len];
        LeafBlock {
            multiplicity: Multiplicity::Extension(slice.iter().map(|value| value[0]).collect()),
            denominators: Denominators::Literal(slice.iter().map(|value| value[1]).collect()),
        }
    }
}

#[derive(Clone)]
struct Tape(E);

impl SumcheckTranscript<E> for Tape {
    fn observe(&mut self, value: E) {
        self.0 = (self.0 + value + E::two()).square();
    }

    fn sample(&mut self) -> E {
        self.0 = self.0.cube() + E::from_canonical_u32(31);
        self.0
    }
}

#[test]
fn terminal_gkr_binds_the_literal_multilinear_leaf_claim() {
    let multiplicity = E::from_canonical_u32(7);
    let denominator = E::from_canonical_u32(11);
    let mut values = vec![[multiplicity, denominator]; 6];
    values.extend([[-multiplicity, denominator]; 6]);
    values.extend((12..16).map(|index| [E::zero(), E::from_canonical_usize(index)]));
    let runs = [
        LeafRun { start: 0, len: 6, constant: Some(values[0]) },
        LeafRun { start: 6, len: 6, constant: Some(values[6]) },
        LeafRun { start: 12, len: 4, constant: None },
    ];
    let mut source = Leaves { runs: runs.into(), values: values.clone() };
    for seed in [E::zero(), E::from_canonical_u32(19)] {
        let (proof, claim) = gkr::prove_seal::<F, E>(4, &mut source, &mut Tape(seed)).unwrap();
        assert_eq!(proof.root_denominator, values.iter().map(|value| value[1]).product());
        let verified = gkr::verify_seal(4, &proof, &mut Tape(seed)).unwrap();
        assert_eq!(verified.point, claim.point);
        assert_eq!(verified.weights, claim.weights);
        let expected = values
            .iter()
            .enumerate()
            .map(|(index, value)| {
                let weight = verified
                    .point
                    .iter()
                    .enumerate()
                    .map(|(bit, &r)| if index >> (3 - bit) & 1 == 1 { r } else { E::one() - r })
                    .product::<E>();
                weight * (value[0] * verified.weights[0] + value[1] * verified.weights[1])
            })
            .sum::<E>();
        assert_eq!(verified.claim, expected);
        assert_eq!(claim.claim, expected);
    }
}
