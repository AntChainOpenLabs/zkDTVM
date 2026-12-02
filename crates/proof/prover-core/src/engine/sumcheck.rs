//! Sumcheck round interpolation and transcript binding.

use p3_field::{AbstractField, Field};
use serde::{Deserialize, Serialize};

use crate::{
    protocol::{staged::ProtocolDriver, traits::ProofProtocol},
    Challenge,
};

pub trait SumcheckTranscript<E> {
    fn observe(&mut self, value: E);
    fn sample(&mut self) -> E;
}

impl<S: ProofProtocol> SumcheckTranscript<Challenge> for ProtocolDriver<S> {
    fn observe(&mut self, value: Challenge) {
        self.observe_challenge(value);
    }
    fn sample(&mut self) -> Challenge {
        self.sample_challenge()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Cubic<E>(pub [E; 3]);

pub fn evaluate<E: AbstractField + Copy>(values: &[E], point: E) -> E {
    let mut result = E::zero();
    for (i, &value) in values.iter().enumerate() {
        let mut numerator = E::one();
        let mut denominator = E::F::one();
        let xi = E::F::from_canonical_usize(i);
        for j in 0..values.len() {
            if i != j {
                let xj = E::from_canonical_usize(j);
                numerator *= point - xj;
                denominator *= xi - E::F::from_canonical_usize(j);
            }
        }
        result += value * numerator * E::from_f(denominator.inverse());
    }
    result
}

impl<E: AbstractField + Copy> Cubic<E> {
    pub fn bind(&self, claim: &mut E, transcript: &mut impl SumcheckTranscript<E>) -> E {
        let values = [self.0[0], *claim - self.0[0], self.0[1], self.0[2]];
        for value in values {
            transcript.observe(value);
        }
        let challenge = transcript.sample();
        *claim = evaluate(&values, challenge);
        challenge
    }
}
