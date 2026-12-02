//! Hint queue identity and chronological call carry.
use crate::{
    protocol::hash::BlakePurpose,
    schema::manifest::tree::{Digest, Hasher},
};
use p3_field::AbstractField;
use serde::{Deserialize, Serialize};

const VERSION: u16 = 1;

pub fn queue_empty<T: AbstractField + Copy>(
    hash: &mut impl Hasher<T>,
) -> Result<Digest<T>, &'static str> {
    hash.hash(BlakePurpose::HintQueue, &[T::from_canonical_u16(VERSION), T::zero()])
}
pub fn queue_node<T: AbstractField + Copy>(
    hash: &mut impl Hasher<T>,
    length: &[T; 4],
    tail: &Digest<T>,
) -> Result<Digest<T>, &'static str> {
    hash.hash(BlakePurpose::HintQueue, &queue_node_words(length, tail))
}
pub fn queue_node_words<T: AbstractField>(length: &[T; 4], tail: &Digest<T>) -> Vec<T> {
    let mut words = vec![T::from_canonical_u16(VERSION), T::one()];
    words.extend(length.iter().cloned());
    words.extend(tail.iter().cloned());
    words
}

/// Before/after carry of the chronological simple-call stream. Its canonical
/// hash belongs to the manifest; parent folds authenticate and join both ends.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallState {
    pub queue: Digest,
    pub digest: [u32; 8],
    pub previous_step: u32,
    pub halted: bool,
    pub exit_code: u32,
}
impl CallState {
    pub fn initial(queue: Digest) -> Self {
        Self { queue, digest: [0; 8], previous_step: 0, halted: false, exit_code: 0 }
    }
}
