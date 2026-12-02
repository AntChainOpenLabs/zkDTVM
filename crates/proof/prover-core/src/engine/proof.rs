//! Native proving keys and proof messages.

pub use crate::engine::keys::{ProvingKey, VerifyingKey};

/// Transfer original authentication state to its query owner. Algebra keeps
/// immutable raw rows and commitment facts, without retaining encoded trees.
pub fn detach_original<S: ProofProtocol, M, Data>(
    data: UnitMainData<S, M, Data>,
) -> (UnitMainData<S, M, ()>, Data) {
    let UnitMainData {
        compressed_traces,
        main_commit,
        main_data,
        chip_ordering,
        public_values,
        pcs_stack_log_height,
    } = data;
    (
        UnitMainData {
            compressed_traces,
            main_commit,
            main_data: (),
            chip_ordering,
            public_values,
            pcs_stack_log_height,
        },
        main_data,
    )
}

use crate::ir::air::ChipIdentity;
use core::fmt::Debug;
use hashbrown::HashMap;
use serde::{Deserialize, Serialize};

use crate::protocol::traits::{Challenge, Commitment, OpeningProof, ProofProtocol, Val};
use p3_matrix::Dimensions;

// Unit data

/// Unit data: holds compressed main traces and PCS commitment data.
pub struct UnitMainData<S: ProofProtocol, M, P> {
    pub compressed_traces: Vec<(ChipIdentity, M)>,
    pub main_commit: Commitment<S>,
    pub main_data: P,
    /// The PCS stacking height used by this shard's main commitment.
    pub pcs_stack_log_height: Option<usize>,
    pub chip_ordering: HashMap<ChipIdentity, usize>,
    pub public_values: Vec<Val>,
}

// Commitment

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnitCommitment<C> {
    pub main_commit: C,
}

/// Native proof messages and the claimed PCS matrix layout.
/// Verifiers authenticate dimensions and AIR order against the trusted verifying key.
#[derive(Serialize, Deserialize, Clone)]
#[serde(bound = "")]
pub struct Proof<S: ProofProtocol> {
    pub suite_identity: crate::protocol::traits::SuiteIdentity<S>,
    pub terminal: Option<crate::engine::row_protocol::TerminalProof<Challenge>>,
    #[serde(deserialize_with = "crate::protocol::canonical::deserialize::<Val, _, _>")]
    pub commitment: UnitCommitment<Commitment<S>>,
    #[serde(deserialize_with = "crate::protocol::canonical::deserialize::<Val, _, _>")]
    pub opening_proof: OpeningProof<S>,
    pub dimensions: Vec<Vec<Dimensions>>,
    pub chip_ordering: HashMap<ChipIdentity, usize>,
    #[serde(deserialize_with = "crate::protocol::canonical::deserialize::<Val, _, _>")]
    pub public_values: Vec<Val>,
}

impl<S: ProofProtocol> Debug for Proof<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Proof").finish()
    }
}

impl<S: ProofProtocol> Proof<S> {
    /// Actual vector/string capacities and hash-table buckets owned by this
    /// result. The concrete PCS owner supplies its nested opening footprint.
    pub fn owned_bytes(&self, opening: impl Fn(&OpeningProof<S>) -> usize) -> usize {
        use pcs::whir::whir_types::vector_owned_bytes as vec_bytes;
        let names = if self.chip_ordering.capacity() == 0 {
            0
        } else {
            (self.chip_ordering.capacity() + 1).next_power_of_two()
                * (std::mem::size_of::<(ChipIdentity, usize)>() + 1)
                + 16
        } + self.chip_ordering.keys().map(ChipIdentity::owned_bytes).sum::<usize>();
        let mut bytes = std::mem::size_of::<Self>()
            + names
            + vec_bytes(&self.dimensions, |batch| vec_bytes(batch, |_| 0))
            + vec_bytes(&self.public_values, |_| 0)
            + opening(&self.opening_proof);
        if let Some(t) = &self.terminal {
            bytes += vec_bytes(&t.log_heights, |_| 0)
                + vec_bytes(&t.gkr.layers, |layer| vec_bytes(&layer.rounds, |_| 0))
                + vec_bytes(&t.joint.rounds, |round| vec_bytes(round, |_| 0))
                + vec_bytes(&t.endpoint.layers, |layer| vec_bytes(&layer.rounds, |_| 0));
        }
        bytes
    }
}
