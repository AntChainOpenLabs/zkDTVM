/// Execution-visible statement digests accumulated by guest commit calls.
///
/// Proof public values, proof shard numbering, and continuity fields are
/// deliberately constructed by the prover after execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExecutionCommitments {
    pub committed_digest: [u32; 8],
}
