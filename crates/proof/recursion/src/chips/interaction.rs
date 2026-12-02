#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RecursionInteractionIdx(pub usize);

/// Whether a lowered recursion interaction is keyed by proof index.
///
/// Global/provider interactions omit proof index and per-proof interactions
/// include it as the second field. Their `RecursionInteractionIdx` allocation
/// domains must stay disjoint; otherwise a global/provider interaction can
/// collide with proof-indexed semantics under the same logical bus id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RecursionInteractionIndexSpace {
    Global,
    PerProof,
}
