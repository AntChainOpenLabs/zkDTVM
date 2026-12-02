//! Common global challenges bind every original interface root, member and
//! source geometry first. The caller supplies roots from verified local proofs;
//! this module neither authenticates a root nor derives authority from a packet.
use serde::{Deserialize, Serialize};

pub mod physical;
pub mod profile;
pub mod tree;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemberKind {
    Cpu,
    Function,
    Numeric,
    Memory,
    Static,
    Input,
    Byte,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceDescription {
    pub identity: ::protocol::chip::ChipIdentity,
    pub log_height: usize,
    pub width: usize,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemberDescription {
    pub kind: MemberKind,
    pub sources: Vec<SourceDescription>,
    /// Complete Main-root geometry and its logical global-source mapping.
    /// Production readers require every source to have an original-root index.
    pub root_sources: Vec<SourceDescription>,
    pub source_indices: Vec<Option<usize>>,
}
impl MemberDescription {
    pub fn padded_site_limit(&self) -> u64 {
        1 << if self.kind == MemberKind::Cpu { 26 } else { 28 }
    }
}
#[derive(Clone, Debug)]
pub struct GlobalChallenges<E> {
    pub fingerprints: [(E, E); 3],
}
