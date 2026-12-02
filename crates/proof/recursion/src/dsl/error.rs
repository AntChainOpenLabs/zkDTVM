use std::{error::Error, fmt};

#[derive(Debug)]
pub enum RecursionAssemblyError {
    InvalidProgram(String),
    Record(String),
    SealTooLarge { bytes: usize, limit: usize },
    SealTooWide { width: usize, limit: usize },
}

impl fmt::Display for RecursionAssemblyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidProgram(message) => {
                write!(f, "invalid recursion program: {message}")
            }
            Self::Record(message) => write!(f, "recursion record build failed: {message}"),
            Self::SealTooLarge { bytes, limit } => {
                write!(f, "bare Seal is {bytes} bytes, limit {limit}")
            }
            Self::SealTooWide { width, limit } => {
                write!(f, "Seal physical width is {width}, trusted limit {limit}")
            }
        }
    }
}

impl Error for RecursionAssemblyError {}

pub type RecursionAssemblyResult<T> = Result<T, RecursionAssemblyError>;

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum WhirRecordError {
    InvalidCompactProof {
        relation: &'static str,
    },
    MissingTranscriptEvent {
        tidx: usize,
    },
    TranscriptEventKindMismatch {
        tidx: usize,
        expected: crate::dsl::system::RecursionTranscriptEventKind,
        actual: crate::dsl::system::RecursionTranscriptEventKind,
    },
    MerkleUnionNodeMismatch {
        proof_idx: usize,
        commit_id: usize,
        level: usize,
        idx: usize,
    },
}
