//! Recursion AIRs, proof recording, and Bridge/Fold/Apex/Seal stages.
//!
//! AIR families either share an identity across stages or bind their symbolic
//! constraints and fixed program data to a stage. Dynamic Fold depth and trace
//! height are not AIR identity dimensions.

pub mod chips;
pub mod dsl;
pub mod readers;
pub mod seal;
pub use readers::forest::{join_fragments, prepare_fragment_join};

pub use seal::proof::SealProof;

#[cfg(test)]
extern crate self as recursion;
