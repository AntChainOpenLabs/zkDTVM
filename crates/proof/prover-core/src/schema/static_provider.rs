//! Immutable application dictionaries and their independently rooted preprocessing.

use crate::{
    protocol::{
        hash::{BlakePurpose, ByteDigest},
        traits::{ProofProtocol, ProverData},
        HartSuite as S,
    },
    schema::manifest::tree::{Digest, Hasher},
};
use p3_field::AbstractField;
use p3_matrix::Dimensions;
use pcs::whir::{
    mlpcs::{MlCommitOptions, MlPCS},
    PairedBatchKind,
};
use serde::{Deserialize, Serialize};

const VERSION: u16 = 1;

// The real-row flag and ROM selector precede the instruction index and target/opcode.
pub const PROGRAM_ROM_PC_COLUMN: usize = 2;

/// Both immutable catalogs belong to application setup, before private input.
/// Their dynamic multiplicity columns live only in bounded Boundary members.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CatalogKind {
    Program,
    Image,
}
impl CatalogKind {
    pub fn tag(self) -> usize {
        match self {
            Self::Program => 0,
            Self::Image => 1,
        }
    }

    /// Number of preprocessed columns in one dictionary row.
    pub const fn width(self) -> usize {
        match self {
            Self::Program => 51,
            Self::Image => 12,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CatalogAuthority {
    pub kind: CatalogKind,
    pub count: usize,
    pub tree_height: usize,
    pub root: Digest,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CatalogWindow {
    pub root: Digest,
    pub siblings: Vec<Digest>,
}
const CATALOG_TAG: u16 = 0x4341;
pub fn catalog_empty<T: AbstractField + Copy>(
    hash: &mut impl Hasher<T>,
    kind: CatalogKind,
    index: &[T; 4],
) -> Result<Digest<T>, &'static str> {
    let mut words = vec![
        T::from_canonical_u16(CATALOG_TAG),
        T::from_canonical_u16(VERSION),
        T::from_canonical_usize(kind.tag()),
    ];
    words.extend(*index);
    hash.hash(BlakePurpose::ManifestEmpty, &words)
}
pub fn catalog_node<T: AbstractField + Copy>(
    hash: &mut impl Hasher<T>,
    kind: CatalogKind,
    level: usize,
    left: &Digest<T>,
    right: &Digest<T>,
) -> Result<Digest<T>, &'static str> {
    let mut words = vec![
        T::from_canonical_u16(CATALOG_TAG),
        T::from_canonical_u16(VERSION),
        T::from_canonical_usize(kind.tag()),
        T::from_canonical_usize(level),
    ];
    words.extend(*left);
    words.extend(*right);
    hash.hash(BlakePurpose::ManifestNode, &words)
}
pub fn leaf<T: AbstractField + Copy>(
    hash: &mut impl Hasher<T>,
    kind: CatalogKind,
    index: &[T; 4],
    count: &[T; 2],
    height: T,
    root: &Digest<T>,
) -> Result<Digest<T>, &'static str> {
    let mut words =
        vec![T::from_canonical_u16(0x5350), T::one(), T::from_canonical_usize(kind.tag())];
    words.extend(*index);
    words.extend(*count);
    words.push(height);
    words.extend(*root);
    hash.hash(BlakePurpose::ManifestLeaf, &words)
}
pub fn header<T: AbstractField + Copy>(
    hash: &mut impl Hasher<T>,
    kind: CatalogKind,
    count: &[T; 4],
    tree_height: usize,
    block_height: usize,
    body: &Digest<T>,
) -> Result<Digest<T>, &'static str> {
    let mut words =
        vec![T::from_canonical_u16(0x5350), T::one(), T::from_canonical_usize(kind.tag())];
    words.extend(*count);
    words.extend([T::from_canonical_usize(tree_height), T::from_canonical_usize(block_height)]);
    words.extend(*body);
    hash.hash(BlakePurpose::ManifestHeader, &words)
}

/// One independently authorized original P commitment, retained across native
/// provider packets. It never enters a Main batch or an aggregate P root.
pub struct PreprocessingSource {
    pub root: ByteDigest,
    pub dimensions: Vec<Dimensions>,
    sources: Vec<crate::engine::backend::OriginalMatrix>,
    data: ProverData<S>,
}
impl PreprocessingSource {
    pub fn commit(config: &S, sources: Vec<crate::engine::backend::OriginalMatrix>) -> Self {
        let (root, data) = config.pcs().commit_with_options(
            sources.iter().map(AsRef::as_ref).collect(),
            MlCommitOptions::paired(PairedBatchKind::Preprocessed),
        );
        Self {
            root,
            dimensions: sources.iter().map(|matrix| matrix.dimensions()).collect(),
            sources,
            data,
        }
    }
    pub fn sources(&self) -> &[crate::engine::backend::OriginalMatrix] {
        &self.sources
    }
    pub fn prover_data(&self) -> &ProverData<S> {
        &self.data
    }
}
