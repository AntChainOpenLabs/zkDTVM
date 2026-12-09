//! Recursion program and witness records.

use crate::seal::config::F;
pub use prover_core::protocol::transcript::{
    BlakeTranscriptRecord as RecursionTranscriptRecord,
    TranscriptEvent as RecursionTranscriptEvent,
    TranscriptEventKind as RecursionTranscriptEventKind,
};

use core::marker::PhantomData;
use p3_field::{AbstractField, PrimeField32};
use protocol::RECURSION_NUM_PV_ELTS;
use prover_core::schema::statement::Statement;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RecursionRecord {
    pub(crate) blake: crate::chips::transcript::blake3::BlakeRecord,
    pub(crate) statement: Option<Statement>,
    pub(crate) proof_records: Vec<RecursionProofRecord>,
    pub(crate) regional_terminal_demand: [usize; 4],
    pub(crate) range: RecursionRangePool,
    pub arithmetic: crate::chips::machine::ArithmeticRows,
    pub bindings: BTreeMap<usize, Vec<Vec<F>>>,
}

impl RecursionRecord {
    /// Invocation-owned backing, excluding proof material shared with the child.
    pub fn owned_bytes(&self) -> usize {
        use pcs::whir::whir_types::vector_owned_bytes as v;
        self.arithmetic.owned_bytes()
            + self.bindings.values().map(|rows| v(rows, |row| v(row, |_| 0))).sum::<usize>()
            + self.blake.owned_bytes()
            + v(&self.proof_records, |r| {
                v(&r.transcript.events, |_| 0)
                    + v(&r.transcript.flushes, |_| 0)
                    + v(&r.transcript.candidates, |_| 0)
                    + v(&r.prep_projection, |_| 0)
                    + v(&r.catalogue_sources, |_| 0)
                    + v(&r.merkle_path.rows, |_| 0)
                    + v(&r.merkle_path.merges, |_| 0)
                    + v(&r.proof_shape.chips, |_| 0)
                    + r.whir.compact.as_ref().map_or(0, |compact| compact.owned_bytes())
                    + v(&r.whir.twiddle_mults, |_| 0)
            })
    }

    pub fn from_raw_parts(
        proof_records: Vec<RecursionProofRecord>,
        statement: Option<Statement>,
    ) -> Self {
        Self { proof_records, statement, ..Self::default() }
    }

    pub fn proof_records(&self) -> &[RecursionProofRecord] {
        &self.proof_records
    }

    pub fn blake_sources(&self) -> crate::chips::transcript::blake3::BlakeSources<'_> {
        self.blake.sources(&self.proof_records)
    }

    pub fn presort_blake_inputs(&mut self) {
        self.blake.presort_inputs();
    }

    pub fn statement(&self) -> Option<&Statement> {
        self.statement.as_ref()
    }

    pub(crate) fn set_statement(&mut self, statement: Statement) {
        self.statement = Some(statement);
    }

    pub fn range(&self) -> &RecursionRangePool {
        &self.range
    }
}

impl RecursionRecord {
    pub fn merge_dependencies(&mut self, other: &mut Self) {
        self.proof_records.append(&mut other.proof_records);
        debug_assert!(
            {
                let mut seen = BTreeSet::new();
                self.proof_records.iter().all(|record| seen.insert(record.proof_idx))
            },
            "duplicate recursion proof source"
        );
        if !other.arithmetic.is_empty() || !other.bindings.is_empty() {
            assert!(
                self.arithmetic.is_empty() && self.bindings.is_empty(),
                "independent arithmetic programs cannot be merged"
            );
            self.arithmetic = core::mem::take(&mut other.arithmetic);
            self.bindings = core::mem::take(&mut other.bindings);
        }
        self.blake.append(core::mem::take(&mut other.blake));
        self.range.append(&mut other.range);
    }

    pub fn public_values<AF: AbstractField>(&self) -> Vec<AF> {
        let Some(statement) = &self.statement else {
            return vec![AF::zero(); RECURSION_NUM_PV_ELTS];
        };
        statement
            .fields()
            .into_iter()
            .map(|value| AF::from_canonical_u32(value.as_canonical_u32()))
            .collect()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecursionProofRecord {
    pub proof_idx: usize,
    pub transcript: RecursionTranscriptRecord,
    pub merkle_path: RecursionMerklePathRecord,
    pub proof_shape: RecursionProofShapeRecord,
    pub whir: RecursionWhirRecord,
    pub prep_projection: Vec<crate::readers::reader::projection::Contribution>,
    pub catalogue_sources: Vec<usize>,
    pub catalogue_len: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecursionWhirOpenedEvalPublication {
    pub batch_id: usize,
    pub batch_pos: usize,
    pub chip_idx: usize,
    pub value_idx: usize,
    pub multiplicity: u32,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecursionWhirRecord {
    pub compact: Option<crate::chips::whir::compact::CompactRecord>,
    pub twiddle_mults: Vec<[u32; 3]>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecursionMerklePathRecord {
    rows: Vec<RecursionMerklePathRow>,
    pub(crate) merges: Vec<crate::chips::transcript::blake3::MergeSource>,
}

impl RecursionMerklePathRecord {
    pub fn push_row(&mut self, row: RecursionMerklePathRow) {
        self.rows.push(row);
    }

    #[doc(hidden)]
    pub fn install_rows(
        &mut self,
        rows: Vec<RecursionMerklePathRow>,
        merges: Vec<crate::chips::transcript::blake3::MergeSource>,
    ) {
        assert!(self.rows.is_empty(), "Merkle rows installed into a non-empty record");
        self.rows = rows;
        self.merges = merges;
    }

    pub fn rows(&self) -> &[RecursionMerklePathRow] {
        &self.rows
    }

    pub fn row_count(&self) -> usize {
        self.rows.len()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RecursionMerklePathOp {
    LeafAbsorb,
    LeafResult,
    PathCompress,
    InjectCompress,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecursionMerklePathRow {
    pub proof_idx: usize,
    pub op: RecursionMerklePathOp,
    pub unit_key: usize,
    pub commit_id: usize,
    pub level: usize,
    pub injects: usize,
    pub block_idx: usize,
    pub cur_idx: usize,
    pub next_idx: usize,
    pub left_idx: usize,
    pub left_cnt: usize,
    pub right_cnt: usize,
    pub root_cnt: usize,
    pub absorb_cnt: usize,
    pub is_last: bool,
    pub is_leaf_last: bool,
    pub chunk: [F; 16],
    pub chunk_mask: [bool; 16],
    /// Complete 64-byte block as LE16 limbs; node input is raw left || right.
    pub input: [F; 32],
    pub before_h: [F; 16],
    pub output: [F; 16],
    pub length: u32,
}
impl RecursionMerklePathRow {
    pub fn is_leaf_absorb(&self) -> bool {
        matches!(self.op, RecursionMerklePathOp::LeafAbsorb)
    }
    pub fn is_node(&self) -> bool {
        matches!(
            self.op,
            RecursionMerklePathOp::PathCompress | RecursionMerklePathOp::InjectCompress
        )
    }
    pub fn is_result(&self) -> bool {
        matches!(self.op, RecursionMerklePathOp::LeafResult)
    }
    pub fn hash_last(&self) -> bool {
        64 * self.block_idx + self.used_bytes() == self.length as usize
    }
    pub fn used_bytes(&self) -> usize {
        if self.is_node() {
            64
        } else {
            4 * self.chunk_mask.iter().filter(|&&b| b).count()
        }
    }
    pub fn message(&self) -> [u8; 64] {
        let mut message = [0u8; 64];
        for (field, bytes) in self.input.iter().zip(message.chunks_exact_mut(2)) {
            bytes.copy_from_slice(&(field.as_canonical_u32() as u16).to_le_bytes());
        }
        message
    }
    pub fn leaf_rows(
        proof_idx: usize,
        unit_key: usize,
        commit_id: usize,
        (level, injects): (usize, usize),
        cur_idx: usize,
        chunks: &[([F; 8], [bool; 8])],
        merges: &mut Vec<crate::chips::transcript::blake3::MergeSource>,
    ) -> Vec<Self> {
        use prover_core::protocol::{hash::BlakePurpose, statement::encode_fields};
        assert!(!chunks.is_empty(), "Merkle leaf must contain fields");
        let mut fields = Vec::new();
        for (i, (chunk, mask)) in chunks.iter().enumerate() {
            let live = mask.iter().take_while(|&&v| v).count();
            assert!(live > 0 && mask[live..].iter().all(|&v| !v));
            assert!(i + 1 == chunks.len() || live == 8, "partial non-final leaf chunk");
            fields.extend_from_slice(&chunk[..live]);
        }
        let bytes = encode_fields(&fields);
        use blake3_air::blake3::stream::{visit_message, Event};
        use prover_core::protocol::{blake3, hash::digest_limbs};
        let mut rows =
            Vec::with_capacity(bytes.len().div_ceil(64) + usize::from(bytes.len() > 1024));
        let digest = visit_message(BlakePurpose::Leaf, &bytes, |event| {
            let (offset, input, output) = match event {
                Event::Data { offset, input, output } => (offset, input, output),
                Event::Merge { start, count, root, input, output } => {
                    merges.push(crate::chips::transcript::blake3::MergeSource {
                        scope: [
                            proof_idx as u32,
                            BlakePurpose::Leaf as u32,
                            0, // Merkle source family.
                            commit_id as u32,
                            unit_key as u32,
                            level as u32,
                            cur_idx as u32,
                            fields.len() as u32,
                            injects as u32,
                        ],
                        start,
                        count,
                        root_length: root.then_some(bytes.len() as u32),
                        input,
                        output,
                    });
                    return;
                }
            };
            let block_idx = offset as usize / 64;
            let start = offset as usize / 4;
            let used = usize::from(input.block_len) / 4;
            rows.push(Self {
                proof_idx,
                op: RecursionMerklePathOp::LeafAbsorb,
                unit_key,
                commit_id,
                level,
                injects,
                block_idx,
                cur_idx,
                next_idx: cur_idx,
                left_idx: 0,
                left_cnt: 0,
                right_cnt: 0,
                root_cnt: 0,
                absorb_cnt: 1,
                is_last: false,
                is_leaf_last: offset as usize + usize::from(input.block_len) == bytes.len(),
                chunk: core::array::from_fn(|i| {
                    fields.get(start + i).copied().unwrap_or(F::zero())
                }),
                chunk_mask: core::array::from_fn(|i| i < used),
                input: core::array::from_fn(|i| {
                    F::from_canonical_u16((input.block[i / 2] >> (16 * (i % 2))) as u16)
                }),
                before_h: digest_limbs(&blake3::bytes(input.cv)),
                output: digest_limbs(&blake3::bytes(output)),
                length: bytes.len() as u32,
            });
        });
        if bytes.len() > 1024 {
            let mut result = *rows.last().unwrap();
            result.op = RecursionMerklePathOp::LeafResult;
            result.block_idx = bytes.len().div_ceil(64);
            result.is_leaf_last = false;
            result.chunk = [F::zero(); 16];
            result.chunk_mask = [false; 16];
            result.input = [F::zero(); 32];
            result.before_h = [F::zero(); 16];
            result.output = digest_limbs(&digest);
            rows.push(result);
        }
        rows
    }
    pub fn path_compress(
        proof_idx: usize,
        commit_id: usize,
        level: usize,
        cur_idx: usize,
        digest: [F; 16],
        sibling: [F; 16],
        is_last: bool,
    ) -> Self {
        let odd = cur_idx & 1 == 1;
        let (left, right) = if odd { (sibling, digest) } else { (digest, sibling) };
        let mut row = Self::node(proof_idx, commit_id, level, cur_idx, left, right, is_last, false);
        row.next_idx = cur_idx >> 1;
        row.left_idx = row.next_idx * 2;
        row.left_cnt = usize::from(!odd);
        row.right_cnt = usize::from(odd);
        row
    }
    pub fn inject_compress(
        proof_idx: usize,
        commit_id: usize,
        level: usize,
        cur_idx: usize,
        digest: [F; 16],
        injected: [F; 16],
        is_last: bool,
    ) -> Self {
        Self::node(proof_idx, commit_id, level, cur_idx, digest, injected, is_last, true)
    }
    fn node(
        proof_idx: usize,
        commit_id: usize,
        level: usize,
        cur_idx: usize,
        left: [F; 16],
        right: [F; 16],
        is_last: bool,
        inject: bool,
    ) -> Self {
        use prover_core::protocol::{
            hash::{digest_limbs, BlakePurpose},
            statement::{digest_bytes, hash_bytes},
        };
        let mut bytes = [0u8; 64];
        bytes[..32].copy_from_slice(&digest_bytes(&left).expect("canonical Merkle digest"));
        bytes[32..].copy_from_slice(&digest_bytes(&right).expect("canonical Merkle digest"));
        Self {
            proof_idx,
            op: if inject {
                RecursionMerklePathOp::InjectCompress
            } else {
                RecursionMerklePathOp::PathCompress
            },
            unit_key: 0,
            commit_id,
            level,
            injects: 0,
            block_idx: 0,
            cur_idx,
            next_idx: cur_idx,
            left_idx: cur_idx,
            left_cnt: 1,
            right_cnt: 1,
            root_cnt: usize::from(is_last),
            absorb_cnt: 0,
            is_last,
            is_leaf_last: false,
            chunk: [F::zero(); 16],
            chunk_mask: [false; 16],
            input: core::array::from_fn(|i| if i < 16 { left[i] } else { right[i - 16] }),
            before_h: {
                let h = BlakePurpose::Node.key_words();
                core::array::from_fn(|i| F::from_canonical_u16((h[i / 2] >> (16 * (i % 2))) as u16))
            },
            output: digest_limbs(&hash_bytes(BlakePurpose::Node, &bytes)),
            length: 64,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecursionProofShapeRecord {
    pub chips: Vec<RecursionProofShapeChip>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecursionProofShapeChip {
    pub static_chip_id: usize,
    pub stable_air_id: u32,
}

/// Setup-owned arithmetic program for one recursion stage.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct RecursionProgram<Fld> {
    arithmetic: Arc<crate::dsl::circuit::Program>,
    #[serde(skip)]
    marker: PhantomData<Fld>,
}

impl<Fld> Default for RecursionProgram<Fld> {
    fn default() -> Self {
        Self::for_arithmetic(Arc::default())
    }
}

impl<Fld> RecursionProgram<Fld> {
    pub fn for_arithmetic(arithmetic: Arc<crate::dsl::circuit::Program>) -> Self {
        Self { arithmetic, marker: PhantomData }
    }

    pub fn arithmetic(&self) -> &crate::dsl::circuit::Program {
        &self.arithmetic
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecursionRangePool {
    counts: [u32; 256],
}

impl Default for RecursionRangePool {
    fn default() -> Self {
        Self { counts: [0; 256] }
    }
}

impl RecursionRangePool {
    pub fn record_byte(&mut self, value: u8) {
        self.record_byte_count(value, 1);
    }

    pub fn record_byte_count(&mut self, value: u8, amount: u32) {
        let count = &mut self.counts[usize::from(value)];
        *count = count.checked_add(amount).expect("range multiplicity overflow");
    }

    pub fn counts(&self) -> impl Iterator<Item = (usize, u32)> + '_ {
        self.counts.iter().copied().enumerate().filter(|&(_, count)| count != 0)
    }

    pub fn append(&mut self, other: &mut Self) {
        for (count, other) in self.counts.iter_mut().zip(&mut other.counts) {
            *count =
                count.checked_add(core::mem::take(other)).expect("range multiplicity overflow");
        }
    }

    pub fn unique_count(&self) -> usize {
        self.counts().count()
    }
}
