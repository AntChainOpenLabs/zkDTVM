//! Owned verifier AIR program representation lowered from `prover_core::ir::program::Program`,
//! reusing `zkdtvm_verifier::air` AST types as the single owner.

use core::fmt;

use p3_field::{AbstractExtensionField, PrimeField32};
use prover_core::{
    ir::{
        air::stable_air_id,
        program::{
            Known as CoreKnown, Node as CoreNode, Program as CoreProgram, Source as CoreSource,
        },
    },
    protocol::{Challenge, Val},
};
use whir_verify::{Digest, Ext5, KoalaBear};
use zkdtvm_verifier::air::{Chip, Known, Lookup, Node, Operation, Source};

const CATALOG_CONTEXT: &str = "zkdtvm-pq/verifier-catalog-v1";

#[derive(Clone)]
pub struct VerifierChip {
    pub name: String,
    pub stable_id: u32,
    pub prep_width: u16,
    pub main_width: u16,
    pub joint_degree: u8,
    pub nodes: Vec<Node>,
    pub gates: Vec<u16>,
    pub lookups: Vec<Lookup>,
}

impl fmt::Debug for VerifierChip {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VerifierChip")
            .field("name", &self.name)
            .field("stable_id", &self.stable_id)
            .field("prep_width", &self.prep_width)
            .field("main_width", &self.main_width)
            .field("joint_degree", &self.joint_degree)
            .field("nodes", &self.nodes.len())
            .field("gates", &self.gates.len())
            .field("lookups", &self.lookups.len())
            .finish()
    }
}

/// Authenticated collection of verifier AIR programs paired with its protocol and table digests.
#[derive(Clone, Debug)]
pub struct VerifierCatalog {
    pub protocol_id: Digest,
    pub table_digest: Digest,
    pub(crate) chips: Vec<VerifierChip>,
}

fn convert_ext5(value: Challenge) -> Ext5 {
    let limbs: &[Val] = value.as_base_slice();
    Ext5(core::array::from_fn(|i| KoalaBear::from_canonical(limbs[i].as_canonical_u32()).unwrap()))
}

impl VerifierChip {
    pub fn as_seal_chip(&self) -> Chip<'_> {
        Chip {
            name: &self.name,
            stable_id: self.stable_id,
            prep_width: self.prep_width,
            main_width: self.main_width,
            joint_degree: self.joint_degree,
            nodes: &self.nodes,
            gates: &self.gates,
            lookups: &self.lookups,
        }
    }

    pub fn from_core(name: String, program: &CoreProgram<Challenge>) -> Result<Self, &'static str> {
        let stable_id = stable_air_id(&name);
        let prep_width = u16::try_from(program.prep_width).map_err(|_| "prep_width u16")?;
        let main_width = u16::try_from(program.main_width).map_err(|_| "main_width u16")?;
        let joint_degree = u8::try_from(program.joint_degree()).map_err(|_| "joint_degree u8")?;
        let mut nodes = Vec::with_capacity(program.nodes.len());
        for (node, info) in program.nodes.iter().zip(&program.info) {
            let operation = match *node {
                CoreNode::Source(CoreSource::Prep(c)) => {
                    Operation::Source(Source::Prep(u16::try_from(c).map_err(|_| "prep col u16")?))
                }
                CoreNode::Source(CoreSource::Main(c)) => {
                    Operation::Source(Source::Main(u16::try_from(c).map_err(|_| "main col u16")?))
                }
                CoreNode::Known(CoreKnown::Public(i)) => {
                    Operation::Known(Known::Public(u8::try_from(i).map_err(|_| "public u8")?))
                }
                CoreNode::Known(CoreKnown::Alpha) => Operation::Known(Known::Alpha),
                CoreNode::Known(CoreKnown::BetaPower(k)) => Operation::Known(Known::BetaPower(
                    u16::try_from(k).map_err(|_| "beta power u16")?,
                )),
                CoreNode::Known(CoreKnown::First) => Operation::Known(Known::First),
                CoreNode::Known(CoreKnown::Last) => Operation::Known(Known::Last),
                CoreNode::Known(CoreKnown::Index) => Operation::Known(Known::Index),
                CoreNode::Known(_) => return Err("unsupported Known node in PQ terminal AIR"),
                CoreNode::Constant(val) => Operation::Constant(convert_ext5(val)),
                CoreNode::Add(a, b) => Operation::Add(
                    u16::try_from(a).map_err(|_| "node idx u16")?,
                    u16::try_from(b).map_err(|_| "node idx u16")?,
                ),
                CoreNode::Sub(a, b) => Operation::Sub(
                    u16::try_from(a).map_err(|_| "node idx u16")?,
                    u16::try_from(b).map_err(|_| "node idx u16")?,
                ),
                CoreNode::Neg(a) => Operation::Neg(u16::try_from(a).map_err(|_| "node idx u16")?),
                CoreNode::Mul(a, b) => Operation::Mul(
                    u16::try_from(a).map_err(|_| "node idx u16")?,
                    u16::try_from(b).map_err(|_| "node idx u16")?,
                ),
            };
            nodes.push(Node {
                operation,
                row_degree: u8::try_from(info.row_degree).map_err(|_| "row_degree u8")?,
                witness_degree: u8::try_from(info.witness_degree)
                    .map_err(|_| "witness_degree u8")?,
                multiplication_depth: u8::try_from(info.depth).map_err(|_| "depth u8")?,
            });
        }
        let gates = program
            .gates
            .iter()
            .map(|&g| u16::try_from(g).map_err(|_| "gate idx u16"))
            .collect::<Result<Vec<_>, _>>()?;
        let lookups = program
            .lookups
            .iter()
            .map(|l| {
                Ok(Lookup {
                    denominator: u16::try_from(l.denominator).map_err(|_| "lookup denom u16")?,
                    multiplicity: u16::try_from(l.multiplicity).map_err(|_| "lookup mult u16")?,
                    send: l.send,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { name, stable_id, prep_width, main_width, joint_degree, nodes, gates, lookups })
    }

    fn hash_into(&self, h: &mut blake3::Hasher) {
        h.update(&(self.name.len() as u32).to_le_bytes());
        h.update(self.name.as_bytes());
        h.update(&self.stable_id.to_le_bytes());
        h.update(&self.prep_width.to_le_bytes());
        h.update(&self.main_width.to_le_bytes());
        h.update(&[self.joint_degree]);
        h.update(&(self.nodes.len() as u32).to_le_bytes());
        for node in &self.nodes {
            match node.operation {
                Operation::Source(Source::Prep(c)) => {
                    h.update(&[0]);
                    h.update(&c.to_le_bytes());
                }
                Operation::Source(Source::Main(c)) => {
                    h.update(&[1]);
                    h.update(&c.to_le_bytes());
                }
                Operation::Known(Known::Public(i)) => {
                    h.update(&[2, i]);
                }
                Operation::Known(Known::Alpha) => {
                    h.update(&[3]);
                }
                Operation::Known(Known::BetaPower(k)) => {
                    h.update(&[4]);
                    h.update(&k.to_le_bytes());
                }
                Operation::Known(Known::First) => {
                    h.update(&[5]);
                }
                Operation::Known(Known::Last) => {
                    h.update(&[6]);
                }
                Operation::Known(Known::Index) => {
                    h.update(&[7]);
                }
                Operation::Constant(val) => {
                    h.update(&[8]);
                    for limb in val.0 {
                        h.update(&limb.canonical().to_le_bytes());
                    }
                }
                Operation::Add(a, b) => {
                    h.update(&[9]);
                    h.update(&a.to_le_bytes());
                    h.update(&b.to_le_bytes());
                }
                Operation::Sub(a, b) => {
                    h.update(&[10]);
                    h.update(&a.to_le_bytes());
                    h.update(&b.to_le_bytes());
                }
                Operation::Neg(a) => {
                    h.update(&[11]);
                    h.update(&a.to_le_bytes());
                }
                Operation::Mul(a, b) => {
                    h.update(&[12]);
                    h.update(&a.to_le_bytes());
                    h.update(&b.to_le_bytes());
                }
            }
            h.update(&[node.row_degree, node.witness_degree, node.multiplication_depth]);
        }
        h.update(&(self.gates.len() as u32).to_le_bytes());
        for &g in &self.gates {
            h.update(&g.to_le_bytes());
        }
        h.update(&(self.lookups.len() as u32).to_le_bytes());
        for l in &self.lookups {
            h.update(&l.denominator.to_le_bytes());
            h.update(&l.multiplicity.to_le_bytes());
            h.update(&[u8::from(l.send)]);
        }
    }
}

impl VerifierCatalog {
    /// Build a deterministic `VerifierCatalog` from heterogeneous `(name, program)` pairs
    /// (e.g. `DirectSeal`'s `PqLeafAir` + `RecursiveSeal`'s `VerificationAir`), verifying that
    /// any shared chip name (such as `Blake3Compress*` / `Blake3Xor`) has identical AIR constraints.
    pub(crate) fn from_chip_programs<'a>(
        programs: impl IntoIterator<Item = (String, &'a CoreProgram<Challenge>)>,
    ) -> Result<Self, &'static str> {
        let mut by_name = std::collections::BTreeMap::<String, VerifierChip>::new();
        for (name, program) in programs {
            let vc = VerifierChip::from_core(name.clone(), program)?;
            if let Some(existing) = by_name.get(&name) {
                let mut h1 = blake3::Hasher::new();
                existing.hash_into(&mut h1);
                let mut h2 = blake3::Hasher::new();
                vc.hash_into(&mut h2);
                if h1.finalize() != h2.finalize() {
                    return Err("conflicting AIR program for shared chip name");
                }
            } else {
                by_name.insert(name, vc);
            }
        }
        let chips: Vec<VerifierChip> = by_name.into_values().collect();
        let mut h = blake3::Hasher::new_derive_key(CATALOG_CONTEXT);
        let protocol_id = prover_core::protocol::protocol_id();
        h.update(&protocol_id);
        h.update(&(chips.len() as u32).to_le_bytes());
        for chip in &chips {
            chip.hash_into(&mut h);
        }
        let table_digest = *h.finalize().as_bytes();
        Ok(Self { protocol_id, table_digest, chips })
    }

    pub(crate) fn chip_id(&self, name: &str) -> Result<u8, &'static str> {
        let idx = self
            .chips
            .iter()
            .position(|c| c.name == name)
            .ok_or("chip missing from verifier catalog")?;
        u8::try_from(idx).map_err(|_| "catalog chip count exceeds u8")
    }
}
