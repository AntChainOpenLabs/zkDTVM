//! Setup-time projection from the live Seal AIR inventory to the static catalog.

use crate::{
    chips::machine::VerificationAir,
    readers::recursive::Verifier,
    seal::config::{TerminalSuite, EF, F},
};
use ::protocol::chip::ChipIdentity;
use p3_field::{AbstractExtensionField, Field, PrimeField32};
use prover_core::{
    engine::proof::VerifyingKey,
    ir::{air::AirSchema, program},
    protocol,
};
use std::collections::HashMap;
use whir_verify::{Ext5, KoalaBear};
use zkdtvm_verifier::{
    air::{self as portable, BakedCatalog},
    SealMode, SealModeVk,
};

fn convert(value: EF) -> Ext5 {
    let coefficients: &[F] = value.as_base_slice();
    Ext5(core::array::from_fn(|i| {
        KoalaBear::from_canonical(coefficients[i].as_canonical_u32()).unwrap()
    }))
}

pub(crate) fn export(
    chip: &prover_core::Chip<crate::chips::machine::VerificationAir, F>,
) -> portable::BakedChip {
    let p = chip.terminal_program();
    let name = chip.name();
    assert!(p.step_count.is_none(), "Seal AIR {name} must not have step_count");
    assert!(!chip.air.external_preprocessed(), "Seal AIR {name} must not have external prep");
    use portable::{Known as K, Operation as Op};
    use program::{Known, Node, Source};

    // Mark all nodes reachable from gates and lookup denominators/multiplicities.
    let mut reachable = vec![false; p.nodes.len()];
    for &gate in &p.gates {
        reachable[gate] = true;
    }
    for lookup in &p.lookups {
        reachable[lookup.denominator] = true;
        reachable[lookup.multiplicity] = true;
    }
    for i in (0..p.nodes.len()).rev() {
        if !reachable[i] {
            continue;
        }
        match p.nodes[i] {
            Node::Add(a, b) | Node::Sub(a, b) | Node::Mul(a, b) => {
                reachable[a] = true;
                reachable[b] = true;
            }
            Node::Neg(a) => {
                reachable[a] = true;
            }
            Node::Source(_) | Node::Known(_) | Node::Constant(_) => {}
        }
    }

    let mut remap = vec![u16::MAX; p.nodes.len()];
    let mut nodes = Vec::new();
    for (old_i, ((node, info), &keep)) in p.nodes.iter().zip(&p.info).zip(&reachable).enumerate() {
        if !keep {
            continue;
        }
        let new_i = u16::try_from(nodes.len()).expect("Seal AIR reachable nodes must fit in u16");
        remap[old_i] = new_i;
        let operation = match *node {
            Node::Source(Source::Main(i)) => {
                Op::Source(portable::Source::Main(i.try_into().unwrap()))
            }
            Node::Source(Source::Prep(i)) => {
                Op::Source(portable::Source::Prep(i.try_into().unwrap()))
            }
            Node::Known(known) => Op::Known(match known {
                Known::Public(i) => K::Public(i.try_into().unwrap()),
                Known::Alpha => K::Alpha,
                Known::BetaPower(i) => K::BetaPower(i.try_into().unwrap()),
                Known::First => K::First,
                Known::Last => K::Last,
                Known::Index => K::Index,
                Known::IndexLimb { .. } | Known::Scope => {
                    panic!("unsupported Known operand in Seal AIR {name}: {known:?}")
                }
            }),
            Node::Constant(value) => Op::Constant(convert(value)),
            Node::Add(a, b) => Op::Add(remap[a], remap[b]),
            Node::Sub(a, b) => Op::Sub(remap[a], remap[b]),
            Node::Neg(a) => Op::Neg(remap[a]),
            Node::Mul(a, b) => Op::Mul(remap[a], remap[b]),
        };
        nodes.push(portable::Node {
            operation,
            row_degree: info.row_degree.try_into().unwrap(),
            witness_degree: info.witness_degree.try_into().unwrap(),
            multiplication_depth: info.depth.try_into().unwrap(),
        });
    }
    assert!(nodes.len() <= usize::from(u16::MAX));

    portable::BakedChip {
        stable_id: prover_core::ir::air::stable_air_id(&name),
        public_width: p.public_width.try_into().unwrap(),
        beta_power_count: p.beta_power_count.try_into().unwrap(),
        name,
        nodes: nodes.into(),
        gates: p.gates.iter().map(|&i| remap[i]).collect(),
        lookups: p
            .lookups
            .iter()
            .map(|l| portable::Lookup {
                denominator: remap[l.denominator],
                multiplicity: remap[l.multiplicity],
                send: l.send,
            })
            .collect(),
        prep_width: p.prep_width.try_into().unwrap(),
        main_width: p.main_width.try_into().unwrap(),
        joint_degree: p.joint_degree().try_into().unwrap(),
    }
}

pub(crate) struct ModeAuthority {
    pub vk: SealModeVk,
    pub chips: HashMap<ChipIdentity, u8>,
}

impl ModeAuthority {
    pub fn project(
        mode: SealMode,
        catalog: &BakedCatalog,
        machine: &Verifier<TerminalSuite>,
        program: &crate::dsl::circuit::Program,
        key: &VerifyingKey<TerminalSuite>,
        width_limit: u16,
        matched: &mut HashMap<(program::ProgramId, ChipIdentity), u8>,
    ) -> Result<Self, &'static str> {
        if catalog.protocol_id != protocol::protocol_id()
            || !key.pc_start.is_zero()
            || key.prep_layout_digest.is_some()
        {
            return Err("Seal setup/catalog authority");
        }
        let chips = machine
            .chips()
            .iter()
            .map(|chip| {
                let identity = chip.identity();
                let program = (chip.terminal_program().graph_id(), identity.clone());
                let id = match matched.entry(program) {
                    std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        let baked = export(chip);
                        *entry.insert(
                            catalog
                                .program_id(&baked)
                                .map_err(|_| "Seal AIR program is missing from the catalog")?,
                        )
                    }
                };
                Ok((identity, id))
            })
            .collect::<Result<HashMap<_, _>, &'static str>>()?;
        let mut allowed_chips = chips.values().copied().collect::<Vec<_>>();
        allowed_chips.sort_unstable();
        if allowed_chips.len() > 64 || allowed_chips.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err("Seal catalog mode inventory");
        }
        let mut required_mask = 0u64;
        let anchor = ChipIdentity::Static(::protocol::chip::StaticChip::PublicStatement);
        let required = VerificationAir::required(program);
        if !required.contains(&anchor) {
            return Err("Seal setup is missing its public-statement constraint");
        }
        for identity in required {
            let id = chips.get(&identity).ok_or("required Seal AIR is missing from setup")?;
            let position =
                allowed_chips.binary_search(id).map_err(|_| "required Seal AIR is unauthorized")?;
            required_mask |= 1u64 << position;
        }
        let prep_chips = key
            .chip_information
            .iter()
            .map(|(name, dimensions)| {
                let id = *chips.get(name).ok_or("Seal Prep AIR is missing from setup")?;
                let height = dimensions.height.ilog2() as u8;
                Ok((id, height))
            })
            .collect::<Result<Vec<_>, &'static str>>()?;
        Ok(Self {
            vk: SealModeVk {
                mode,
                commitment: key.commit.into(),
                allowed_chips,
                required_mask,
                prep_chips,
                width_limit,
            },
            chips,
        })
    }
}
