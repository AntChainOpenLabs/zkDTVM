//! Shared bounded replay of a setup-owned native AIR inventory. Source
//! presence, heights and physical ranks vary; the verifier DAG is fixed.
use crate::{
    dsl::{
        bounded::Prefix,
        circuit::{Input, Variable as V},
    },
    readers::local_geometry as geometry,
    seal::config::{EF, F},
};
use p3_field::AbstractField;
use prover_core::{
    engine::proof::VerifyingKey,
    ir::{air::AirSchema, program::Program},
    protocol::HartSuite,
    AirSet,
};
use rv32_air::SourceProfile;
fn input(value: EF) -> V {
    V::input(value, Input::Private)
}
fn n(value: usize) -> V {
    V::from_canonical_usize(value)
}

pub struct Inventory {
    pub names: Vec<String>,
    pub programs: Vec<Program<EF>>,
    pub positions: Vec<Option<usize>>,
    pub heights: Vec<Prefix>,
    pub active: Vec<V>,
    pub(crate) order: geometry::SourceOrder,
    pub ranks: Vec<V>,
}
impl Inventory {
    pub fn fixed(
        names: Vec<String>,
        programs: Vec<Program<EF>>,
        positions: Vec<Option<usize>>,
        heights: Vec<Prefix>,
        active: Vec<V>,
    ) -> Self {
        let order = geometry::SourceOrder::fixed(&active);
        let ranks = order.offsets(|_| V::one());
        Self { names, programs, positions, heights, active, order, ranks }
    }

    pub fn cpu_height(&self) -> Result<Prefix, &'static str> {
        let [left, right] = self.heights.as_slice() else {
            return Err("Cpu layout inventory");
        };
        let [a, b] = self.active.as_slice() else {
            return Err("Cpu layout inventory");
        };
        (*a + *b - V::one()).assert_zero();
        Ok(Prefix {
            length: *a * left.length + *b * right.length,
            enabled: left
                .enabled
                .iter()
                .zip(&right.enabled)
                .map(|(&left, &right)| *a * left + *b * right)
                .collect(),
        })
    }

    pub fn new<A: AirSchema<F>>(
        machine: &AirSet<HartSuite, A>,
        profiles: &[SourceProfile],
        names: &[String],
        heights: &[usize],
        capacity: usize,
    ) -> Result<Self, &'static str> {
        let registry = machine.chips.iter().map(|chip| chip.name()).collect::<Vec<_>>();
        if registry.is_empty()
            || registry.len() > 128
            || profiles.len() != registry.len()
            || names.len() != heights.len()
            || names.iter().collect::<std::collections::BTreeSet<_>>().len() != names.len()
            || names.iter().any(|name| !registry.contains(name))
        {
            return Err("native trusted source inventory");
        }
        let programs = machine.chips.iter().map(|chip| chip.terminal_program().clone()).collect();
        let mut active = Vec::new();
        let mut bounded = Vec::new();
        let mut positions = Vec::new();
        for (name, profile) in registry.iter().zip(profiles) {
            let position = names.iter().position(|source| source == name);
            let present = input(EF::from_bool(position.is_some()));
            if profile.mandatory {
                (present - V::one()).assert_zero();
            }
            let height = Prefix::new(
                position.map_or(0, |index| heights[index]),
                profile.maximum_height.min(capacity),
            )?;
            if let Some(exact) = profile.exact_height {
                height.bind_length(n(exact));
            }
            active.push(present);
            bounded.push(height);
            positions.push(position);
        }
        let order = geometry::SourceOrder::new(&registry, &bounded, &active)?;
        let ranks = order.offsets(|_| V::one());
        Ok(Self { names: registry, programs, positions, heights: bounded, active, order, ranks })
    }
}
/// Fixed logical P slots; an absent external slot has only known-zero endpoint
/// columns. Its actual root and height are authenticated by the profile owner.
pub struct Preprocessing {
    pub name: String,
    pub width: usize,
    pub fixed_height: Option<usize>,
    pub position: Option<usize>,
    pub analytic: Option<prover_core::engine::fixed::Table>,
}
pub fn trusted_preprocessing(
    trusted: &VerifyingKey<HartSuite>,
) -> Result<Vec<Preprocessing>, &'static str> {
    let analytic = prover_core::engine::fixed::directory(&trusted.chip_information)?
        .ok_or("native analytic P directory")?;
    Ok(trusted
        .chip_information
        .iter()
        .enumerate()
        .map(|(index, (name, dimensions))| Preprocessing {
            name: name.name().into_owned(),
            width: dimensions.width,
            fixed_height: Some(dimensions.height.ilog2() as usize),
            position: Some(index),
            analytic: Some(analytic[index]),
        })
        .collect())
}
