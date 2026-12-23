use p3_field::AbstractField;
use protocol::interaction::native_request::{Relation, BOUNDED};
use prover_core::{
    ir::program::{Known, Program, Source},
    protocol::{Challenge as E, Val as F},
};

pub fn relation_sites(program: &Program<E>, relation: Relation) -> usize {
    let slot = BOUNDED.iter().position(|&id| id == relation as usize).unwrap();
    program.native_relation_sites[slot]
}

pub fn eval(program: &Program<E>, row: &[F], step: u32, beta: u32) -> Vec<E> {
    let mut v = vec![];
    program.evaluate(
        |s| match s {
            Source::Main(c) => E::from(row[c]),
            _ => unreachable!(),
        },
        |k| match k {
            Known::IndexLimb { high, .. } => {
                E::from_canonical_u32(if high { step >> 16 } else { step & 65535 })
            }
            Known::Alpha => E::from_canonical_u32(193),
            Known::BetaPower(i) => E::from_canonical_u32(beta).exp_u64(i as u64),
            Known::Scope => E::from_canonical_u32(2),
            _ => E::zero(),
        },
        &mut v,
    );
    v
}
