//! Replay an application-authorized immutable dictionary membership path.
use crate::{
    dsl::{
        bounded::{Counter, Prefix},
        circuit::{Input, Variable as V},
        hash::HashRecorder,
    },
    seal::config::{EF, F},
};
use p3_field::{AbstractExtensionField, AbstractField};
use prover_core::schema::{
    manifest::tree::{integer, Digest},
    static_provider::{self as wire, catalog_node, CatalogAuthority, CatalogWindow},
};
use rv32_air::static_provider as air;

fn constant(value: F) -> V {
    V::constant(EF::from_base(value))
}
fn input(value: EF) -> V {
    V::input(value, Input::Private)
}
pub fn record_catalogue(
    authority: &CatalogAuthority,
    height: &Prefix,
    statement: &[V],
    window: Option<&CatalogWindow>,
    integers: &mut crate::dsl::bounded::IntegerRecorder,
    hash: &mut HashRecorder,
) -> Result<(Digest<V>, Counter), &'static str> {
    if statement.len() != air::PUBLIC_WIDTH
        || window.is_some_and(|window| window.siblings.len() != authority.tree_height)
    {
        return Err("dictionary membership geometry");
    }
    let index = integers.check(statement[..4].try_into().unwrap())?;
    let bits = integers.bits(&index, authority.tree_height)?;
    let count = integers.check([statement[4], statement[5], V::zero(), V::zero()])?;
    let root = statement[air::ROOT..].try_into().unwrap();
    let mut node = wire::leaf(
        hash,
        authority.kind,
        &index.limbs,
        &count.limbs[..2].try_into().unwrap(),
        height.length,
        &root,
    )?;
    for (level, &bit) in bits.iter().enumerate() {
        let sibling = window.map_or([F::zero(); 16], |window| window.siblings[level]);
        let sibling = sibling.map(|v| input(EF::from_base(v)));
        let left = core::array::from_fn(|i| node[i] + bit * (sibling[i] - node[i]));
        let right = core::array::from_fn(|i| sibling[i] + bit * (node[i] - sibling[i]));
        node = catalog_node(hash, authority.kind, level, &left, &right)?;
    }
    let actual = wire::header(
        hash,
        authority.kind,
        &integer::<V>(authority.count as u64),
        authority.tree_height,
        air::log_capacity(authority.kind),
        &node,
    )?;
    for (actual, expected) in actual.into_iter().zip(authority.root) {
        (actual - constant(expected)).assert_zero();
    }
    Ok((root, index))
}
