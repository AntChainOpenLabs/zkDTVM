//! Connect sponge sessions to the shared Keccak permutation rows.

use crate::relations;
use p3_field::AbstractField;
use prover_core::ir::air::NativeAirBuilder;

fn n<AB: NativeAirBuilder>(x: usize) -> AB::VarMaybeExt {
    AB::F::from_canonical_usize(x).into()
}

pub(crate) fn round_keys<AB: NativeAirBuilder, const A: usize>(
    b: &mut AB,
    step: &[AB::VarMaybeExt; 2],
    previous_step: &[AB::VarMaybeExt; 2],
    permutation_step: &[AB::VarMaybeExt; 2],
    reuse_previous: &AB::VarMaybeExt,
    input: &[[AB::VarMaybeExt; 8]; 17],
    previous_rate: &[[AB::VarMaybeExt; 8]; 17],
    previous_capacity: &[[AB::VarMaybeExt; 4]; 8],
    output_digest: &[[AB::VarMaybeExt; 4]; 4],
    output_tail: &[[AB::VarMaybeExt; 4]; 21],
    bytes: Option<&[[AB::VarMaybeExt; 8]; 25]>,
    dst: [AB::VarMaybeExt; A],
) {
    for slice in 0..4 {
        let limb = |lane: &[AB::VarMaybeExt; 8]| {
            lane[2 * slice].clone() + n::<AB>(256) * lane[2 * slice + 1].clone()
        };
        for (step, round, state_kind, scoped) in [
            (permutation_step, n::<AB>(26) * reuse_previous.clone(), 0, false),
            (permutation_step, n::<AB>(24) + n::<AB>(3) * reuse_previous.clone(), 1, false),
            (step, n::<AB>(25), 1, true),
            (previous_step, n::<AB>(25), 2, true),
            (step, n::<AB>(26), 0, false),
            (step, n::<AB>(27), 1, false),
        ] {
            // Only permutation outputs and their reuse copies can use packed bytes.
            // Continuation keys (round 25) always carry 16-bit limbs.
            let packed = if state_kind == 1 && !scoped { bytes } else { None };
            let limbs = (0..25).map(|i| match state_kind {
                0 if i < 17 => limb(&input[i]),
                1 if i < 4 => output_digest[i][slice].clone(),
                1 => output_tail[i - 4][slice].clone(),
                _ if i < 17 => limb(&previous_rate[i]),
                _ => previous_capacity[i - 17][slice].clone(),
            });
            let state = if let Some(out) = packed {
                super::keccak::linked_bytes(slice, |i, j| out[i][j].clone())
            } else {
                limbs.collect()
            };
            // Continuation keys include the output address. A copied token in
            // a different buffer cannot consume the original sponge's state.
            let tuple = [step[0].clone(), step[1].clone(), round, n::<AB>(slice)]
                .into_iter()
                .chain(state)
                .chain(scoped.then_some(dst.clone()).into_iter().flatten());
            b.retain_request_lookup(n::<AB>(relations::Relation::KeccakRound as usize), tuple);
        }
    }
}
