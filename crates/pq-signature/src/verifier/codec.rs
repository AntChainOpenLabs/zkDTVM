//! Canonical wire encoder for `< 300 KB` PQ Seal proofs, delegating terminal algebra and
//! stacked WHIR opening encoding to `recursion::seal`.

use p3_matrix::Dimensions;
use prover_core::{
    engine::proof::{Proof, VerifyingKey},
    ir::air::AirSchema,
    protocol::{SealSuite as TerminalSuite, Val as F},
    AirSet,
};
use whir_verify::{Digest, OpeningGeometry};

use crate::{
    spec::PqStatement,
    verifier::{
        encode_statement_bytes, program::VerifierCatalog, PqModeVk, PqSealMode, MAGIC,
        MAX_PQ_SEAL_BYTES, WIRE_VERSION,
    },
};

/// Encode a `Proof<TerminalSuite>` into the canonical bare `< 300 KB` `PQ_SEAL` byte slice.
pub(crate) fn encode_pq_seal<A: AirSchema<F>>(
    proof: &Proof<TerminalSuite>,
    machine: &AirSet<TerminalSuite, A>,
    vk: &VerifyingKey<TerminalSuite>,
    catalog: &VerifierCatalog,
    mode_vk: &PqModeVk,
    all_pins: &[Digest; PqSealMode::COUNT],
    statement: &PqStatement,
) -> Result<Vec<u8>, &'static str> {
    let terminal = proof.terminal.as_ref().ok_or("missing terminal proof")?;
    let chips = machine.shard_chips_ordered(&proof.chip_ordering).collect::<Vec<_>>();
    if chips.len() != terminal.log_heights.len() {
        return Err("PQ Seal active chip height length");
    }

    let mut active_pairs = Vec::with_capacity(chips.len());
    let mut main_dims = Vec::with_capacity(chips.len());
    for (chip, &log_height) in chips.iter().zip(&terminal.log_heights) {
        let id = catalog.chip_id(&chip.name())?;
        let h_u8 = u8::try_from(log_height).map_err(|_| "active log_height u8")?;
        active_pairs.push((id, h_u8));
        main_dims.push(Dimensions {
            width: chip.terminal_program().main_width,
            height: 1usize << log_height,
        });
    }

    let prep_dims: Vec<Dimensions> = vk.chip_information.iter().map(|(_, d)| *d).collect();
    let prep_width = prover_core::engine::row_protocol::seal_stacked_width([prep_dims.as_slice()])?;
    let main_width = prover_core::engine::row_protocol::seal_stacked_width([main_dims.as_slice()])?;
    let geometry = OpeningGeometry::new([prep_width, main_width]).map_err(|_| "PQ Seal width")?;

    let algebra = recursion::seal::proof::encode_terminal(proof)
        .map_err(|_| "PQ Seal terminal algebra encoding")?;

    let mut bare = Vec::with_capacity(256_000);
    bare.extend_from_slice(MAGIC);
    bare.extend_from_slice(&WIRE_VERSION.to_le_bytes());
    bare.push(mode_vk.mode as u8);
    bare.extend_from_slice(&mode_vk.encode().map_err(|_| "encode mode_vk")?);
    for (idx, pin) in all_pins.iter().enumerate() {
        if idx != mode_vk.mode.index() {
            bare.extend_from_slice(pin);
        }
    }
    bare.extend_from_slice(&encode_statement_bytes(statement));
    let main_commit: [u8; 32] = proof.commitment.main_commit.into();
    bare.extend_from_slice(&main_commit);
    bare.push(active_pairs.len() as u8);
    for (id, h) in active_pairs {
        bare.extend_from_slice(&[id, h]);
    }
    bare.extend_from_slice(&algebra);
    recursion::seal::seal_codec::encode(&mut bare, &proof.opening_proof, geometry)?;
    if bare.len() > MAX_PQ_SEAL_BYTES {
        return Err("PQ Seal exceeded 300,000-byte hard ceiling");
    }
    Ok(bare)
}
