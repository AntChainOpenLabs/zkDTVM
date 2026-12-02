//! Offline generator for the protocol's static Seal AIR catalog.

use crate::{chips::machine::VerificationAir, seal::seal_authority::export};
use prover_core::protocol::protocol_id;
use std::{fs, path::Path};
use zkdtvm_verifier::air::BakedCatalog;

pub fn encode_catalog() -> (usize, Vec<u8>, Vec<u8>) {
    let mut chips = Vec::new();
    for air in VerificationAir::seal_bake_universe() {
        let chip = export(&VerificationAir::chip(air));
        if !chips.contains(&chip) {
            chips.push(chip);
        }
    }
    let raw = BakedCatalog::encode(&protocol_id(), &chips).expect("encode Seal AIR catalog");
    let decoded = BakedCatalog::decode(&raw).expect("read generated Seal AIR catalog");
    for chip in &chips {
        decoded.program_id(chip).expect("generated AIR round trip");
    }
    let compressed = miniz_oxide::deflate::compress_to_vec(&raw, 9);
    (chips.len(), raw, compressed)
}

pub fn bake_catalog(path: &Path) -> (usize, usize, usize) {
    let (chip_count, raw, compressed) = encode_catalog();
    let temporary = path.with_extension(format!("deflate.{}.tmp", std::process::id()));
    fs::write(&temporary, &compressed).expect("write Seal AIR catalog");
    fs::rename(&temporary, path).expect("publish Seal AIR catalog");
    (chip_count, raw.len(), compressed.len())
}

pub fn verify_catalog(path: &Path) -> Result<(), String> {
    let (_, expected_raw, expected_compressed) = encode_catalog();
    let committed = fs::read(path).map_err(|error| format!("read {}: {error}", path.display()))?;
    if committed != expected_compressed {
        return Err(format!(
            "{} is out of date ({} committed bytes vs {} expected bytes); run `cargo xtask bake-catalog`",
            path.display(),
            committed.len(),
            expected_compressed.len(),
        ));
    }
    let decoded = BakedCatalog::decode_compressed(&committed)
        .map_err(|error| format!("decode {}: {error}", path.display()))?;
    let expected = BakedCatalog::decode(&expected_raw)
        .map_err(|error| format!("decode generated catalog: {error}"))?;
    if decoded.protocol_id != expected.protocol_id || decoded.table_digest != expected.table_digest
    {
        return Err(format!("{} catalog digest mismatch", path.display()));
    }
    Ok(())
}
