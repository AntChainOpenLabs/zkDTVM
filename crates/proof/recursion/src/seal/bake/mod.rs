//! Offline generator for the protocol's static Seal AIR catalog.

use crate::{chips::machine::VerificationAir, seal::seal_authority::export};
use prover_core::protocol::protocol_id;
use std::{fs, path::Path};
use zkdtvm_verifier::air::BakedCatalog;

struct Encoded {
    chip_count: usize,
    raw_len: usize,
    protocol_id: [u8; 32],
    table_digest: [u8; 32],
    compressed: Vec<u8>,
}

fn encode_catalog() -> Encoded {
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
    Encoded {
        chip_count: chips.len(),
        raw_len: raw.len(),
        protocol_id: decoded.protocol_id,
        table_digest: decoded.table_digest,
        compressed,
    }
}

pub fn bake_catalog(path: &Path) -> (usize, usize, usize) {
    let Encoded { chip_count, raw_len, compressed, .. } = encode_catalog();
    let temporary = path.with_extension(format!("deflate.{}.tmp", std::process::id()));
    fs::write(&temporary, &compressed).expect("write Seal AIR catalog");
    fs::rename(&temporary, path).expect("publish Seal AIR catalog");
    (chip_count, raw_len, compressed.len())
}

pub fn verify_catalog(path: &Path) -> Result<(), String> {
    let expected = encode_catalog();
    let committed = fs::read(path).map_err(|error| format!("read {}: {error}", path.display()))?;
    if committed != expected.compressed {
        return Err(format!(
            "{} is out of date ({} committed bytes vs {} expected bytes); run `cargo xtask bake-catalog`",
            path.display(),
            committed.len(),
            expected.compressed.len(),
        ));
    }
    let decoded = BakedCatalog::decode_compressed(&committed)
        .map_err(|error| format!("decode {}: {error}", path.display()))?;
    if decoded.protocol_id != expected.protocol_id || decoded.table_digest != expected.table_digest
    {
        return Err(format!("{} catalog digest mismatch", path.display()));
    }
    Ok(())
}
