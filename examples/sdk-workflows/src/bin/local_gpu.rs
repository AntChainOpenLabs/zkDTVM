//! Prove one ELF with raw stdin on a local GPU, then save and verify its Seal receipt.
#[path = "../../../proof_files.rs"]
mod proof_files;

use std::path::Path;
use zkdtvm::{Input, OutputHash, Prover};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: local_gpu ELF INPUT RECEIPT".into());
    }
    let elf = std::fs::read(&args[0])?;
    let mut input = Input::new();
    input.write_frame(std::fs::read(&args[1])?);
    let receipt_path = Path::new(&args[2]);
    let files = proof_files::ProofFiles::reserve(receipt_path)?;
    let key = zkdtvm::derive_seal_key(&elf, OutputHash::Sha256)?;
    let app = Prover::cuda(Default::default())?.prepare(&elf, OutputHash::Sha256)?;
    drop(elf);
    assert_eq!(app.seal_key(), key);
    files.save(&app.prove(input)?, &key)?;
    // Applications should also check the public bytes against their expected output.
    zkdtvm::verify_receipt(&key, &std::fs::read(receipt_path)?)?;
    println!("saved verified Seal receipt: {}", receipt_path.display());
    Ok(())
}
