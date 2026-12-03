//! Prove one ELF with raw stdin on a local GPU, then save and verify its Seal receipt.
use std::path::{Path, PathBuf};
use zkdtvm::{Input, OutputHash, Prover, Receipt, Verifier};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: local_gpu ELF INPUT RECEIPT".into());
    }
    let elf = Path::new(&args[0]);
    let input_path = Path::new(&args[1]);
    let receipt_path = PathBuf::from(&args[2]);
    let seal_path = receipt_path.with_extension("seal");
    let key_path = receipt_path.with_extension("key");
    if receipt_path == seal_path || receipt_path == key_path {
        return Err("receipt path conflicts with .seal or .key output. Try proof.receipt".into());
    }
    if let Some(parent) = receipt_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let mut input = Input::new();
    input.write_frame(std::fs::read(input_path)?);
    let app =
        Prover::cuda(Default::default())?.prepare(&std::fs::read(elf)?, OutputHash::Sha256)?;
    // Self-check only: a real verifier must use a SealKey derived independently
    // from the trusted ELF (`zkdtvm key` or `derive_seal_key`), never one taken from the prover.
    let key = app.seal_key();
    let receipt = app.prove(input)?;
    std::fs::write(&receipt_path, receipt.to_bytes())?;
    std::fs::write(&seal_path, receipt.seal_bytes())?;
    std::fs::write(&key_path, key.to_uri())?;
    let saved = Receipt::from_bytes(&std::fs::read(&receipt_path)?)?;
    Verifier::new()?.verify_receipt(&key, &saved)?;
    println!("saved verified Seal receipt: {}", receipt_path.display());
    Ok(())
}
