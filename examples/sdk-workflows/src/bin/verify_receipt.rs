//! Verify a saved receipt against authenticated application materials.
use std::path::PathBuf;
use zkdtvm::{Receipt, SealKey, Verifier};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args_os().skip(1).map(PathBuf::from).collect::<Vec<_>>();
    let [key_path, receipt_path] = args.as_slice() else {
        return Err("usage: verify_receipt SEAL_KEY_FILE RECEIPT".into());
    };
    let key: SealKey = std::fs::read_to_string(key_path)?.trim().parse()?;
    let receipt = Receipt::from_bytes(&std::fs::read(receipt_path)?)?;
    Verifier::new()?.verify_receipt(&key, &receipt)?;
    println!("Verified {} with key {key}", receipt_path.display());
    Ok(())
}
