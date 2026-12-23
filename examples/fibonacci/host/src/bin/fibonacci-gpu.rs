#[path = "../../../../proof_files.rs"]
mod proof_files;

use clap::Parser;
use fibonacci_host::{check_output, default_elf_path, load_elf, stdin};
use std::path::PathBuf;
use zkdtvm::{OutputHash, Prover, Verifier};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    elf: Option<PathBuf>,
    #[arg(default_value_t = 100)]
    n: u32,
    #[arg(long, default_value = "target/examples/fibonacci/seal.receipt")]
    receipt: PathBuf,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let elf_path = args.elf.unwrap_or_else(default_elf_path);
    let elf = load_elf(Some(&elf_path))?;
    let files = proof_files::ProofFiles::reserve(&args.receipt)?;
    let key = zkdtvm::derive_seal_key(&elf, OutputHash::Sha256)?;
    let app = Prover::cuda(Default::default())?.prepare(&elf, OutputHash::Sha256)?;
    drop(elf);
    assert_eq!(app.seal_key(), key);
    files.save(&app.prove(stdin(args.n))?, &key)?;
    let saved = std::fs::read(&args.receipt)?;
    let (_, public) = Verifier::new()?.verify_receipt_bytes(&key, &saved)?;
    let (a, b) = check_output(public, args.n);
    println!(
        "Verified Seal: F({}) = {a}, next = {b} (mod 7919); saved and reverified {}",
        args.n,
        args.receipt.display()
    );
    Ok(())
}
