use clap::Parser;
use fibonacci_host::{check_output, default_elf_path, load_elf, stdin};
use std::path::PathBuf;
use zkdtvm::{OutputHash, Prover, Receipt, Verifier};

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
    let seal_path = args.receipt.with_extension("seal");
    let key_path = args.receipt.with_extension("key");
    if args.receipt == seal_path || args.receipt == key_path {
        return Err("receipt path conflicts with .seal or .key output. Try proof.receipt".into());
    }
    let elf_path = args.elf.unwrap_or_else(default_elf_path);
    let elf = load_elf(Some(&elf_path))?;
    if let Some(parent) = args.receipt.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let app = Prover::cuda(Default::default())?.prepare(&elf, OutputHash::Sha256)?;
    // Self-check only: a real verifier must use a SealKey derived independently
    // from the trusted ELF (`zkdtvm key` or `derive_seal_key`), never one taken from the prover.
    let key = app.seal_key();
    let receipt = app.prove(stdin(args.n))?;
    std::fs::write(&args.receipt, receipt.to_bytes())?;
    std::fs::write(&seal_path, receipt.seal_bytes())?;
    std::fs::write(&key_path, key.to_uri())?;
    let loaded = Receipt::from_bytes(&std::fs::read(&args.receipt)?)?;
    Verifier::new()?.verify_receipt(&key, &loaded)?;
    let (a, b) = check_output(loaded.public_bytes(), args.n);
    println!(
        "Verified Seal: F({}) = {a}, next = {b} (mod 7919); saved and reverified {}",
        args.n,
        args.receipt.display()
    );
    Ok(())
}
