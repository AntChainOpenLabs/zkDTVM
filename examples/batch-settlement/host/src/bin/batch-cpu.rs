use batch_settlement_host::{fixture, load_elf};
use batch_settlement_types::BatchOutput;
use clap::Parser;
use zkdtvm::{CpuConfig, OutputHash, Prover, Verifier};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    elf: Option<std::path::PathBuf>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let elf = load_elf(args.elf.as_deref())?;
    let (stdin, expected) = fixture();
    let app = Prover::cpu(CpuConfig::default())?.prepare(&elf, OutputHash::Sha256)?;
    let receipt = app.prove(stdin)?;
    // Self-check only: a real verifier must use a SealKey derived independently
    // from the trusted ELF (`zkdtvm key` or `derive_seal_key`), never one taken from the prover.
    Verifier::new()?.verify_receipt(&app.seal_key(), &receipt)?;
    let output: BatchOutput = bincode::deserialize(receipt.public_bytes())?;
    assert_eq!(output, expected);
    println!("Verified Seal: {}", serde_json::to_string_pretty(&output)?);
    Ok(())
}
