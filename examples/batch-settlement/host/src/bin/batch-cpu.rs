use batch_settlement_host::{fixture, load_elf};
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
    let key = zkdtvm::derive_seal_key(&elf, OutputHash::Sha256)?;
    let app = Prover::cpu(CpuConfig::default())?.prepare(&elf, OutputHash::Sha256)?;
    drop(elf);
    assert_eq!(app.seal_key(), key);
    let receipt = app.prove(stdin)?;
    Verifier::new()?.verify_receipt(&key, &receipt)?;
    assert_eq!(receipt.public_bytes(), bincode::serialize(&expected)?);
    println!("Verified Seal: {}", serde_json::to_string_pretty(&expected)?);
    Ok(())
}
