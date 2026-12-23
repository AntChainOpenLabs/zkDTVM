//! Report per-window witness counts for an RV64 ELF that runs without input.
//!
//! Usage: cargo run --release --locked -p prover --bin inspect-witness -- ELF OUTPUT_JSON

use rv64_vm::Image;
use std::{
    fs,
    io::{self, Write},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const USAGE: &str = "usage: inspect-witness ELF OUTPUT_JSON";

    let mut args = std::env::args_os().skip(1);
    let elf_path = args.next().ok_or(USAGE)?;
    let output_path = args.next().ok_or(USAGE)?;
    if args.next().is_some() {
        return Err(USAGE.into());
    }

    let (image, initial_memory) = Image::from_rv64_elf_bytes(&fs::read(elf_path)?, None)?;
    let mut stdout = io::stdout().lock();
    writeln!(stdout, "Image loaded: {} instructions", image.instructions.len())?;

    let windows = prover::diagnostics::inspect(image, initial_memory)?;
    writeln!(stdout, "Capture segments: {}", windows.len())?;
    for (index, window) in windows.iter().enumerate() {
        writeln!(stdout, "Segment {index}: {} CPU events", window.cpu_events)?;
        for (name, count) in &window.guest_calls {
            writeln!(stdout, "  {name:<30} {count}")?;
        }
    }
    serde_json::to_writer_pretty(fs::File::create(output_path)?, &windows)?;
    Ok(())
}
