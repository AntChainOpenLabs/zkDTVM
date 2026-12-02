//! Execute a guest that needs no stdin, print witness event counts, and write JSON.
//!
//! Usage: cargo run --release --locked -p prover --bin inspect-witness -- ELF OUTPUT_JSON

use std::{
    fs,
    io::{self, Write},
};

use rv32_vm::Image;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let elf_path = args.next().ok_or("usage: inspect-witness ELF OUTPUT_JSON")?;
    let output_path = args.next().ok_or("usage: inspect-witness ELF OUTPUT_JSON")?;
    if args.next().is_some() {
        return Err("usage: inspect-witness ELF OUTPUT_JSON".into());
    }
    let program = Image::from_elf_bytes(&fs::read(elf_path)?)?;
    let mut stdout = io::stdout().lock();
    writeln!(stdout, "Image loaded: {} instructions", program.instructions.len())?;

    let records = prover::diagnostics::inspect(program)?;
    writeln!(stdout, "Capture segments: {}", records.len())?;
    for (index, record) in records.iter().enumerate() {
        writeln!(stdout, "Segment {index}: {} CPU events", record.cpu_events)?;
        for (name, count) in &record.guest_calls {
            writeln!(stdout, "  {name:<30} {count}")?;
        }
    }
    serde_json::to_writer_pretty(fs::File::create(output_path)?, &records)?;
    Ok(())
}
