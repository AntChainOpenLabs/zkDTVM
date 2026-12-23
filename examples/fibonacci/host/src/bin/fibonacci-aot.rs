#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use aot::runner::rv64::Program;
    use clap::Parser;
    use fibonacci_host::{check_output, load_elf, stdin};
    use rv64::execution::RunRequest;
    use rv64_vm::ExecutionConfig;

    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        elf: Option<std::path::PathBuf>,
        #[arg(default_value_t = 100)]
        n: u32,
        #[arg(long, default_value = "target/examples/fibonacci")]
        output_dir: std::path::PathBuf,
    }

    let Args { n, output_dir, elf } = Args::parse();
    let elf = load_elf(elf.as_deref())?;
    let (image, initial_memory) = rv64::Image::from_rv64_elf_bytes(&elf, None)?;
    std::fs::create_dir_all(&output_dir)?;
    let program = Program::prepare(
        image.into(),
        zkdtvm::OutputHash::Sha256.digest(&elf),
        &initial_memory,
        &output_dir.canonicalize()?,
    )?;
    let (outcome, _) = program.execute(
        RunRequest { input: stdin(n).into_frames(), policy: Default::default() },
        ExecutionConfig::default(),
        |_| Ok(()),
    )?;
    let (a, b) = check_output(&outcome.public_output, n);
    println!("AOT executed F({n}) = {a}, next = {b} (mod 7919)");
    println!("AOT executed {} guest instructions", outcome.cycles);
    Ok(())
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    Err("fixed-window AOT execution requires Linux x86-64".into())
}
