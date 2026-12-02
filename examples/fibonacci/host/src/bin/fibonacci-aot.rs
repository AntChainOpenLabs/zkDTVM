#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use aot::runner::WindowRunner;
    use clap::Parser;
    use fibonacci_host::{check_output, load_elf, stdin};
    use rv32::execution::RunRequest;
    use rv32_vm::ExecutionConfig;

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
    let result = WindowRunner::from_elf_in_cache(&elf, &output_dir)?.run(
        RunRequest { input: stdin(n).into_frames(), policy: Default::default() },
        ExecutionConfig::default(),
    )?;
    let (a, b) = check_output(&result.public_output, n);
    println!("AOT executed F({n}) = {a}, next = {b} (mod 7919)");
    println!("AOT executed {} guest instructions", result.cycles);
    Ok(())
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    Err("fixed-window AOT execution requires Linux x86-64".into())
}
