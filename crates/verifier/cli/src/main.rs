#![allow(clippy::print_stdout)]
#![forbid(unsafe_code)]

use std::{env, ffi::OsString, fs::File, num::NonZeroUsize, path::Path, time::Instant};
use zkdtvm_verifier::{
    files::{read_key, read_proof, verify_public},
    Verifier,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<OsString> = env::args_os().skip(1).collect();
    if matches!(args.as_slice(), [arg] if arg == "--version" || arg == "-V") {
        println!("zkdtvm-verify {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    let repeats = if args.first().is_some_and(|arg| arg == "--repeat") && args.len() >= 2 {
        let repeats = args[1].to_str().ok_or("invalid repeat count")?.parse::<NonZeroUsize>()?;
        args.drain(..2);
        repeats.get()
    } else {
        1
    };
    let (key, proof, public) = match args.as_slice() {
        [key, proof] => (key, proof, None),
        [key, proof, public] => (key, proof, Some(public)),
        _ => return Err("usage: zkdtvm-verify [--repeat N] KEY SEAL_OR_RECEIPT [PUBLIC]".into()),
    };
    let key = read_key(Path::new(key))?;
    let proof = read_proof(Path::new(proof))?;
    let verifier = Verifier::new()?;
    let started = Instant::now();
    let verified = verifier.verify_statement(&key, &proof)?;
    let first = started.elapsed();
    if let Some(path) = public {
        verify_public(&verified, File::open(path)?)?;
    }
    if repeats > 1 {
        let hot = Instant::now();
        for _ in 1..repeats {
            verifier.verify_statement(&key, &proof)?;
        }
        println!(
            "first_ms={:.6} hot_mean_ms={:.6} samples={repeats}",
            first.as_secs_f64() * 1000.0,
            hot.elapsed().as_secs_f64() * 1000.0 / (repeats - 1) as f64
        );
    }
    println!("verified mode={} exit_code={}", verified.mode.name(), verified.exit_code);
    Ok(())
}
