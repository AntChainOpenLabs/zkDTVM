#![allow(clippy::print_stdout, clippy::print_stderr)]

use std::path::PathBuf;

fn main() {
    let mut args = std::env::args_os().skip(1);
    let first = args.next().expect("expected [--verify] <catalog-path>");
    if first == "--verify" {
        let path = PathBuf::from(args.next().expect("expected catalog path after --verify"));
        if let Err(error) = recursion::seal::bake::verify_catalog(&path) {
            eprintln!("{error}");
            std::process::exit(1);
        }
        println!("Seal AIR catalog matches {}", path.display());
    } else {
        let (chip_count, raw_len, compressed_len) =
            recursion::seal::bake::bake_catalog(&PathBuf::from(first));
        println!(
            "{chip_count} AIR programs, {raw_len} bytes raw, {compressed_len} bytes compressed"
        );
    }
}
