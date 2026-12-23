use std::{fmt::Write, fs, path::PathBuf, process::Command};

type Result = std::result::Result<(), Box<dyn std::error::Error>>;

fn hex(bytes: &[u8]) -> String {
    let mut text = String::new();
    for byte in bytes {
        write!(text, "{byte:02x}").unwrap();
    }
    text
}

#[cfg(feature = "build")]
#[test]
#[ignore = "requires the guest toolchain"]
fn program_key_stdout_is_a_single_readable_key() -> Result {
    let program = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../tests/guests/minimal");
    let temp = tempfile::tempdir()?;
    let args = zkdtvm_build::BuildArgs {
        packages: vec!["minimal".into()],
        output_directory: Some(temp.path().display().to_string()),
        elf_name: Some("invoice.elf".into()),
        ..Default::default()
    };
    let outputs = zkdtvm_build::execute_build_program(&args, Some(program.clone()))?;
    let [(_, elf)] = outputs.as_slice() else { panic!("expected one minimal ELF") };
    let bytes = fs::read(elf)?;
    let digest = hex(&zkdtvm::OutputHash::Sha256.digest(&bytes));
    for path in [elf.as_std_path().to_owned(), temp.path().join("invoice.elf")] {
        assert_eq!(fs::read(&path)?, bytes);
        let name = path.file_name().unwrap().to_str().unwrap();
        let sidecar = path.with_file_name(format!("{name}.zkdtvm-build.toml"));
        let manifest = fs::read_to_string(sidecar)?;
        for field in [
            "target_name = \"minimal\"".to_owned(),
            format!("elf_file = {name:?}"),
            format!("elf_bytes = {}", bytes.len()),
            format!("elf_sha256 = {digest:?}"),
        ] {
            assert!(manifest.lines().any(|line| line == field), "missing {field}");
        }
    }
    let key = zkdtvm::derive_seal_key(&bytes, zkdtvm::OutputHash::Sha256)?;
    for uri in [false, true] {
        let run = |source: &str, value: &str| {
            let mut cmd = Command::new(env!("CARGO_BIN_EXE_zkdtvm"));
            cmd.current_dir(&program)
                .env_remove("ZKDTVM_PREBUILT_ELF_DIR")
                .env("OUT_DIR", temp.path())
                .args(["key", source, value]);
            if uri {
                cmd.arg("--uri");
            }
            cmd.output()
        };
        let built = run("--program", "minimal")?;
        let direct = run("--elf", elf.as_str())?;
        assert!(built.status.success(), "{built:?}");
        assert!(direct.status.success(), "{direct:?}");
        assert_eq!(built.stdout, direct.stdout);
        let text = if uri { key.to_uri() } else { key.to_string() };
        assert_eq!(built.stdout, format!("{text}\n").as_bytes());
        let path = temp.path().join("minimal.key");
        fs::write(&path, built.stdout)?;
        assert_eq!(zkdtvm_verifier::files::read_key(&path)?, key);
    }
    Ok(())
}

#[test]
#[ignore = "requires the prebuilt guest set"]
fn execute_keeps_diagnostics_and_failed_output_separate() -> Result {
    let guests = PathBuf::from(std::env::var_os("ZKDTVM_PREBUILT_ELF_DIR").unwrap());
    let temp = tempfile::tempdir()?;
    let public = temp.path().join("public.bin");
    fs::write(&public, b"original")?;
    let execute = |guest: &str, args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_zkdtvm"))
            .args(["execute", "--elf"])
            .arg(guests.join(guest))
            .arg("--public-out")
            .arg(&public)
            .args(args)
            .output()
    };
    for (guest, args, reason) in [
        ("minimal-blake3", &[][..], "--output-hash"),
        ("rv64im-isa", &["--guest-debug", "--u32", "1"][..], "explicit trap requested"),
    ] {
        let output = execute(guest, args)?;
        assert!(!output.status.success(), "{output:?}");
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8_lossy(&output.stderr).contains(reason), "{output:?}");
        assert_eq!(fs::read(&public)?, b"original");
    }
    let output = execute("minimal-blake3", &["--output-hash", "blake3", "--guest-debug"])?;
    assert!(output.status.success(), "{output:?}");
    let expected = [55u32.to_le_bytes(), 89u32.to_le_bytes()].concat();
    assert_eq!(fs::read(&public)?, expected);
    let digest = hex(&zkdtvm::OutputHash::Blake3.digest(&expected));
    assert!(String::from_utf8(output.stdout)?.ends_with(&format!(" public_digest={digest}\n")));

    let output = execute("io-and-windows", &["--guest-debug", "--u32", "4"])?;
    assert!(output.status.success(), "{output:?}");
    assert_eq!(output.stderr, "中\ntail".as_bytes());
    assert_eq!(fs::read(public)?, b"ok");
    let digest = hex(&zkdtvm::OutputHash::Sha256.digest(b"ok"));
    let stdout = String::from_utf8(output.stdout)?;
    let cycles = stdout
        .strip_prefix("cycles=")
        .and_then(|s| s.strip_suffix(&format!(" exit_code=0 public_digest={digest}\n")))
        .unwrap();
    assert!(cycles.parse::<u64>()? > 0);
    Ok(())
}
