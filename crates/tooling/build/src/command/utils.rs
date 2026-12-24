use anyhow::{Context, Result};
use cargo_metadata::{camino::Utf8PathBuf, Message, PackageId};
use std::{
    collections::HashSet,
    io::{BufRead, BufReader},
    process::{Command, Stdio},
    thread,
};

use crate::{BuildArgs, WarningLevel};

const PRODUCTION_CODEGEN_OPTIONS: [&str; 6] = [
    "embed-bitcode=yes",
    "codegen-units=1",
    "lto=fat",
    "llvm-args=--inline-threshold=350",
    "llvm-args=-misched-prera-direction=bottomup",
    "llvm-args=-misched-postra-direction=bottomup",
];

fn codegen_option_name(option: &str) -> &str {
    option.split_once('=').map_or(option, |(name, _)| name)
}

fn user_codegen_options(flags: &[String]) -> Vec<&str> {
    let mut options = Vec::new();
    let mut index = 0;
    while index < flags.len() {
        let flag = flags[index].as_str();
        if flag == "-C" || flag == "--codegen" {
            if let Some(option) = flags.get(index + 1) {
                options.push(option.as_str());
                index += 2;
                continue;
            }
        } else if let Some(option) = flag
            .strip_prefix("--codegen=")
            .or_else(|| flag.strip_prefix("-C="))
            .or_else(|| flag.strip_prefix("-C"))
        {
            if !option.is_empty() {
                options.push(option);
            }
        }
        index += 1;
    }
    options
}

fn reject_production_codegen_overrides(args: &BuildArgs) -> Result<()> {
    let fixed_names: Vec<_> =
        PRODUCTION_CODEGEN_OPTIONS.iter().map(|option| codegen_option_name(option)).collect();
    let conflicts: Vec<_> = user_codegen_options(&args.rustflags)
        .into_iter()
        .filter(|option| {
            let name = codegen_option_name(option).replace('_', "-");
            fixed_names.contains(&name.as_str())
        })
        .collect();
    if !conflicts.is_empty() {
        anyhow::bail!(
            "production guest profile rejects overrides of fixed codegen options: {}",
            conflicts.join(", ")
        );
    }
    Ok(())
}

/// Get the arguments to build the program with the arguments from the [`BuildArgs`] struct.
pub(crate) fn get_program_build_args(args: &BuildArgs, target_spec: &str) -> Vec<String> {
    let mut build_args = vec![
        "build".to_string(),
        "--release".to_string(),
        "--target".to_string(),
        target_spec.to_owned(),
        "-Zjson-target-spec".to_string(),
        "-Z".to_string(),
        "build-std=std,panic_abort".to_string(),
    ];

    if args.ignore_rust_version {
        build_args.push("--ignore-rust-version".to_string());
    }

    for p in &args.packages {
        build_args.push("-p".to_string());
        build_args.push(p.to_string());
    }

    for b in &args.binaries {
        build_args.push("--bin".to_string());
        build_args.push(b.to_string());
    }

    if !args.features.is_empty() {
        build_args.push("--features".to_string());
        build_args.push(args.features.join(","));
    }

    if args.no_default_features {
        build_args.push("--no-default-features".to_string());
    }

    build_args.push("--locked".to_string());

    build_args
}

/// Encode the Rust flags for the RV64IM guest.
pub(crate) fn get_rust_compiler_flags(args: &BuildArgs) -> Result<String> {
    anyhow::ensure!(
        args.rustflags.iter().all(|flag| !flag.contains(['\x1f', '\0'])),
        "a rustflag must not contain the encoded-flags separator or NUL"
    );
    reject_production_codegen_overrides(args)?;
    let base = format!("link-arg=--image-base=0x{:08x}", abi::consts::GUEST_IMAGE_BASE);
    let rust_flags = [
        "-C",
        "passes=lower-atomic",
        // Keep the text segment above the fixed stack slot (`0x0020_0400`).
        "-C",
        "link-arg=-Ttext=0x00201000",
        "-C",
        &base,
        // The ELF image starts on a 2 KiB boundary in the guest address space.
        "-C",
        "link-arg=-z",
        "-C",
        "link-arg=max-page-size=2048",
        "-C",
        "panic=abort",
        "--cfg",
        "zkdtvm_syscalls",
        "--check-cfg",
        "cfg(zkdtvm_syscalls)",
    ];
    let production_flags = PRODUCTION_CODEGEN_OPTIONS.iter().flat_map(|option| ["-C", *option]);
    let rust_flags: Vec<_> = rust_flags
        .into_iter()
        .chain(production_flags)
        .chain(args.rustflags.iter().map(String::as_str))
        .collect();
    Ok(rust_flags.join("\x1f"))
}

/// Capture one tool response, preserving the tool's status and decoding error.
pub(crate) fn command_output(mut command: Command, description: &str) -> Result<String> {
    let output = command.output().with_context(|| format!("failed to run {description}"))?;
    if !output.status.success() {
        anyhow::bail!("{description} failed: {}", String::from_utf8_lossy(&output.stderr).trim());
    }
    Ok(String::from_utf8(output.stdout)
        .with_context(|| format!("{description} returned non-UTF-8 output"))?
        .trim()
        .to_owned())
}

/// Execute the command and handle the output depending on the context.
#[allow(clippy::print_stderr)] // Relay child diagnostics without mixing them with artifacts.
pub(crate) fn execute_command(
    mut command: Command,
    packages: &HashSet<&PackageId>,
    warnings: WarningLevel,
) -> Result<Vec<(String, Utf8PathBuf)>> {
    // With json-render-diagnostics Cargo prints diagnostics directly to stderr.
    let format = match warnings {
        WarningLevel::All => "--message-format=json-render-diagnostics",
        WarningLevel::Minimal => "--message-format=json",
    };
    let mut child = command
        .arg(format)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("failed to spawn command")?;
    let stdout = BufReader::new(child.stdout.take().context("missing child stdout pipe")?);
    let stderr = BufReader::new(child.stderr.take().context("missing child stderr pipe")?);

    // Cargo confirms both rebuilt and fresh executable artifacts in this invocation.
    let stderr_handle = thread::spawn(move || {
        for line in stderr.lines() {
            eprintln!("[zkdtvm] {}", line?);
        }
        std::io::Result::Ok(())
    });
    let mut artifacts = Vec::new();
    let mut parse_error = None;
    for message in Message::parse_stream(stdout) {
        match message {
            Ok(Message::CompilerArtifact(artifact))
                if packages.contains(&artifact.package_id)
                    && artifact.target.kind.iter().any(|kind| kind == "bin") =>
            {
                if let Some(path) = artifact.executable {
                    artifacts.push((artifact.target.name, path));
                }
            }
            Ok(Message::CompilerMessage(message)) => {
                if matches!(warnings, WarningLevel::Minimal)
                    && message.message.level == cargo_metadata::diagnostic::DiagnosticLevel::Warning
                {
                    continue;
                }
                if let Some(rendered) = message.message.rendered {
                    eprint!("{rendered}");
                } else {
                    eprintln!("{}", message.message.message);
                }
            }
            Ok(Message::TextLine(line)) => eprintln!("[zkdtvm] {line}"),
            Ok(_) => {}
            Err(error) => {
                parse_error.get_or_insert(error);
            }
        }
    }
    let stderr = stderr_handle.join();
    let result = child.wait();
    stderr.expect("guest stderr reader panicked")?;
    let result = result?;
    if !result.success() {
        anyhow::bail!("guest build command exited with {result}");
    }
    if let Some(error) = parse_error {
        return Err(error.into());
    }
    Ok(artifacts)
}

#[cfg(test)]
mod tests {
    use super::{get_rust_compiler_flags, PRODUCTION_CODEGEN_OPTIONS};
    use crate::BuildArgs;

    fn flags(args: &BuildArgs) -> Vec<String> {
        get_rust_compiler_flags(args).unwrap().split('\x1f').map(str::to_owned).collect()
    }

    #[test]
    fn production_is_default_and_contains_fixed_codegen_bundle_in_order() {
        let args = BuildArgs::default();
        let flags = flags(&args);
        let actual: Vec<_> = flags
            .windows(2)
            .filter_map(|pair| (pair[0] == "-C").then_some(pair[1].as_str()))
            .filter(|option| PRODUCTION_CODEGEN_OPTIONS.contains(option))
            .collect();
        assert_eq!(actual, PRODUCTION_CODEGEN_OPTIONS);
        assert!(flags
            .windows(4)
            .any(|w| w
                == ["-C", "link-arg=-Ttext=0x00201000", "-C", "link-arg=--image-base=0x00200800"]));
    }

    #[test]
    fn rustflag_elements_cannot_inject_encoded_arguments() {
        for flag in ["--cfg=ok\x1f-Clto=thin", "--cfg=bad\0value"] {
            assert!(get_rust_compiler_flags(&BuildArgs {
                rustflags: vec![flag.into()],
                ..Default::default()
            })
            .is_err());
        }
        assert!(get_rust_compiler_flags(&BuildArgs {
            rustflags: vec!["-C".into(), "link-arg=--gc-sections".into()],
            ..Default::default()
        })
        .is_ok());
    }

    #[test]
    fn production_rejects_all_spellings_of_fixed_options() {
        for rustflags in [
            vec!["-C".into(), "lto=thin".into()],
            vec!["-C=codegen-units=8".into()],
            vec!["-Cllvm-args=--inline-threshold=1".into()],
        ] {
            let args = BuildArgs { rustflags, ..Default::default() };
            assert!(get_rust_compiler_flags(&args).is_err());
        }
    }
}
