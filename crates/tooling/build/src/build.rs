// Cargo reads build-script directives from stdout.
#![allow(clippy::print_stdout)]

use std::{
    collections::{BTreeSet, HashSet},
    ffi::OsStr,
    io::Read,
    os::unix::fs::MetadataExt,
    path::{Component, Path, PathBuf},
    process::Command,
};

use anyhow::{Context, Result};
use cargo_metadata::{camino::Utf8PathBuf, Metadata};
use sha2::{Digest, Sha256};

use crate::{
    command::{
        local::{
            create_local_command, guest_compilation, pinned_metadata, resolve_toolchain_paths,
            uses_memory_precompiles, PinnedRust, ToolchainPaths,
        },
        utils::{command_output, execute_command, get_program_build_args},
        TOOLCHAIN_NAME,
    },
    BuildArgs, WarningLevel, BUILD_TARGET,
};

/// Builds selected guest binaries using the pinned toolchain and current lock policy.
/// Resolves metadata, may install missing Rust components, runs Cargo and tool identity
/// subprocesses, and writes build-manifest sidecars. An output directory receives copies
/// that replace existing regular files. In-place exports reuse the Cargo files.
/// Conflicting paths and file aliases are rejected. Returns the original Cargo paths.
/// `program_dir = None` uses the current directory. Failures can leave build outputs.
pub fn execute_build_program(
    args: &BuildArgs,
    program_dir: Option<PathBuf>,
) -> Result<Vec<(String, Utf8PathBuf)>> {
    validate_build_args(args)?;
    let program_dir = match program_dir {
        Some(dir) => dir,
        None => std::env::current_dir().context("failed to get current directory")?,
    };
    let program_dir: Utf8PathBuf = program_dir
        .try_into()
        .map_err(|path| anyhow::anyhow!("program directory is not valid UTF-8: {path:?}"))?;

    // Get the program metadata.
    let program_metadata_file = program_dir.join("Cargo.toml");
    let (metadata, rust) = pinned_metadata(&program_metadata_file, args)?;
    execute_build_with_metadata(args, &program_dir, &metadata, rust, false)
}

fn execute_build_with_metadata(
    args: &BuildArgs,
    program_dir: &Utf8PathBuf,
    program_metadata: &cargo_metadata::Metadata,
    rust: PinnedRust,
    build_script: bool,
) -> Result<Vec<(String, Utf8PathBuf)>> {
    let tools = resolve_toolchain_paths(rust)?;
    let compilation = guest_compilation(args, program_metadata, &tools.sysroot)?;
    let mut rustflags = compilation.rustflags;
    if build_script {
        println!("cargo:rerun-if-changed={}", tools.clang.path.display());
        for path in guest_inputs(program_metadata, &compilation.reachable) {
            println!("cargo:rerun-if-changed={path}");
        }
        if matches!(args.warning_level, WarningLevel::All) {
            let version = tools.rustc_verbose.lines().next().unwrap_or_default();
            println!("cargo:warning=rustc +{TOOLCHAIN_NAME} --version: {version}");
        }
    }
    let spec_dir = tempfile::tempdir()?;
    let target_spec = spec_dir.path().join(format!("{BUILD_TARGET}.json"));
    std::fs::write(&target_spec, crate::TARGET_SPEC)?;
    let cargo_args =
        get_program_build_args(args, target_spec.to_str().context("non-UTF-8 target path")?);
    let command = |flags: &str| {
        create_local_command(program_dir, program_metadata, &tools, flags, &cargo_args)
    };
    if uses_memory_precompiles(command(&rustflags)?, program_metadata)? {
        for symbol in ["memcpy", "memmove", "memset"] {
            rustflags.push_str(&format!("\x1f-C\x1flink-arg=--wrap={symbol}"));
        }
    }
    let warnings = if build_script { WarningLevel::All } else { args.warning_level };
    let mut target_elf_paths =
        execute_command(command(&rustflags)?, &compilation.packages, warnings)?;
    target_elf_paths.sort_unstable();
    target_elf_paths.dedup();
    anyhow::ensure!(!target_elf_paths.is_empty(), "build produced no guest ELF binaries");

    if target_elf_paths.len() > 1 && args.elf_name.is_some() {
        anyhow::bail!("--elf-name is not supported when --output-directory is used and multiple ELFs are built.");
    }

    let exports = export_paths(args, &target_elf_paths)?;
    write_build_manifests(
        program_metadata,
        &target_elf_paths,
        &exports,
        &tools,
        &rustflags,
        &cargo_args,
    )?;
    Ok(target_elf_paths)
}

pub(crate) fn hash_file(hash: &mut Sha256, path: &Path) -> Result<()> {
    let context = || format!("failed to read {}", path.display());
    let mut file = std::fs::File::open(path).with_context(context)?;
    let mut buffer = [0; 64 * 1024];
    loop {
        match file.read(&mut buffer) {
            Ok(0) => return Ok(()),
            Ok(n) => hash.update(&buffer[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e).with_context(context),
        }
    }
}

pub(crate) fn sha256(path: &Path) -> Result<sha2::digest::Output<Sha256>> {
    let mut hash = Sha256::new();
    hash_file(&mut hash, path)?;
    Ok(hash.finalize())
}

fn build_manifest_path(elf: &Path) -> PathBuf {
    let mut name = elf.file_name().expect("ELF file name").to_owned();
    name.push(".zkdtvm-build.toml");
    elf.with_file_name(name)
}

// Check the whole set before copying. A renamed ELF can also collide with a sidecar.
fn export_paths(
    args: &BuildArgs,
    artifacts: &[(String, Utf8PathBuf)],
) -> Result<Vec<Option<PathBuf>>> {
    let output = args.output_directory.as_ref().map(Path::new);
    if let Some(dir) = output {
        std::fs::create_dir_all(dir)?;
    }
    let output = output.map(Path::canonicalize).transpose()?;
    let mut paths = HashSet::new();
    let mut files = HashSet::new();
    let mut register = |elf: &Path| -> Result<()> {
        for path in [elf.to_owned(), build_manifest_path(elf)] {
            anyhow::ensure!(paths.insert(path.clone()), "conflicting path {}", path.display());
            match path.symlink_metadata() {
                Ok(meta) => anyhow::ensure!(
                    meta.is_file() && files.insert((meta.dev(), meta.ino())),
                    "ambiguous build output {}",
                    path.display()
                ),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
        Ok(())
    };
    let mut exports = Vec::with_capacity(artifacts.len());
    for (_, elf) in artifacts {
        let name = elf.file_name().context("missing Cargo ELF file name")?;
        let source =
            elf.as_std_path().parent().context("missing ELF directory")?.canonicalize()?.join(name);
        register(&source)?;
        let export = output.as_ref().map(|dir| dir.join(args.elf_name.as_deref().unwrap_or(name)));
        let export = export.filter(|path| path != &source);
        if let Some(path) = &export {
            register(path)?;
        }
        exports.push(export);
    }
    Ok(exports)
}

fn optional_file_identity(label: &str, path: &Path, output: &mut String) -> Result<()> {
    if path.is_file() {
        output.push_str(&format!("{label}_sha256 = \"{:x}\"\n", sha256(path)?));
    }
    Ok(())
}

fn sanitize_rustflags_for_manifest(rustflags: &str) -> Vec<String> {
    let mut sanitized = Vec::new();
    let mut redact_next = false;
    for flag in rustflags.split('\x1f') {
        if redact_next {
            redact_next = false;
            if let Some((_, virtual_prefix)) = flag.split_once('=') {
                sanitized.push(format!("<redacted>={virtual_prefix}"));
            } else {
                sanitized.push(flag.to_owned());
            }
            continue;
        }
        if flag == "--remap-path-prefix" {
            redact_next = true;
            sanitized.push(flag.to_owned());
        } else if let Some(rest) = flag.strip_prefix("--remap-path-prefix=") {
            if let Some((_, virtual_prefix)) = rest.split_once('=') {
                sanitized.push(format!("--remap-path-prefix=<redacted>={virtual_prefix}"));
            } else {
                sanitized.push(flag.to_owned());
            }
        } else {
            sanitized.push(flag.to_owned());
        }
    }
    sanitized
}

fn write_build_manifests(
    metadata: &cargo_metadata::Metadata,
    target_elf_paths: &[(String, Utf8PathBuf)],
    exports: &[Option<PathBuf>],
    tools: &ToolchainPaths,
    rustflags: &str,
    cargo_args: &[String],
) -> Result<()> {
    let rustc_verbose = &tools.rustc_verbose;
    let rustc_version = rustc_verbose.lines().next().unwrap_or_default();
    let mut cargo_version_command = Command::new(&tools.cargo);
    cargo_version_command.arg("--version");
    let cargo_version = command_output(cargo_version_command, "pinned cargo --version")?;
    let clang_version = &tools.clang.version;
    let mut llvm_ar_version_command = Command::new(&tools.llvm_ar);
    llvm_ar_version_command.arg("--version");
    let llvm_ar_version = command_output(llvm_ar_version_command, "llvm-ar --version")?;

    let workspace_root = metadata.workspace_root.as_std_path();
    let workspace_manifest = workspace_root.join("Cargo.toml");
    let workspace_lock = workspace_root.join("Cargo.lock");

    let mut common = String::new();
    common.push_str("profile = \"production\"\n");
    common.push_str(&format!("target = {BUILD_TARGET:?}\n"));
    common
        .push_str(&format!("target_spec_sha256 = \"{:x}\"\n", Sha256::digest(crate::TARGET_SPEC)));
    common.push_str(&format!("toolchain = {TOOLCHAIN_NAME:?}\n"));
    common.push_str("capabilities = [\"zkdtvm_syscalls\"]\n");
    common.push_str("locked = true\n");
    common.push_str(&format!("cargo_version = {cargo_version:?}\n"));
    common.push_str(&format!("rustc_version = {rustc_version:?}\n"));
    common.push_str(&format!("rustc_verbose = {rustc_verbose:?}\n"));
    common.push_str(&format!("clang_version = {clang_version:?}\n"));
    common.push_str(&format!("llvm_ar_version = {llvm_ar_version:?}\n"));
    optional_file_identity("cargo", &tools.cargo, &mut common)?;
    optional_file_identity("rustc", &tools.rustc, &mut common)?;
    common.push_str(&format!("clang_sha256 = {:?}\n", tools.clang.sha256));
    optional_file_identity("llvm_ar", &tools.llvm_ar, &mut common)?;
    optional_file_identity("rustc_wrapper", &tools.rustc_wrapper, &mut common)?;
    optional_file_identity("workspace_manifest", &workspace_manifest, &mut common)?;
    optional_file_identity("workspace_lock", &workspace_lock, &mut common)?;
    let mut flags = String::new();
    flags.push_str("rustflags = [\n");
    for flag in sanitize_rustflags_for_manifest(rustflags) {
        flags.push_str(&format!("  {flag:?},\n"));
    }
    flags.push_str("]\nprogram_build_args = [\n");
    let target_spec_suffix = format!("/{BUILD_TARGET}.json");
    for arg in cargo_args {
        let arg = if arg.ends_with(&target_spec_suffix) { BUILD_TARGET } else { arg };
        flags.push_str(&format!("  {arg:?},\n"));
    }
    flags.push_str("]\n");
    for ((target_name, elf_path), export) in target_elf_paths.iter().zip(exports) {
        let source = elf_path.as_std_path();
        let digest = sha256(source)?;
        let bytes = source.metadata()?.len();
        let write_manifest = |path: &Path| -> Result<()> {
            let name = path.file_name().and_then(OsStr::to_str).context("invalid ELF name")?;
            let manifest = format!(
                "manifest_version = 2\ntarget_name = {target_name:?}\n{common}elf_file = {name:?}\n\
                 elf_sha256 = \"{digest:x}\"\nelf_bytes = {bytes}\n{flags}"
            );
            std::fs::write(build_manifest_path(path), manifest)?;
            Ok(())
        };
        write_manifest(source)?;
        if let Some(path) = export {
            std::fs::copy(source, path)?;
            write_manifest(path)?;
        }
    }
    Ok(())
}

/// Shared build-script implementation for default and explicit arguments.
pub(crate) fn build_program_internal(path: &str, args: &BuildArgs) {
    if let Err(error) = build_program_from_script(path, args) {
        panic!("failed to build zkDTVM program: {error:#}");
    }
}

fn build_program_from_script(path: &str, args: &BuildArgs) -> Result<()> {
    validate_build_args(args)?;
    let program_dir = std::path::Path::new(path);
    let in_build_script = std::env::var_os("OUT_DIR").is_some();
    if in_build_script {
        println!("cargo:rerun-if-env-changed=ZKDTVM_PREBUILT_ELF_DIR");
        println!("cargo:rerun-if-env-changed=ZKDTVM_GUEST_CLANG");
        println!("cargo:rerun-if-env-changed=PATH");
    }
    if let Some(directory) = std::env::var_os("ZKDTVM_PREBUILT_ELF_DIR").filter(|v| !v.is_empty()) {
        let paths = prebuilt_elf_paths(Path::new(&directory)).context(
            "ZKDTVM_PREBUILT_ELF_DIR must contain guest ELF files named by Cargo binary target",
        )?;
        if in_build_script {
            println!("cargo:rerun-if-changed={}", Path::new(&directory).display());
            for (_, path) in &paths {
                println!("cargo:rerun-if-changed={path}");
            }
        }
        print_elf_paths_cargo_directives(&paths);
        return Ok(());
    }

    // Get the root package name and metadata.
    let metadata_file = program_dir.join("Cargo.toml");
    let (metadata, rust) = pinned_metadata(&metadata_file, args)?;
    let root_package = metadata.root_package();
    let root_package_name = root_package.as_ref().map(|p| p.name.as_str()).unwrap_or("Program");

    // Build the program with the given arguments.
    let program_dir = Utf8PathBuf::from_path_buf(program_dir.to_path_buf())
        .map_err(|path| anyhow::anyhow!("program directory is not valid UTF-8: {path:?}"))?;
    let paths = execute_build_with_metadata(args, &program_dir, &metadata, rust, in_build_script)?;
    print_elf_paths_cargo_directives(&paths);

    if in_build_script && matches!(args.warning_level, WarningLevel::All) {
        println!("cargo:warning={} built", root_package_name);
    }
    Ok(())
}

/// Explicit artifact input for host builds that reuse previously built guest programs.
/// No guest manifest is parsed and no build output is created or overwritten.
pub fn resolve_prebuilt_elf(directory: &Path, artifact_name: &str) -> Result<PathBuf> {
    validate_single_file_name(artifact_name, "artifact_name")?;
    let path = directory.join(artifact_name);
    anyhow::ensure!(path.is_file() && has_elf_magic(&path)?, "not a guest ELF: {}", path.display());
    Ok(path.canonicalize()?)
}

fn validate_build_args(args: &BuildArgs) -> Result<()> {
    if let Some(name) = &args.elf_name {
        anyhow::ensure!(args.output_directory.is_some(), "--elf-name requires --output-directory");
        validate_single_file_name(name, "--elf-name")?;
    }
    Ok(())
}

fn validate_single_file_name(name: &str, label: &str) -> Result<()> {
    let mut components = Path::new(name).components();
    let valid = matches!(
        (components.next(), components.next()),
        (Some(Component::Normal(file)), None) if file == OsStr::new(name) && !name.contains('\\')
    );
    anyhow::ensure!(valid, "{label} must be a single file name: {name:?}");
    Ok(())
}

fn has_elf_magic(path: &Path) -> Result<bool> {
    let mut magic = [0; 4];
    Ok(std::fs::File::open(path)?.read_exact(&mut magic).is_ok() && magic == *b"\x7fELF")
}

fn prebuilt_elf_paths(directory: &Path) -> Result<Vec<(String, Utf8PathBuf)>> {
    let mut paths = Vec::new();
    for entry in std::fs::read_dir(directory)? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        if !has_elf_magic(&entry.path())? {
            continue;
        }
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| anyhow::anyhow!("ELF target name is not UTF-8"))?;
        let path = Utf8PathBuf::from_path_buf(entry.path().canonicalize()?)
            .map_err(|path| anyhow::anyhow!("ELF path is not UTF-8: {path:?}"))?;
        paths.push((name, path));
    }
    anyhow::ensure!(!paths.is_empty(), "no guest ELFs in {}", directory.display());
    paths.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    Ok(paths)
}

/// Prints cargo directives setting relevant `ZKDTVM_ELF_` environment variables.
fn print_elf_paths_cargo_directives(target_elf_paths: &[(String, Utf8PathBuf)]) {
    if std::env::var_os("OUT_DIR").is_none() {
        return;
    }
    for (target_name, elf_path) in target_elf_paths.iter() {
        println!("cargo:rustc-env=ZKDTVM_ELF_{}={}", target_name, elf_path);
    }
}

/// Use the same resolved, non-dev closure as the guest's compiler flags.
pub(crate) fn guest_inputs(
    metadata: &Metadata,
    reachable: &HashSet<&cargo_metadata::PackageId>,
) -> BTreeSet<Utf8PathBuf> {
    let mut paths = BTreeSet::from([
        metadata.workspace_root.join("Cargo.toml"),
        metadata.workspace_root.join("Cargo.lock"),
    ]);
    for package in &metadata.packages {
        if package.source.is_some() || !reachable.contains(&package.id) {
            continue;
        }
        paths.insert(package.manifest_path.clone());
        let root = package.manifest_path.parent().expect("Cargo manifest directory");
        for name in ["src", "bin", "build.rs"] {
            let path = root.join(name);
            if path.exists() {
                paths.insert(path);
            }
        }
        for target in &package.targets {
            let auxiliary = target
                .kind
                .iter()
                .any(|kind| matches!(kind.as_str(), "test" | "bench" | "example"));
            if !auxiliary && !target.src_path.ancestors().any(|path| paths.contains(path)) {
                paths.insert(target.src_path.clone());
            }
        }
    }
    paths
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exports_distinguish_in_place_files_from_aliases() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let elf = dir.path().join("invoice");
        std::fs::write(&elf, b"ELF")?;
        let artifacts = [("invoice".into(), Utf8PathBuf::from_path_buf(elf.clone()).unwrap())];
        let mut args = BuildArgs {
            output_directory: Some(dir.path().display().to_string()),
            ..Default::default()
        };
        assert_eq!(export_paths(&args, &artifacts)?, [None]);
        args.elf_name = Some("invoice.elf".into());
        let copy = dir.path().canonicalize()?.join("invoice.elf");
        assert_eq!(export_paths(&args, &artifacts)?, [Some(copy.clone())]);
        std::fs::hard_link(&elf, copy)?;
        assert!(export_paths(&args, &artifacts).is_err());
        assert_eq!(std::fs::read(elf)?, b"ELF");
        Ok(())
    }

    #[test]
    fn manifest_rustflags_redact_host_remap_prefixes() {
        let flags = [
            "-C",
            "opt-level=3",
            "--remap-path-prefix",
            "/Users/alice/src/repo=/zkdtvm/workspace/guest",
            "--remap-path-prefix=/home/bob/.cargo=/dtvm/cargo-home",
        ]
        .join("\x1f");
        assert_eq!(
            sanitize_rustflags_for_manifest(&flags),
            vec![
                "-C",
                "opt-level=3",
                "--remap-path-prefix",
                "<redacted>=/zkdtvm/workspace/guest",
                "--remap-path-prefix=<redacted>=/dtvm/cargo-home",
            ]
        );
    }
}
