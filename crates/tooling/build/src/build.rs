// Cargo reads build-script directives from stdout.
#![allow(clippy::print_stdout)]

use std::{
    ffi::OsStr,
    io::Read,
    path::{Component, Path, PathBuf},
    process::Command,
};

use anyhow::{Context, Result};
use cargo_metadata::{camino::Utf8PathBuf, Metadata};
use sha2::{Digest, Sha256};

use crate::{
    command::{
        local::{
            create_local_command, pinned_metadata, remapped_rustflags, resolve_toolchain_paths,
            PinnedRust, ToolchainPaths,
        },
        utils::{command_output, execute_command, get_program_build_args},
        TOOLCHAIN_NAME,
    },
    BuildArgs, WarningLevel, BUILD_TARGET,
};

/// Builds selected guest binaries using the pinned toolchain and current lock policy.
/// Resolves metadata, may install missing Rust components, runs Cargo and tool identity
/// subprocesses, and writes build-manifest sidecars. An output directory receives copies
/// that replace existing ELF/sidecar files; returned paths still refer to Cargo artifacts.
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
    execute_build_with_metadata(args, &program_dir, &metadata, rust)
}

fn execute_build_with_metadata(
    args: &BuildArgs,
    program_dir: &Utf8PathBuf,
    program_metadata: &cargo_metadata::Metadata,
    rust: PinnedRust,
) -> Result<Vec<(String, Utf8PathBuf)>> {
    let tools = resolve_toolchain_paths(rust)?;
    if std::env::var_os("OUT_DIR").is_some() {
        println!("cargo:rerun-if-changed={}", tools.clang.path.display());
    }
    let rustflags = remapped_rustflags(args, program_metadata, &tools.sysroot)?;
    let cargo_args = get_program_build_args(args);
    let cmd =
        create_local_command(args, program_dir, program_metadata, &tools, &rustflags, &cargo_args)?;

    let packages = selected_packages(program_metadata, args)?;
    let artifacts = execute_command(cmd)?;
    let mut target_elf_paths = artifacts
        .into_iter()
        .filter_map(|artifact| {
            if !packages.iter().any(|package| package.id == artifact.package_id)
                || !artifact.target.kind.iter().any(|kind| kind == "bin")
            {
                return None;
            }
            artifact.executable.map(|path| (artifact.target.name, path))
        })
        .collect::<Vec<_>>();
    target_elf_paths.sort_unstable();
    target_elf_paths.dedup();
    anyhow::ensure!(!target_elf_paths.is_empty(), "build produced no guest ELF binaries");

    if target_elf_paths.len() > 1 && args.elf_name.is_some() {
        anyhow::bail!("--elf-name is not supported when --output-directory is used and multiple ELFs are built.");
    }

    write_build_manifests(program_metadata, &target_elf_paths, &tools, &rustflags, &cargo_args)?;

    if let Some(output_directory) = &args.output_directory {
        // The path to the output directory, maybe relative or absolute.
        let output_directory = PathBuf::from(output_directory);

        // Ensure the output directory is a directory. If it doesnt exist, this is false.
        if output_directory.is_file() {
            anyhow::bail!("--output-directory is a file.");
        }

        // Ensure the output directory exists.
        std::fs::create_dir_all(&output_directory)?;

        // Copy the ELF files to the output directory.
        for (_, elf_path) in target_elf_paths.iter() {
            let elf_name = elf_path
                .file_name()
                .ok_or_else(|| anyhow::anyhow!("ELF path has no file name: {elf_path}"))?;
            let output_path = output_directory.join(args.elf_name.as_deref().unwrap_or(elf_name));

            std::fs::copy(elf_path, &output_path)?;
            let manifest_path = build_manifest_path(elf_path)?;
            let output_path = Utf8PathBuf::from_path_buf(output_path)
                .map_err(|path| anyhow::anyhow!("output path is not valid UTF-8: {path:?}"))?;
            let output_manifest_path = build_manifest_path(&output_path)?;
            std::fs::copy(manifest_path, output_manifest_path)?;
        }
    }

    print_elf_paths_cargo_directives(&target_elf_paths);

    Ok(target_elf_paths)
}

fn sha256(path: &Path) -> Result<String> {
    let bytes =
        std::fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}

fn build_manifest_path(elf_path: &Utf8PathBuf) -> Result<PathBuf> {
    let elf_path = elf_path.as_std_path();
    let file_name = elf_path
        .file_name()
        .ok_or_else(|| anyhow::anyhow!("ELF path has no file name: {}", elf_path.display()))?
        .to_string_lossy();
    Ok(elf_path.with_file_name(format!("{file_name}.zkdtvm-build.toml")))
}

fn optional_file_identity(label: &str, path: &Path, output: &mut String) -> Result<()> {
    if path.is_file() {
        output.push_str(&format!("{label}_sha256 = {:?}\n", sha256(path)?));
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
    for arg in cargo_args {
        flags.push_str(&format!("  {arg:?},\n"));
    }
    flags.push_str("]\n");
    for (target_name, elf_path) in target_elf_paths {
        let mut manifest = String::from("manifest_version = 2\n");
        manifest.push_str(&format!("target_name = {target_name:?}\n"));
        manifest.push_str(&common);
        manifest.push_str(&format!(
            "elf_file = {:?}\n",
            elf_path.file_name().unwrap_or(elf_path.as_str())
        ));
        manifest.push_str(&format!("elf_sha256 = {:?}\n", sha256(elf_path.as_std_path())?));
        manifest.push_str(&format!("elf_bytes = {}\n", std::fs::metadata(elf_path)?.len()));
        manifest.push_str(&flags);
        std::fs::write(build_manifest_path(elf_path)?, manifest)?;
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

    // Activate the build command if the dependencies change.
    if in_build_script {
        cargo_rerun_if_changed(&metadata, program_dir, args)?;
    }

    // Build the program with the given arguments.
    let program_dir = Utf8PathBuf::from_path_buf(program_dir.to_path_buf())
        .map_err(|path| anyhow::anyhow!("program directory is not valid UTF-8: {path:?}"))?;
    execute_build_with_metadata(args, &program_dir, &metadata, rust)?;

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

fn selected_packages<'a>(
    metadata: &'a Metadata,
    args: &BuildArgs,
) -> Result<Vec<&'a cargo_metadata::Package>> {
    if args.packages.is_empty() {
        metadata
            .workspace_default_members
            .iter()
            .map(|id| {
                metadata
                    .packages
                    .iter()
                    .find(|p| p.id == *id)
                    .ok_or_else(|| anyhow::anyhow!("cannot find package for {}", id))
            })
            .collect::<Result<Vec<_>>>()
    } else {
        args.packages
            .iter()
            .map(|name| {
                metadata
                    .packages
                    .iter()
                    .find(|p| p.name == *name)
                    .ok_or_else(|| anyhow::anyhow!("cannot find package named {}", name))
            })
            .collect::<Result<Vec<_>>>()
    }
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

/// Track the selected guest sources, manifests, workspace lock, and local dependencies.
fn cargo_rerun_if_changed(metadata: &Metadata, program_dir: &Path, args: &BuildArgs) -> Result<()> {
    if std::env::var_os("OUT_DIR").is_none() {
        return Ok(());
    }
    // Retain conventional root inputs as well as the selected workspace members below.
    // Ref: https://doc.rust-lang.org/nightly/cargo/reference/build-scripts.html#rerun-if-changed
    let dirs = [
        program_dir.join("src"),
        program_dir.join("bin"),
        program_dir.join("build.rs"),
        program_dir.join("Cargo.toml"),
    ];
    for dir in dirs {
        if dir.exists() {
            let canonical = dir
                .canonicalize()
                .with_context(|| format!("failed to canonicalize {}", dir.display()))?;
            println!("cargo::rerun-if-changed={}", canonical.display());
        }
    }

    // Re-run the build script if the workspace root's Cargo.lock changes. If the program is its own
    // workspace, this will be the program's Cargo.lock.
    println!("cargo:rerun-if-changed={}", metadata.workspace_root.join("Cargo.lock").as_str());

    // A virtual workspace root has no src directory. Track the selected members themselves,
    // including targets whose source lives outside the conventional src tree.
    for package in selected_packages(metadata, args)? {
        let root = package.manifest_path.parent().ok_or_else(|| {
            anyhow::anyhow!("package manifest has no directory: {}", package.manifest_path)
        })?;
        println!("cargo:rerun-if-changed={}", package.manifest_path);
        for name in ["src", "build.rs"] {
            let path = root.join(name);
            if path.exists() {
                println!("cargo:rerun-if-changed={path}");
            }
        }
        for target in &package.targets {
            if target.kind.iter().any(|kind| kind == "custom-build")
                || args.binaries.is_empty()
                || args.binaries.contains(&target.name)
            {
                println!("cargo:rerun-if-changed={}", target.src_path);
            }
        }
    }

    // Re-run if any local dependency changes.
    for package in &metadata.packages {
        for dependency in &package.dependencies {
            if let Some(path) = &dependency.path {
                println!("cargo:rerun-if-changed={}", path.as_str());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::sanitize_rustflags_for_manifest;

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
