use std::{
    cmp::Reverse,
    collections::{HashMap, HashSet},
    env, fs,
    os::unix::fs::{MetadataExt, PermissionsExt},
    path::{Path, PathBuf},
    process::Command,
    sync::{Mutex, OnceLock},
};

use anyhow::{Context, Result};
use cargo_metadata::{camino::Utf8PathBuf, PackageId};
use sha2::{Digest, Sha256};

use crate::{
    build::{hash_file, sha256},
    BuildArgs, HELPER_TARGET_SUBDIR,
};

use super::utils::{command_output, get_rust_compiler_flags};

const TARGET_ENV_SUFFIX: &str = "riscv64im_antchain_zkvm_elf";
const TARGET_CFLAGS: &str = "--target=riscv64-unknown-none-elf -march=rv64im -mabi=lp64";

fn toolchain_command(args: &[&str]) -> Command {
    let mut command = Command::new("rustup");
    command.args(args);
    command
}

fn component_is_installed(installed: &str, component: &str) -> bool {
    installed.lines().any(|line| line == component || line.starts_with(&format!("{component}-")))
}

fn ensure_toolchain() -> Result<()> {
    let available = toolchain_command(&["run", super::TOOLCHAIN_NAME, "rustc", "--version"])
        .stdout(std::process::Stdio::null())
        .status()
        .context("rustup is required to install the upstream zkVM Rust toolchain")?
        .success();

    if !available {
        let status = toolchain_command(&[
            "toolchain",
            "install",
            super::TOOLCHAIN_NAME,
            "--profile",
            "minimal",
        ])
        .stdout(std::io::stderr())
        .status()
        .context("failed to install the upstream zkVM Rust toolchain")?;
        if !status.success() {
            anyhow::bail!("failed to install Rust toolchain {}", super::TOOLCHAIN_NAME);
        }
        return Ok(());
    }

    Ok(())
}

fn ensure_build_components(install: bool) -> Result<()> {
    let installed = command_output(
        toolchain_command(&[
            "component",
            "list",
            "--installed",
            "--toolchain",
            super::TOOLCHAIN_NAME,
        ]),
        "rustup component list",
    )?;
    let missing: Vec<_> = ["rust-src", "llvm-tools"]
        .into_iter()
        .filter(|component| !component_is_installed(&installed, component))
        .collect();
    if !missing.is_empty() {
        anyhow::ensure!(install, "missing Rust components: {}", missing.join(", "));
        let mut command =
            toolchain_command(&["component", "add", "--toolchain", super::TOOLCHAIN_NAME]);
        command.args(&missing).stdout(std::io::stderr());
        let status = command.status().context("failed to install Rust toolchain components")?;
        if !status.success() {
            anyhow::bail!("failed to install Rust components: {}", missing.join(", "));
        }
    }
    Ok(())
}

pub(crate) struct PinnedRust {
    pub cargo: PathBuf,
    pub rustc: PathBuf,
}

fn resolve_pinned_rust() -> Result<PinnedRust> {
    ensure_toolchain()?;
    pinned_rust_paths()
}

fn pinned_rust_paths() -> Result<PinnedRust> {
    let cargo = PathBuf::from(command_output(
        toolchain_command(&["which", "--toolchain", super::TOOLCHAIN_NAME, "cargo"]),
        "rustup which cargo",
    )?);
    let rustc = PathBuf::from(command_output(
        toolchain_command(&["which", "--toolchain", super::TOOLCHAIN_NAME, "rustc"]),
        "rustup which rustc",
    )?);
    Ok(PinnedRust { cargo, rustc })
}

#[derive(Clone, Debug)]
pub(crate) struct ToolchainPaths {
    pub cargo: PathBuf,
    pub rustc: PathBuf,
    pub clang: GuestClang,
    pub llvm_ar: PathBuf,
    pub rustc_wrapper: PathBuf,
    pub sysroot: PathBuf,
    pub rustc_verbose: String,
}

#[derive(Clone, Debug)]
pub(crate) struct GuestClang {
    pub path: PathBuf,
    pub version: String,
    pub sha256: String,
    pub cache_key: String,
}

static RUSTC_WRAPPER: OnceLock<(PathBuf, [u8; 32])> = OnceLock::new();
static RUSTC_WRAPPER_BUILD: Mutex<()> = Mutex::new(());

fn executable(path: &Path) -> bool {
    let Ok(name) = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()) else {
        return false;
    };
    // SAFETY: name is a live, NUL-terminated pathname.
    unsafe { libc::access(name.as_ptr(), libc::X_OK) == 0 }
}

fn path_binary(name: &str, path: &std::ffi::OsStr) -> Result<PathBuf> {
    env::split_paths(path)
        .map(|dir| dir.join(name))
        .find(|candidate| candidate.is_file() && executable(candidate))
        .with_context(|| format!("required executable {name} was not found in PATH"))
}

pub(crate) fn resolve_guest_clang() -> Result<GuestClang> {
    if let Some(path) = env::var_os("ZKDTVM_GUEST_CLANG") {
        return inspect_clang(Path::new(&path))
            .with_context(|| format!("ZKDTVM_GUEST_CLANG={path:?}"));
    }
    let path = path_binary("clang", &env::var_os("PATH").context("PATH is not set")?)?;
    inspect_clang(&path)
}

fn inspect_clang(path: &Path) -> Result<GuestClang> {
    let clang = path.canonicalize()?;
    let mut command = Command::new(&clang);
    command.arg("--version");
    let version = command_output(command, "guest clang --version")?;
    let major = version.split("clang version ").nth(1).and_then(|v| v.split('.').next());
    anyhow::ensure!(major == Some("14"), "guest builds require Clang 14, got {version:?}");
    let sha256 = format!("{:x}", sha256(&clang)?);
    let cache_key =
        format!("{:x}", Sha256::digest(format!("{}\n{version}\n{sha256}", clang.display())));
    Ok(GuestClang { path: clang, version, sha256, cache_key })
}

fn verify_private_wrapper(path: &Path, expected_hash: &[u8; 32]) -> Result<()> {
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.file_type().is_file() || metadata.uid() != unsafe { libc::geteuid() } {
        anyhow::bail!("rustc wrapper is not a regular file owned by the current user");
    }
    if metadata.permissions().mode() & 0o077 != 0 {
        anyhow::bail!("rustc wrapper permissions are not private");
    }
    let actual = sha256(path)?;
    if actual[..] != expected_hash[..] {
        anyhow::bail!("rustc wrapper changed after its private atomic build");
    }
    Ok(())
}

fn verify_private_dir(path: &Path) -> Result<()> {
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.file_type().is_dir()
        || metadata.uid() != unsafe { libc::geteuid() }
        || metadata.permissions().mode() & 0o077 != 0
    {
        anyhow::bail!(
            "private wrapper directory {} is not owned with 0700 permissions",
            path.display()
        );
    }
    Ok(())
}

fn create_private_wrapper_dir(path: &Path) -> Result<()> {
    fs::create_dir(path).with_context(|| {
        format!(
            "refusing pre-existing rustc wrapper directory {}; remove the untrusted entry",
            path.display()
        )
    })?;
    fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
    verify_private_dir(path)
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn private_wrapper_cache_dir() -> Result<PathBuf> {
    let base = env::var_os("ZKDTVM_BUILD_CACHE_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            env::var_os("XDG_CACHE_HOME")
                .filter(|v| !v.is_empty())
                .map(|dir| PathBuf::from(dir).join("zkdtvm-build"))
        })
        .or_else(|| dirs::home_dir().map(|home| home.join(".cache/zkdtvm-build")))
        .unwrap_or_else(|| {
            env::temp_dir().join(format!("zkdtvm-build-{}", unsafe { libc::geteuid() }))
        });
    let wrappers = base.join("wrappers");
    if !wrappers.exists() {
        fs::create_dir_all(&wrappers)?;
        fs::set_permissions(&wrappers, fs::Permissions::from_mode(0o700))?;
    }
    verify_private_dir(&wrappers)?;
    Ok(wrappers)
}

fn build_private_rustc_wrapper(
    rustc: &Path,
    rustc_version: &str,
    rustc_sysroot: &Path,
) -> Result<PathBuf> {
    if let Some((path, hash)) = RUSTC_WRAPPER.get() {
        verify_private_wrapper(path, hash)?;
        return Ok(path.clone());
    }
    let _guard = RUSTC_WRAPPER_BUILD.lock().expect("rustc wrapper build mutex poisoned");
    if let Some((path, hash)) = RUSTC_WRAPPER.get() {
        verify_private_wrapper(path, hash)?;
        return Ok(path.clone());
    }

    let mut identity = Sha256::new();
    const WRAPPER_SOURCE: &str = include_str!("../rustc_wrapper_bin.rs");
    identity.update(WRAPPER_SOURCE.as_bytes());
    hash_file(&mut identity, rustc)?;
    identity.update(rustc_version.as_bytes());
    let identity = format!("{:x}", identity.finalize());

    let cache_dir = private_wrapper_cache_dir()?;
    let rustc_wrapper = cache_dir.join(format!("zkdtvm-rustc-wrapper-{identity}"));
    if rustc_wrapper.exists() {
        let digest: [u8; 32] = sha256(&rustc_wrapper)?.into();
        verify_private_wrapper(&rustc_wrapper, &digest)?;
        RUSTC_WRAPPER
            .set((rustc_wrapper.clone(), digest))
            .map_err(|_| anyhow::anyhow!("rustc wrapper identity was initialized concurrently"))?;
        return Ok(rustc_wrapper);
    }

    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let staging_dir =
        cache_dir.join(format!(".staging-{}-{unique}-{}", std::process::id(), &identity[..16]));
    create_private_wrapper_dir(&staging_dir)?;
    let _cleanup = TempDirGuard(staging_dir.clone());
    let wrapper_source = staging_dir.join("zkdtvm-rustc-wrapper.rs");
    fs::write(&wrapper_source, WRAPPER_SOURCE)?;
    let temporary = staging_dir.join("zkdtvm-rustc-wrapper.tmp");
    let status = Command::new(rustc)
        .arg(&wrapper_source)
        .arg("--edition=2021")
        .args(["--crate-name", "zkdtvm_rustc_wrapper", "-O"])
        .args(["-C", "debuginfo=0", "-C", "strip=symbols"])
        .arg("--remap-path-prefix")
        .arg(format!("{}=/dtvm/zkdtvm-build", staging_dir.display()))
        // Panicking std/core helpers retain source locations even with debuginfo disabled. Remap
        // the pinned sysroot too, otherwise identical toolchains installed below different
        // RUSTUP_HOME paths produce different wrapper binaries and build-manifest identities.
        .arg("--remap-path-prefix")
        .arg(format!("{}=/dtvm/rust-toolchain", rustc_sysroot.display()))
        .arg("-o")
        .arg(&temporary)
        .stdout(std::io::stderr())
        .status()
        .context("failed to compile deterministic rustc wrapper")?;
    if !status.success() {
        anyhow::bail!("failed to compile deterministic rustc wrapper");
    }
    fs::set_permissions(&temporary, fs::Permissions::from_mode(0o700))?;
    fs::rename(&temporary, &rustc_wrapper)?;
    let digest: [u8; 32] = sha256(&rustc_wrapper)?.into();
    verify_private_wrapper(&rustc_wrapper, &digest)?;
    RUSTC_WRAPPER
        .set((rustc_wrapper.clone(), digest))
        .map_err(|_| anyhow::anyhow!("rustc wrapper identity was initialized concurrently"))?;
    Ok(rustc_wrapper)
}

pub(crate) fn resolve_toolchain_paths(rust: PinnedRust) -> Result<ToolchainPaths> {
    ensure_build_components(true)?;
    let PinnedRust { cargo, rustc } = rust;
    let mut sysroot_command = Command::new(&rustc);
    sysroot_command.args(["--print", "sysroot"]);
    let sysroot = PathBuf::from(command_output(sysroot_command, "pinned rustc --print sysroot")?);
    let mut verbose_command = Command::new(&rustc);
    verbose_command.arg("-vV");
    let verbose_version = command_output(verbose_command, "pinned rustc -vV")?;
    let host = verbose_version
        .lines()
        .find_map(|line| line.strip_prefix("host: "))
        .context("pinned rustc -vV did not report a host triple")?;
    let llvm_ar = sysroot.join("lib/rustlib").join(host).join("bin/llvm-ar");
    if !llvm_ar.is_file() {
        anyhow::bail!("llvm-ar was not installed at {}", llvm_ar.display());
    }
    let rustc_wrapper = build_private_rustc_wrapper(&rustc, &verbose_version, &sysroot)?;
    Ok(ToolchainPaths {
        cargo,
        rustc,
        clang: resolve_guest_clang()?,
        llvm_ar,
        rustc_wrapper,
        sysroot,
        rustc_verbose: verbose_version,
    })
}

pub(crate) fn setup(check: bool) -> Result<()> {
    if check {
        pinned_rust_paths()?;
        ensure_build_components(false)?;
        resolve_guest_clang()?;
    } else {
        resolve_toolchain_paths(resolve_pinned_rust()?)?;
    }
    Ok(())
}

pub(crate) fn pinned_metadata(
    manifest_path: impl AsRef<Path>,
    args: &BuildArgs,
) -> Result<(cargo_metadata::Metadata, PinnedRust)> {
    let rust = resolve_pinned_rust()?;
    let mut command = cargo_metadata::MetadataCommand::new();
    command
        .cargo_path(&rust.cargo)
        .env("RUSTC", &rust.rustc)
        .env("RUSTUP_TOOLCHAIN", super::TOOLCHAIN_NAME);
    Ok((locked_metadata(command, manifest_path.as_ref(), args)?, rust))
}

fn locked_metadata(
    mut command: cargo_metadata::MetadataCommand,
    manifest_path: &Path,
    args: &BuildArgs,
) -> Result<cargo_metadata::Metadata> {
    command.manifest_path(manifest_path);
    if let Some(directory) = &args.workspace_target_directory {
        command.env("CARGO_TARGET_DIR", directory);
    }
    command.other_options(vec!["--locked".to_string()]);
    if !args.features.is_empty() {
        command.features(cargo_metadata::CargoOpt::SomeFeatures(args.features.clone()));
    }
    if args.no_default_features {
        command.features(cargo_metadata::CargoOpt::NoDefaultFeatures);
    }
    let output = command
        .cargo_command()
        .env_remove("RUSTC_WRAPPER")
        .env_remove("RUSTC_WORKSPACE_WRAPPER")
        .output()?;
    if !output.status.success() {
        return Err(cargo_metadata::Error::CargoMetadata {
            stderr: String::from_utf8(output.stderr)?,
        }
        .into());
    }
    let json = std::str::from_utf8(&output.stdout)?
        .lines()
        .find(|line| line.starts_with('{'))
        .context("guest cargo metadata did not return JSON")?;
    Ok(cargo_metadata::MetadataCommand::parse(json)?)
}

pub(crate) struct GuestCompilation<'a> {
    pub rustflags: String,
    pub packages: HashSet<&'a PackageId>,
    pub reachable: HashSet<&'a PackageId>,
}

pub(crate) fn guest_compilation<'a>(
    args: &BuildArgs,
    metadata: &'a cargo_metadata::Metadata,
    sysroot: &Path,
) -> Result<GuestCompilation<'a>> {
    let home = dirs::home_dir();
    let cargo_home = env::var_os("CARGO_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| home.as_ref().map(|path| path.join(".cargo")));
    let rustup_home = env::var_os("RUSTUP_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| home.as_ref().map(|path| path.join(".rustup")));
    guest_compilation_with_homes(args, metadata, sysroot, cargo_home, rustup_home)
}

fn canonicalize_best_effort(path: &Path) -> PathBuf {
    if let Ok(canonical) = path.canonicalize() {
        return canonical;
    }
    let mut tail = Vec::new();
    let mut cursor = path;
    while let Some(name) = cursor.file_name() {
        tail.push(name.to_os_string());
        let Some(parent) = cursor.parent() else {
            return path.to_path_buf();
        };
        cursor = parent;
        if let Ok(mut canonical) = cursor.canonicalize() {
            for component in tail.into_iter().rev() {
                canonical.push(component);
            }
            return canonical;
        }
    }
    path.to_path_buf()
}

fn virtual_order(stable: &str) -> (u8, usize, &str) {
    let tier = if stable == "/dtvm/cargo-home" || stable == "/dtvm/rustup-home" {
        0
    } else if stable == "/dtvm/rust-toolchain" {
        1
    } else if stable.starts_with("/dtvm/cargo-sources/") {
        2
    } else if stable.starts_with("/dtvm/path-deps/") {
        3
    } else if stable.starts_with("/zkdtvm/workspace") {
        4
    } else if stable == "/dtvm/target" {
        5
    } else {
        6
    };
    let depth = if tier == 4 { Path::new(stable).components().count() } else { 0 };
    (tier, depth, stable)
}

fn emit_remap(
    index: usize,
    roots: &[(String, PathBuf)],
    visited: &mut [bool],
    ordered: &mut Vec<usize>,
) {
    if visited[index] {
        return;
    }
    visited[index] = true;
    for (candidate, (_, parent_root)) in roots.iter().enumerate() {
        if candidate != index && !visited[candidate] && roots[index].1.starts_with(parent_root) {
            emit_remap(candidate, roots, visited, ordered);
        }
    }
    ordered.push(index);
}

fn guest_compilation_with_homes<'a>(
    args: &BuildArgs,
    metadata: &'a cargo_metadata::Metadata,
    sysroot: &Path,
    cargo_home: Option<PathBuf>,
    rustup_home: Option<PathBuf>,
) -> Result<GuestCompilation<'a>> {
    let mut flags = get_rust_compiler_flags(args)?;
    // Cargo metadata covers the entire workspace. Unrelated host packages must not grow
    // the guest's encoded flags past the OS environment-string limit.
    let resolve = metadata.resolve.as_ref().context("guest metadata has no dependency graph")?;
    let nodes: HashMap<_, _> = resolve.nodes.iter().map(|node| (&node.id, node)).collect();
    let packages: HashSet<_> = if args.packages.is_empty() {
        metadata.workspace_default_members.iter().collect()
    } else {
        args.packages
            .iter()
            .map(|name| {
                let mut matches = metadata.packages.iter().filter(|package| package.name == *name);
                let package =
                    matches.next().with_context(|| format!("cannot find package named {name}"))?;
                anyhow::ensure!(matches.next().is_none(), "package name {name} is ambiguous");
                Ok(&package.id)
            })
            .collect::<Result<_>>()?
    };
    let mut pending = packages.iter().copied().collect::<Vec<_>>();
    let mut reachable = HashSet::new();
    while let Some(id) = pending.pop() {
        if !reachable.insert(id) {
            continue;
        }
        let node = nodes
            .get(id)
            .copied()
            .with_context(|| format!("missing dependency graph node for {id}"))?;
        pending.extend(node.deps.iter().filter_map(|dependency| {
            dependency
                .dep_kinds
                .iter()
                .any(|kind| kind.kind != cargo_metadata::DependencyKind::Development)
                .then_some(&dependency.pkg)
        }));
    }
    // Rust metadata can retain the artifact/output directory even when every source path is
    // remapped.  Since `target_directory` follows an outer `CARGO_TARGET_DIR`, omitting this
    // mapping makes otherwise identical checkouts produce different dependency metadata and,
    // transitively, different linked ELFs.
    let workspace_root = canonicalize_best_effort(metadata.workspace_root.as_std_path());
    let target_root = canonicalize_best_effort(metadata.target_directory.as_std_path());
    let mut roots = vec![
        ("/dtvm/rust-toolchain".to_owned(), canonicalize_best_effort(sysroot)),
        ("/dtvm/target".to_owned(), target_root),
    ];
    for (path, stable) in [(cargo_home, "/dtvm/cargo-home"), (rustup_home, "/dtvm/rustup-home")] {
        if let Some(path) = path {
            roots.push((stable.to_owned(), canonicalize_best_effort(&path)));
        }
    }
    let shared_workspace = args.workspace_target_directory.is_some();
    roots.extend(metadata.packages.iter().filter_map(|package| {
        if shared_workspace {
            // The workspace and its local dependency paths stay fixed across members.
            // Registry and Git checkouts already fall under the Cargo home remap.
            if package.source.is_some() {
                return None;
            }
        } else if !reachable.contains(&package.id) {
            return None;
        }
        let root = package.manifest_path.parent()?.as_std_path().canonicalize().ok()?;
        let stable = if let Ok(relative) = root.strip_prefix(&workspace_root) {
            format!("/zkdtvm/workspace/{}", relative.display())
        } else if let Some(source) = &package.source {
            let digest = format!("{:x}", Sha256::digest(source.to_string().as_bytes()));
            format!("/dtvm/cargo-sources/{}-{}-{}", package.name, package.version, &digest[..16])
        } else {
            format!("/dtvm/path-deps/{}-{}", package.name, package.version)
        };
        Some((stable, root))
    }));
    roots.sort_by(|left, right| {
        left.1
            .cmp(&right.1)
            .then_with(|| Reverse(virtual_order(&left.0)).cmp(&Reverse(virtual_order(&right.0))))
    });
    roots.dedup_by(|left, right| left.1 == right.1);
    roots.sort_by(|left, right| virtual_order(&left.0).cmp(&virtual_order(&right.0)));
    let mut visited = vec![false; roots.len()];
    let mut ordered = Vec::with_capacity(roots.len());
    for index in 0..roots.len() {
        emit_remap(index, &roots, &mut visited, &mut ordered);
    }
    for index in ordered {
        let (stable, root) = &roots[index];
        flags.push('\x1f');
        flags.push_str("--remap-path-prefix");
        flags.push('\x1f');
        flags.push_str(&format!("{}={stable}", root.display()));
    }
    Ok(GuestCompilation { rustflags: flags, packages, reachable })
}

/// Workspace metadata merges features across members. Ask the pinned Cargo for the
/// target units of this exact build, excluding build dependencies compiled for the host.
pub(crate) fn uses_memory_precompiles(
    mut command: Command,
    metadata: &cargo_metadata::Metadata,
) -> Result<bool> {
    #[derive(serde::Deserialize)]
    struct UnitGraph {
        units: Vec<Unit>,
    }
    #[derive(serde::Deserialize)]
    struct Unit {
        pkg_id: PackageId,
        platform: Option<String>,
        features: Vec<String>,
    }

    command.args(["-Zunstable-options", "--unit-graph"]);
    let graph: UnitGraph =
        serde_json::from_str(&command_output(command, "cargo build --unit-graph")?)
            .context("invalid guest build unit graph")?;
    Ok(graph.units.iter().any(|unit| {
        unit.platform.is_some()
            && unit.features.iter().any(|feature| feature == "memory-precompiles")
            && metadata.packages.iter().any(|p| p.id == unit.pkg_id && p.name == "zkdtvm-guest")
    }))
}

/// Get the command to build the program locally.
pub(crate) fn create_local_command(
    program_dir: &Utf8PathBuf,
    program_metadata: &cargo_metadata::Metadata,
    tools: &ToolchainPaths,
    rustflags: &str,
    cargo_args: &[String],
) -> Result<Command> {
    let mut command = Command::new(&tools.cargo);
    let canonicalized_program_dir = program_dir
        .canonicalize()
        .with_context(|| format!("failed to canonicalize program directory {program_dir}"))?;

    // Remove host wrappers, linkers, compiler flags and Cargo config environment before setting
    // the complete guest toolchain. This keeps production builds independent of the caller shell.
    for (name, _) in env::vars_os() {
        let key = name.to_string_lossy();
        if key == "RUSTFLAGS"
            || key == "CARGO_ENCODED_RUSTFLAGS"
            || key == "RUSTC_WRAPPER"
            || key == "RUSTC_WORKSPACE_WRAPPER"
            || key.starts_with("CARGO_BUILD_")
            || key.starts_with("CARGO_TARGET_")
            || key.starts_with("CC_")
            || key.starts_with("AR_")
            || key.starts_with("CFLAGS_")
            || key.starts_with("CXX_")
            || key.starts_with("CXXFLAGS_")
        {
            command.env_remove(name);
        }
    }

    // Guest builds resolve one supported Clang input, including Rust-only builds.
    // C dependencies use it with the pinned Rust llvm-tools archiver.
    command
        .env(format!("CC_{TARGET_ENV_SUFFIX}"), &tools.clang.path)
        .env(format!("AR_{TARGET_ENV_SUFFIX}"), &tools.llvm_ar)
        .env(format!("CFLAGS_{TARGET_ENV_SUFFIX}"), TARGET_CFLAGS);

    command
        .current_dir(canonicalized_program_dir)
        .env("CARGO_ENCODED_RUSTFLAGS", rustflags)
        .env_remove("CARGO_INCREMENTAL")
        .env_remove("RUSTC")
        .env("RUSTC", &tools.rustc)
        .env("RUSTC_WRAPPER", &tools.rustc_wrapper)
        .env("RUSTUP_TOOLCHAIN", super::TOOLCHAIN_NAME)
        .env(
            "CARGO_TARGET_DIR",
            program_metadata
                .target_directory
                .join(HELPER_TARGET_SUBDIR)
                .join(&tools.clang.cache_key),
        )
        .args(cargo_args);

    env::vars_os()
        .map(|value| value.0)
        .filter(|name| {
            let key = name.to_string_lossy();
            key.starts_with("CARGO_FEATURE_")
                || key.starts_with("CARGO_CFG_")
                || key.starts_with("CARGO_PROFILE_")
        })
        .fold(&mut command, Command::env_remove);
    Ok(command)
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        os::unix::fs::symlink,
        path::Path,
        time::{SystemTime, UNIX_EPOCH},
    };

    use super::{guest_compilation_with_homes, locked_metadata, TempDirGuard};

    fn redact_remaps(flags: &str) -> Vec<String> {
        let mut sanitized = Vec::new();
        let mut redact_next = false;
        for flag in flags.split('\x1f') {
            if redact_next {
                redact_next = false;
                if let Some((_, destination)) = flag.split_once('=') {
                    sanitized.push(format!("<redacted>={destination}"));
                } else {
                    sanitized.push(flag.to_owned());
                }
                continue;
            }
            if flag == "--remap-path-prefix" {
                redact_next = true;
            }
            sanitized.push(flag.to_owned());
        }
        sanitized
    }

    #[test]
    fn clang_search_skips_non_executable_files() {
        let root = tempfile::tempdir().unwrap();
        let tools = root.path().join("tools");
        fs::create_dir(&tools).unwrap();
        fs::write(root.path().join("clang"), "").unwrap();
        symlink("/bin/sh", tools.join("clang")).unwrap();
        let path = std::env::join_paths([root.path(), &tools]).unwrap();
        assert_eq!(super::path_binary("clang", &path).unwrap(), tools.join("clang"));
    }

    #[test]
    fn preseeded_wrapper_directory_is_rejected() {
        let unique = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("zkdtvm-build-preseeded-wrapper-{unique}"));
        fs::create_dir(&root).unwrap();
        fs::write(root.join("zkdtvm-rustc-wrapper"), "malicious preseed").unwrap();
        assert!(super::create_private_wrapper_dir(&root).is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn guest_remaps_follow_selected_dependency_closure_in_wide_workspace() {
        let unique = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("zkdtvm-build-wide-remaps-{unique}"));
        fs::create_dir(&root).unwrap();
        fs::write(
            root.join("Cargo.toml"),
            "[workspace]\nresolver='2'\n\
             members=['guest','shared','leaf','build-helper','dev-only','unused/*']\n\
             default-members=['guest']\n\
             [patch.crates-io]\nleaf={path='leaf'}\n",
        )
        .unwrap();
        let package = |directory: &str, name: &str, dependencies: &str| {
            let directory = root.join(directory);
            fs::create_dir_all(directory.join("src")).unwrap();
            fs::write(
                directory.join("Cargo.toml"),
                format!(
                    "[package]\nname='{name}'\nversion='0.1.0'\nedition='2021'\n{dependencies}"
                ),
            )
            .unwrap();
            fs::write(directory.join("src/lib.rs"), "").unwrap();
        };
        package(
            "guest",
            "guest",
            "build='tools/prepare.rs'\n[dependencies]\nrenamed={package='shared',path='../shared'}\n\
             [build-dependencies]\nbuild-helper={path='../build-helper'}\n\
             [dev-dependencies]\ndev-only={path='../dev-only'}\n",
        );
        fs::create_dir(root.join("guest/tools")).unwrap();
        fs::write(root.join("guest/tools/prepare.rs"), "fn main() {}\n").unwrap();
        package("shared", "shared", "[dependencies]\nleaf='=0.1.0'\n");
        for name in ["leaf", "build-helper", "dev-only"] {
            package(name, name, "");
        }
        for index in 0..512 {
            let directory = format!("unused/{}-{index}", "unrelated-host-package-path-".repeat(4));
            package(&directory, &format!("unused-{index}"), "");
        }
        let metadata = cargo_metadata::MetadataCommand::new()
            .manifest_path(root.join("Cargo.toml"))
            .other_options(vec!["--offline".to_owned()])
            .exec()
            .unwrap();
        let args = crate::BuildArgs { packages: vec!["guest".to_owned()], ..Default::default() };
        let sysroot = root.join("sysroot");
        let compilation = super::guest_compilation(&args, &metadata, &sysroot).unwrap();
        let flags = compilation.rustflags;
        let watched = crate::build::guest_inputs(&metadata, &compilation.reachable);
        for name in ["guest", "shared", "leaf", "build-helper"] {
            assert!(watched.contains(&metadata.workspace_root.join(name).join("Cargo.toml")));
        }
        let unused = metadata.workspace_root.join("unused");
        assert!(!watched.iter().any(|path| path.starts_with(&unused)));
        assert!(watched.contains(&metadata.workspace_root.join("Cargo.toml")));
        assert!(watched.contains(&metadata.workspace_root.join("Cargo.lock")));
        assert!(watched.contains(&metadata.workspace_root.join("leaf/src")));
        assert!(watched.contains(&metadata.workspace_root.join("guest/tools/prepare.rs")));
        assert!(!watched.contains(&metadata.workspace_root.join("dev-only/Cargo.toml")));
        assert!(flags.len() < 128 * 1024);
        for name in ["guest", "shared", "leaf", "build-helper"] {
            let mapping = format!(
                "{}=/zkdtvm/workspace/{name}",
                root.join(name).canonicalize().unwrap().display()
            );
            assert!(flags.split('\x1f').any(|flag| flag == mapping), "missing {mapping}");
        }
        assert!(!flags.contains("/zkdtvm/workspace/dev-only"));
        assert!(!flags.contains("/zkdtvm/workspace/unused/"));
        assert!(flags.contains("=/dtvm/target"));
        assert!(flags.contains("=/dtvm/rust-toolchain"));
        let defaults =
            super::guest_compilation(&Default::default(), &metadata, &sysroot).unwrap().rustflags;
        assert_eq!(flags, defaults);
        let all = crate::BuildArgs {
            packages: metadata.packages.iter().map(|package| package.name.clone()).collect(),
            ..Default::default()
        };
        let wide_flags = super::guest_compilation(&all, &metadata, &sysroot).unwrap().rustflags;
        assert!(
            wide_flags.len() > 128 * 1024,
            "fixture must reproduce the full-workspace flag overflow"
        );

        // Cargo's default selection follows --manifest-path when invoked on a member,
        // even if the workspace root declares a different default-members list.
        let member_metadata = cargo_metadata::MetadataCommand::new()
            .manifest_path(root.join("shared/Cargo.toml"))
            .other_options(vec!["--offline".to_owned()])
            .exec()
            .unwrap();
        let member_flags =
            super::guest_compilation(&Default::default(), &member_metadata, &sysroot)
                .unwrap()
                .rustflags;
        assert!(member_flags.contains("=/zkdtvm/workspace/shared"));
        assert!(member_flags.contains("=/zkdtvm/workspace/leaf"));
        assert!(!member_flags.contains("=/zkdtvm/workspace/guest"));
        assert!(!member_flags.contains("=/zkdtvm/workspace/build-helper"));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn locked_metadata_rejects_manifest_lock_mismatch_without_rewriting_lock() {
        let unique = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("zkdtvm-build-locked-{unique}"));
        let _cleanup = TempDirGuard(root.clone());
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(
            root.join("Cargo.toml"),
            "[package]\nname='locked-negative'\nversion='0.0.0'\nedition='2021'\n\
             [dependencies]\nlocal={path='local'}\n",
        )
        .unwrap();
        fs::write(root.join("src/lib.rs"), "pub fn value() -> u8 { 1 }\n").unwrap();
        fs::create_dir_all(root.join("local/src")).unwrap();
        fs::write(root.join("local/src/lib.rs"), "").unwrap();
        fs::write(
            root.join("local/Cargo.toml"),
            "[package]\nname='local'\nversion='0.0.0'\nedition='2021'\n",
        )
        .unwrap();
        let lock = root.join("Cargo.lock");
        fs::write(&lock, "version = 3\n").unwrap();
        let before = fs::read(&lock).unwrap();

        let Err(err) = locked_metadata(
            cargo_metadata::MetadataCommand::new(),
            &root.join("Cargo.toml"),
            &Default::default(),
        ) else {
            panic!("stale Cargo.lock must be rejected under --locked");
        };
        let Some(cargo_metadata::Error::CargoMetadata { stderr }) =
            err.downcast_ref::<cargo_metadata::Error>()
        else {
            panic!("expected cargo_metadata::Error::CargoMetadata, got: {err:#}");
        };
        assert!(
            stderr.contains("--locked")
                && stderr.contains("lock file")
                && stderr.contains("update"),
            "unexpected cargo metadata --locked stderr: {stderr}"
        );
        assert_eq!(fs::read(&lock).unwrap(), before);
    }

    #[test]
    fn remapped_rustflags_order_is_depth_and_symlink_invariant_with_parent_before_child() {
        let unique = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("zkdtvm-build-remap-order-{unique}"));
        let _cleanup = TempDirGuard(root.clone());

        let cargo_home = root.join("cargo-home");
        let rustup_home = root.join("rustup-home");
        let sysroot = rustup_home.join("toolchains/nightly-2026-06-30-host");
        let ext_crate = cargo_home.join("registry/src/mirror-1234/ext-crate-0.1.0");
        fs::create_dir_all(&sysroot).unwrap();
        fs::create_dir_all(ext_crate.join("src")).unwrap();
        fs::write(
            ext_crate.join("Cargo.toml"),
            "[package]\nname='ext-crate'\nversion='0.1.0'\nedition='2021'\n",
        )
        .unwrap();
        fs::write(ext_crate.join("src/lib.rs"), "").unwrap();

        let create_workspace = |ws: &Path| {
            fs::create_dir_all(ws.join("src")).unwrap();
            fs::create_dir_all(ws.join("nested/leaf/src")).unwrap();
            fs::write(
                ws.join("Cargo.toml"),
                format!(
                    "[package]\nname='guest-root'\nversion='0.1.0'\nedition='2021'\n\
                     [dependencies]\nleaf={{path='nested/leaf'}}\next-crate={{path='{}'}}\n\
                     [workspace]\nresolver='2'\nmembers=['nested/leaf']\n",
                    ext_crate.display()
                ),
            )
            .unwrap();
            fs::write(ws.join("src/lib.rs"), "").unwrap();
            fs::write(
                ws.join("nested/leaf/Cargo.toml"),
                "[package]\nname='leaf'\nversion='0.1.0'\nedition='2021'\n",
            )
            .unwrap();
            fs::write(ws.join("nested/leaf/src/lib.rs"), "").unwrap();
        };

        let shallow_ws = root.join("a/ws");
        let deep_ws = root.join("x/y/z/ws");
        let symlink_parent = root.join("link");
        let symlink_ws = symlink_parent.join("ws");
        create_workspace(&shallow_ws);
        create_workspace(&deep_ws);
        fs::create_dir_all(&symlink_parent).unwrap();
        symlink(&shallow_ws, &symlink_ws).unwrap();

        let load_metadata_with_registry_source = |ws: &Path| {
            let output = cargo_metadata::MetadataCommand::new()
                .manifest_path(ws.join("Cargo.toml"))
                .other_options(vec!["--offline".to_owned()])
                .cargo_command()
                .output()
                .unwrap();
            assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
            let json = String::from_utf8(output.stdout).unwrap();
            let ext_pos = json.find("\"name\":\"ext-crate\"").expect("ext-crate in metadata");
            let null_rel =
                json[ext_pos..].find("\"source\":null").expect("ext-crate null source field");
            let null_start = ext_pos + null_rel;
            let patched = format!(
                "{}\"source\":\"registry+https://github.com/rust-lang/crates.io-index\"{}",
                &json[..null_start],
                &json[null_start + "\"source\":null".len()..]
            );
            let metadata = cargo_metadata::MetadataCommand::parse(&patched).unwrap();
            assert!(
                metadata.packages.iter().any(|p| p.name == "ext-crate" && p.source.is_some()),
                "patched metadata must classify ext-crate as registry source"
            );
            metadata
        };

        let args =
            crate::BuildArgs { packages: vec!["guest-root".to_owned()], ..Default::default() };
        let shallow_flags = guest_compilation_with_homes(
            &args,
            &load_metadata_with_registry_source(&shallow_ws),
            &sysroot,
            Some(cargo_home.clone()),
            Some(rustup_home.clone()),
        )
        .unwrap()
        .rustflags;
        let deep_flags = guest_compilation_with_homes(
            &args,
            &load_metadata_with_registry_source(&deep_ws),
            &sysroot,
            Some(cargo_home.clone()),
            Some(rustup_home.clone()),
        )
        .unwrap()
        .rustflags;
        let symlink_flags = guest_compilation_with_homes(
            &args,
            &load_metadata_with_registry_source(&symlink_ws),
            &sysroot,
            Some(cargo_home),
            Some(rustup_home),
        )
        .unwrap()
        .rustflags;

        let shallow_redacted = redact_remaps(&shallow_flags);
        let deep_redacted = redact_remaps(&deep_flags);
        let symlink_redacted = redact_remaps(&symlink_flags);
        assert_eq!(shallow_redacted, deep_redacted);
        assert_eq!(shallow_redacted, symlink_redacted);
        assert!(
            !symlink_redacted.iter().any(|flag| flag.contains("/dtvm/path-deps/")),
            "symlinked workspace members must stay under /zkdtvm/workspace: {symlink_redacted:?}"
        );

        let pos = |needle: &str| {
            shallow_redacted
                .iter()
                .position(|flag| flag.starts_with(needle))
                .unwrap_or_else(|| panic!("missing remap {needle} in {shallow_redacted:?}"))
        };
        assert!(pos("<redacted>=/dtvm/rustup-home") < pos("<redacted>=/dtvm/rust-toolchain"));
        assert!(
            pos("<redacted>=/dtvm/cargo-home") < pos("<redacted>=/dtvm/cargo-sources/ext-crate-")
        );
        assert!(
            pos("<redacted>=/zkdtvm/workspace/") < pos("<redacted>=/zkdtvm/workspace/nested/leaf")
        );
        assert!(pos("<redacted>=/zkdtvm/workspace/") < pos("<redacted>=/dtvm/target"));
    }
}
