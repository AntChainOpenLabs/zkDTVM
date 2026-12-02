use std::{
    collections::{HashMap, HashSet},
    env, fs,
    os::unix::fs::{MetadataExt, PermissionsExt},
    path::{Path, PathBuf},
    process::Command,
    sync::{Mutex, OnceLock},
};

use anyhow::{Context, Result};
use cargo_metadata::camino::Utf8PathBuf;
use sha2::{Digest, Sha256};

use crate::{BuildArgs, WarningLevel, HELPER_TARGET_SUBDIR};

use super::utils::{command_output, get_rust_compiler_flags};

const TARGET_ENV_SUFFIX: &str = "riscv32im_risc0_zkvm_elf";
const TARGET_CFLAGS: &str =
    "--target=riscv32-unknown-none-elf -march=rv32im -mabi=ilp32 -D__ILP32__";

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
        command.args(&missing);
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

fn path_binary(name: &str, path: &std::ffi::OsStr) -> Result<PathBuf> {
    env::split_paths(path)
        .map(|dir| dir.join(name))
        .find(|candidate| candidate.is_file())
        .with_context(|| format!("required tool {name} was not found in PATH"))?
        .canonicalize()
        .with_context(|| format!("resolve tool {name} from PATH"))
}

pub(crate) fn resolve_guest_clang() -> Result<GuestClang> {
    let clang = if let Some(path) = env::var_os("ZKDTVM_GUEST_CLANG").filter(|v| !v.is_empty()) {
        PathBuf::from(path).canonicalize().context("resolve ZKDTVM_GUEST_CLANG")?
    } else {
        path_binary("clang", &env::var_os("PATH").context("PATH is not set")?)?
    };
    let mut command = Command::new(&clang);
    command.arg("--version");
    let version = command_output(command, "guest clang --version")?;
    let major = version.split("clang version ").nth(1).and_then(|v| v.split('.').next());
    anyhow::ensure!(major == Some("14"), "guest builds require Clang 14, got {version:?}");
    let sha256 = format!("{:x}", Sha256::digest(fs::read(&clang)?));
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
    let actual = Sha256::digest(fs::read(path)?);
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
    identity.update(fs::read(rustc)?);
    identity.update(rustc_version.as_bytes());
    let identity = format!("{:x}", identity.finalize());

    let cache_dir = private_wrapper_cache_dir()?;
    let rustc_wrapper = cache_dir.join(format!("zkdtvm-rustc-wrapper-{identity}"));
    if rustc_wrapper.exists() {
        let digest: [u8; 32] = Sha256::digest(fs::read(&rustc_wrapper)?).into();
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
        .status()
        .context("failed to compile deterministic rustc wrapper")?;
    if !status.success() {
        anyhow::bail!("failed to compile deterministic rustc wrapper");
    }
    fs::set_permissions(&temporary, fs::Permissions::from_mode(0o700))?;
    fs::rename(&temporary, &rustc_wrapper)?;
    let digest: [u8; 32] = Sha256::digest(fs::read(&rustc_wrapper)?).into();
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
        .manifest_path(manifest_path.as_ref())
        .env("RUSTC", &rust.rustc)
        .env("RUSTUP_TOOLCHAIN", super::TOOLCHAIN_NAME);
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
    Ok((cargo_metadata::MetadataCommand::parse(json)?, rust))
}

pub(crate) fn remapped_rustflags(
    args: &BuildArgs,
    metadata: &cargo_metadata::Metadata,
    sysroot: &Path,
) -> Result<String> {
    let mut flags = get_rust_compiler_flags(args)?;
    // Cargo metadata covers the entire workspace. Unrelated host packages must not grow
    // the guest's encoded flags past the OS environment-string limit.
    let resolve = metadata.resolve.as_ref().context("guest metadata has no dependency graph")?;
    let nodes: HashMap<_, _> = resolve.nodes.iter().map(|node| (&node.id, node)).collect();
    let mut pending = if args.packages.is_empty() {
        metadata.workspace_default_members.iter().collect::<Vec<_>>()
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
            .collect::<Result<Vec<_>>>()?
    };
    let mut selected = HashSet::new();
    while let Some(id) = pending.pop() {
        if !selected.insert(id) {
            continue;
        }
        let node =
            nodes.get(id).with_context(|| format!("missing dependency graph node for {id}"))?;
        pending.extend(node.deps.iter().filter_map(|dependency| {
            dependency
                .dep_kinds
                .iter()
                .any(|kind| kind.kind != cargo_metadata::DependencyKind::Development)
                .then_some(&dependency.pkg)
        }));
    }
    if metadata.packages.iter().any(|package| {
        package.name == "zkdtvm-guest"
            && selected.contains(&package.id)
            && nodes[&package.id].features.iter().any(|feature| feature == "memory-precompiles")
    }) {
        // The guest target links through rust-lld directly.
        for symbol in ["memcpy", "memmove", "memset"] {
            flags.push_str(&format!("\x1f-C\x1flink-arg=--wrap={symbol}"));
        }
    }
    // Rust metadata can retain the artifact/output directory even when every source path is
    // remapped.  Since `target_directory` follows an outer `CARGO_TARGET_DIR`, omitting this
    // mapping makes otherwise identical checkouts produce different dependency metadata and,
    // transitively, different linked ELFs.
    let target_root = metadata.target_directory.as_std_path();
    flags.push('\x1f');
    flags.push_str("--remap-path-prefix");
    flags.push('\x1f');
    flags.push_str(&format!("{}=/dtvm/target", target_root.display()));
    let mut roots = vec![("/dtvm/rust-toolchain".to_owned(), sysroot.to_path_buf())];
    let home = dirs::home_dir();
    let cargo_home = env::var_os("CARGO_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| home.as_ref().map(|path| path.join(".cargo")));
    let rustup_home = env::var_os("RUSTUP_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| home.as_ref().map(|path| path.join(".rustup")));
    for (path, stable) in [(cargo_home, "/dtvm/cargo-home"), (rustup_home, "/dtvm/rustup-home")] {
        if let Some(path) = path {
            roots.push((stable.to_owned(), path));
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
        } else if !selected.contains(&package.id) {
            return None;
        }
        let root = package.manifest_path.parent()?.as_std_path().canonicalize().ok()?;
        let stable = if let Ok(relative) = root.strip_prefix(metadata.workspace_root.as_std_path())
        {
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
        right.1.components().count().cmp(&left.1.components().count()).then(left.0.cmp(&right.0))
    });
    roots.dedup_by(|left, right| left.1 == right.1);
    for (stable, root) in roots {
        flags.push('\x1f');
        flags.push_str("--remap-path-prefix");
        flags.push('\x1f');
        flags.push_str(&format!("{}={stable}", root.display()));
    }
    Ok(flags)
}

/// Get the command to build the program locally.
#[allow(clippy::print_stdout)] // Cargo reads the build-script directive from stdout.
pub(crate) fn create_local_command(
    args: &BuildArgs,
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

    let version = tools.rustc_verbose.lines().next().unwrap_or_default();
    if matches!(args.warning_level, WarningLevel::All) && std::env::var_os("OUT_DIR").is_some() {
        println!("cargo:warning=rustc +{} --version: {}", super::TOOLCHAIN_NAME, version);
    }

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
        time::{SystemTime, UNIX_EPOCH},
    };

    use super::pinned_metadata;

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
             default-members=['guest']\n",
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
            "[dependencies]\nrenamed={package='shared',path='../shared'}\n\
             [build-dependencies]\nbuild-helper={path='../build-helper'}\n\
             [dev-dependencies]\ndev-only={path='../dev-only'}\n",
        );
        fs::write(root.join("guest/build.rs"), "fn main() {}\n").unwrap();
        package("shared", "shared", "[dependencies]\nleaf={path='../leaf'}\n");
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
        let flags = super::remapped_rustflags(&args, &metadata, &root.join("sysroot")).unwrap();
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
            super::remapped_rustflags(&Default::default(), &metadata, &root.join("sysroot"))
                .unwrap();
        assert_eq!(flags, defaults);
        let all = crate::BuildArgs {
            packages: metadata.packages.iter().map(|package| package.name.clone()).collect(),
            ..Default::default()
        };
        let wide_flags = super::remapped_rustflags(&all, &metadata, &root.join("sysroot")).unwrap();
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
            super::remapped_rustflags(&Default::default(), &member_metadata, &root.join("sysroot"))
                .unwrap();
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
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(
            root.join("Cargo.toml"),
            "[package]\nname='locked-negative'\nversion='0.0.0'\nedition='2021'\n\
             [dependencies]\nserde='1'\n",
        )
        .unwrap();
        fs::write(root.join("src/lib.rs"), "pub fn value() -> u8 { 1 }\n").unwrap();
        let lock = root.join("Cargo.lock");
        fs::write(&lock, "version = 3\n").unwrap();
        let before = fs::read(&lock).unwrap();

        let result = pinned_metadata(root.join("Cargo.toml"), &Default::default());
        assert!(result.is_err());
        assert_eq!(fs::read(&lock).unwrap(), before);

        fs::remove_dir_all(root).unwrap();
    }
}
