//! Build RV64IM guest ELFs with the pinned compiler and Cargo lockfile.

mod build;
mod command;

#[cfg(test)]
#[allow(dead_code, clippy::print_stderr)]
mod rustc_wrapper_bin;

use build::build_program_internal;
pub use build::{execute_build_program, resolve_prebuilt_elf};
use clap::{Parser, ValueEnum};
pub use command::TOOLCHAIN_NAME;

/// Check or provision the pinned Rust toolchain and the guest C compiler.
pub fn setup(check: bool) -> anyhow::Result<()> {
    command::local::setup(check)
}

const BUILD_TARGET: &str = "riscv64im-antchain-zkvm-elf";
const TARGET_SPEC: &[u8] = include_bytes!("../targets/riscv64im-antchain-zkvm-elf.json");
const HELPER_TARGET_SUBDIR: &str = "elf-compilation";

/// Controls the warning message verbosity in the build process.
#[derive(Clone, Copy, ValueEnum, Debug, Default)]
pub enum WarningLevel {
    /// Show all warning messages (default).
    #[default]
    All,
    /// Suppress compiler warnings in the CLI and helper warnings in build scripts.
    Minimal,
}

/// Compile a zkDTVM program.
///
/// Additional arguments are useful for configuring the build process, including binary and ELF
/// names, Rust version checks, and features.
#[derive(Clone, Parser, Debug, Default)]
pub struct BuildArgs {
    #[arg(
        long,
        action,
        value_delimiter = ',',
        num_args = 1..,
        help = "Guest features, e.g. --features a,b or --features \"a b\""
    )]
    /// Guest Cargo features; each entry is forwarded as a feature selection.
    pub features: Vec<String>,
    #[arg(
        long,
        action,
        value_delimiter = ',',
        help = "Extra rustc flags, e.g. --rustflags=\"-Copt-level=2 -Cdebuginfo=0\" or --rustflags=-Copt-level=2,-Cdebuginfo=0"
    )]
    /// Additional rustc argument elements, not shell commands. Overrides of the six
    /// fixed production code-generation options are rejected by the compiler-flag policy.
    pub rustflags: Vec<String>,
    #[arg(long, action, help = "Do not activate the `default` feature")]
    /// Disables default features for the selected guest packages.
    pub no_default_features: bool,
    #[arg(long, action, help = "Ignore `rust-version` specification in packages")]
    /// Asks Cargo to ignore package rust-version requirements.
    pub ignore_rust_version: bool,
    #[arg(
        short,
        long,
        action,
        help = "Build only the specified packages",
        num_args = 1..
    )]
    /// Package names to build; an empty list selects workspace default members.
    pub packages: Vec<String>,
    #[arg(
        alias = "bin",
        long,
        action,
        help = "Build only the specified binaries",
        num_args = 1..
    )]
    /// Binary target names to build; an empty list keeps Cargo's selected binaries.
    pub binaries: Vec<String>,
    #[arg(long, action, requires = "output_directory", help = "ELF binary name")]
    /// Name used only for a copied ELF; requires output_directory and a single ELF.
    pub elf_name: Option<String>,
    #[arg(alias = "out-dir", long, action, help = "Copy the compiled ELF to this directory")]
    /// Copy ELFs and manifests here, replacing existing regular files. Use a dedicated
    /// directory outside guest packages to keep exports out of compilation inputs.
    pub output_directory: Option<String>,

    /// Target root shared by the packages of a guest-only Cargo workspace.
    /// Stable workspace-wide source remaps keep the standard library build reusable.
    #[arg(skip)]
    pub workspace_target_directory: Option<std::path::PathBuf>,

    #[arg(long, value_enum, default_value = "all", help = "Control warning message verbosity")]
    /// Verbosity of build-helper diagnostics.
    pub warning_level: WarningLevel,
}

/// Build a guest from a host build script. Tracks the workspace manifest and lock,
/// selected local packages and resolved local dependencies (including build dependencies).
/// Declare additional inputs such as embedded data or guest build-script resources explicitly.
///
/// In the host's `build.rs` main function:
///
/// ```no_run
/// println!("cargo::rerun-if-changed=guest/data");
/// zkdtvm_build::build_program("guest");
/// ```
///
/// With `ZKDTVM_PREBUILT_ELF_DIR`, track that directory and use its ELF files by
/// binary target name. The caller must authenticate these files independently.
pub fn build_program(path: &str) {
    build_program_internal(path, &BuildArgs::default())
}

/// Like [`build_program`], with explicit build options and the same input tracking rules.
pub fn build_program_with_args(path: &str, args: BuildArgs) {
    build_program_internal(path, &args)
}

/// Returns the raw ELF bytes by the zkVM program target name.
///
/// Note that this only works when using `zkdtvm_build::build_program` or
/// `zkdtvm_build::build_program_with_args` in a build script.
///
/// By default, the program target name is the same as the program crate name. However, this might
/// not be the case for non-standard project structures. For example, placing the entrypoint source
/// file at `src/bin/my_entry.rs` would result in the program target being named `my_entry`, in
/// which case the invocation should be `include_elf!("my_entry")` instead.
#[macro_export]
macro_rules! include_elf {
    ($arg:tt) => {{
        include_bytes!(env!(concat!("ZKDTVM_ELF_", $arg)))
    }};
}
