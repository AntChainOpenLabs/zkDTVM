# zkdtvm-build

`zkdtvm-build` compiles zkDTVM guest programs with the pinned guest toolchain. Both `zkdtvm` and `zkdtvm-build` provide an `include_elf!` macro that reads the built guest ELF at compile time from the path in `ZKDTVM_ELF_<name>`.

Host binaries use stable Rust 1.94.0. `zkdtvm setup` installs upstream `nightly-2026-06-30` and the `rust-src` and `llvm-tools` components through rustup. `zkdtvm build` uses the repository's [zkVM target specification](targets/riscv64im-antchain-zkvm-elf.json) and `-Z build-std=std,panic_abort` to build the standard library and the Guest for RV64IM/LP64. This uses the upstream Rust compiler and requires no separately installed rustup target.

```rust,no_run
use zkdtvm_build::{build_program_with_args, BuildArgs};

build_program_with_args("path/to/guest", BuildArgs::default());
```

The host build script watches the workspace manifest and lock, local package manifests, existing `src/`, `bin/` and `build.rs`, and other production target entry files in the resolved local dependency graph, including build dependencies. It also watches the Clang executable and changes to `PATH` and `ZKDTVM_GUEST_CLANG`. Declare extra inputs such as included data with `cargo:rerun-if-changed` in the host script.

Keep the Cargo target and exported ELF, sidecar and application outputs outside guest packages. Files left in a package can change its build identity. Use an absolute `CARGO_TARGET_DIR` for Cargo products and `--output-directory` for deliverables. `ZKDTVM_BUILD_CACHE_DIR` selects only the private rustc wrapper cache. Native window libraries use a separate `ZKDTVM_AOT_CACHE_DIR`. Select Clang 14 with `ZKDTVM_GUEST_CLANG`.

For host builds using already built guest programs, set `ZKDTVM_PREBUILT_ELF_DIR` to a directory
of real ELF files named by Cargo binary target. The build helper exports their absolute paths
and tracks the directory setting and each file. It does not create placeholders or resolve the
guest dependency graph in this mode.
