# zkdtvm-build

`zkdtvm-build` compiles zkDTVM guest programs with the pinned guest toolchain. Both `zkdtvm` and `zkdtvm-build` provide an `include_elf!` macro that reads the built guest ELF at compile time from the path in `ZKDTVM_ELF_<name>`.

```rust,no_run
use zkdtvm_build::{build_program_with_args, BuildArgs};

build_program_with_args("path/to/guest", BuildArgs::default());
```

Local path dependencies used by a guest must be visible from its workspace. Generated build caches stay out of the source tree. Build example ELFs from the source in `examples/` using the commands in each example README. Set `ZKDTVM_BUILD_CACHE_DIR` to choose the guest build cache and `ZKDTVM_GUEST_CLANG` to point at a Clang 14 executable.

For host builds using already built guest programs, set `ZKDTVM_PREBUILT_ELF_DIR` to a directory
of real ELF files named by Cargo binary target. The build helper exports their absolute paths
and tracks the directory setting and each file. It does not create placeholders or resolve the
guest dependency graph in this mode.
