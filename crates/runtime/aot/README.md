# aot

Internal crate that integrates the `rv2x86` ahead-of-time translator for Linux x86-64. The Rust RV32 loader validates the ELF and decodes its instructions once. `rv2x86` translates the resulting versioned NormalizedProgram into x86-64 assembly. The generated shared library executes fixed-size guest windows, tracks old words and proof record counts, and returns to the host for ECALLs and short block edges. The RV32 engine owns guest memory initialization and syscall semantics.

## Build and install

Build on Linux x86-64 with CMake 3.28 or newer and a C++17 toolchain. CMake fetches fmt 9.1.0.

```sh
cmake -S crates/runtime/aot/native -B build/rv2x86 -DCMAKE_BUILD_TYPE=Release
cmake --build build/rv2x86 --parallel
cmake --install build/rv2x86
```

Place `rv2x86` and GCC on `PATH`. `WindowRunner` and the prover use `ZKDTVM_AOT_CACHE_DIR` if set, then `$XDG_CACHE_HOME/zkdtvm-aot`, then `$HOME/.cache/zkdtvm-aot`. Choose a trusted cache directory. The cache identity covers ELF contents, guest and native ABI versions, toolchain identity, linker flags, and target. Compilation publishes a shared library by atomic rename after linking succeeds.

The prover writes a private NormalizedProgram input for `rv2x86 -i program.rv32 -o program.S`. It supplies the RV32 address range used by the portable executor.

## Native ABI

The shared library exports `executor_window_entry`. Rust and C++ check the native window layout and ABI version. The host retains exclusive ownership of the registers, memory, and recording buffers throughout each call. Windows record native execution work for deterministic RV32 witness replay.
