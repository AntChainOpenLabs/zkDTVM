# aot

This crate integrates the `rv64tox86` ahead-of-time translator on Linux x86-64. The Rust loader validates the RV64 ELF and decodes its instructions once. The translator reads the versioned `NormalizedProgram` and emits x86-64 assembly. GCC links the assembly into a shared library. Both CPU and CUDA provers select this path on Linux x86-64. Loading the library requires BMI2 for instructions such as SHLX. A missing CPU feature fails preparation without automatic fallback. Building the translator or library, interpreting an ELF, deriving a key and verifying a Seal do not require BMI2.

The library runs guest instructions in fixed-size windows and records prior memory cell values and event counts for replay. Rust handles system calls and sparse memory accesses at or above 4 GiB. If a block exceeds the remaining step budget, Rust executes only the steps left in the window.

## Build and install

Build on Linux x86-64 with CMake 3.28 or newer and a C++17 toolchain. CMake fetches fmt 9.1.0.

```sh
cmake -S crates/runtime/aot/native -B build/aot -DCMAKE_BUILD_TYPE=Release
cmake --build build/aot --parallel
cmake --install build/aot
```

Place `rv64tox86` and `gcc` on `PATH`. On a cache miss, the prover writes `program.rv64` in a private directory and runs `rv64tox86 -i program.rv64 -o program.S -b 32:4294967296`. The bounds specify the half-open range of byte addresses accepted by native memory checks.

Set `ZKDTVM_AOT_CACHE_DIR` to an absolute path in a trusted directory. If unset, the runner and prover look for `$XDG_CACHE_HOME/zkdtvm-aot`, then `$HOME/.cache/zkdtvm-aot`. The cache key covers the ELF contents, guest and native ABI versions, toolchain identity, compiler arguments, and target. After linking succeeds, an atomic rename publishes the shared library.

## Native ABI

The shared library exports `executor_rv64_window_entry` for AOT ABI version 3. The program counter (PC) and guest registers hold 64-bit values. Before dispatch, the generated code checks that the PC is four-byte aligned and lies within the translated instruction range. Rust and C++ check the window layout. The host retains exclusive access to guest state and recording buffers during each call.
