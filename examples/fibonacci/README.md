# Fibonacci

The guest reads a `u32` and commits three little-endian `u32` values. They are the input `n`, `F(n) mod 7919`, and `F(n + 1) mod 7919`. The host checks the output for the same built ELF in each route.

Build the guest from the repository root:

```sh
(cd examples/fibonacci/program && zkdtvm build --elf-name fibonacci.elf --output-directory ../elf)
```

Run any host route. Use `--elf <PATH>` to override the default ELF.

```sh
cargo run --release --locked -p fibonacci-host --bin fibonacci-cpu -- 100
cargo run --release --locked -p fibonacci-host --features aot --bin fibonacci-aot -- 100
cargo run --release --locked -p fibonacci-host --features cuda --bin fibonacci-gpu -- 100
```

The CPU example executes the guest in the interpreter, then proves it on CPU and verifies the Seal receipt (proving on Linux x86-64 requires `rv2x86`). The AOT example runs the guest through fixed-window execution and reports guest cycles. The CUDA example saves a receipt, bare Seal, and key URI next to the path selected by `--receipt`, then reloads and verifies the receipt.

[User guide](../../docs/user-guide.md)
