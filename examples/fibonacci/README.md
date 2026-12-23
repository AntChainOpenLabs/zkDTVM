# Fibonacci

The guest reads a `u32` and commits three little-endian `u32` values. They are the input `n`, `F(n) mod 7919`, and `F(n + 1) mod 7919`. The host checks the output for the same built ELF in each route.

The guest pushes a fifth byte after decoding the four-byte frame to exercise vector growth. The `embedded` allocator copies the frame into a vector with exactly four bytes of capacity. The bump allocator rounds capacity up to eight bytes, so the same push would fit without growing the vector.

Build the guest from the repository root.

```sh
(cd examples/fibonacci/program && zkdtvm build --elf-name fibonacci.elf --output-directory ../elf)
zkdtvm execute --elf examples/fibonacci/elf/fibonacci.elf --u32 100 --public-out examples/fibonacci/elf/fib.bin
python3 examples/fibonacci/expected.py 100 | cmp - examples/fibonacci/elf/fib.bin
```

Run any host route. Use `--elf <PATH>` to override the default ELF.

```sh
cargo run --release --locked -p fibonacci-host --bin fibonacci-cpu -- 100
cargo run --release --locked -p fibonacci-host --features aot --bin fibonacci-aot -- 100
cargo run --release --locked -p fibonacci-host --features cuda --bin fibonacci-gpu -- 100
```

The CPU example runs the interpreter, proves the execution on CPU, and verifies the Seal receipt. The AOT example runs fixed-size windows on Linux x86-64 and reports the guest instruction count. On Linux x86-64, AOT execution and proving both require `rv64tox86` and GCC to build the library and BMI2 to load it.

The CUDA example writes the receipt to `--receipt` and uses the same base path with `.seal` and `.key` extensions for the bare Seal and key URI. Choose three unused paths outside the guest package. Each file is created exclusively. The host then reloads and verifies the receipt.

[User guide](../../docs/user-guide.md)
