# zkdtvm-verifier-wasm

Zero-import WebAssembly entry point for the zkDTVM Seal verifier, built on [`zkdtvm-verifier`](../seal/README.md).

Build the module with `cargo build --profile wasm-release --locked --target wasm32-unknown-unknown -p zkdtvm-verifier-wasm`.
The module uses `core` and `alloc` and keeps one verification session per instance.
Instantiate the resulting WASM module and call `seal_input(proofLength, publicLength)`.
After the reservation, write the trusted 32-byte Seal key, bare Seal or receipt, and optional
public output contiguously at the returned address in `memory`. Zero means reservation failed.

Call `seal_verify(1)` to check supplied public bytes, including an empty output. Pass
`seal_verify(0)` when supplying no external public bytes. Receipt verification always
authenticates the embedded public output. Verification returns 1 for acceptance and 0 for
rejection. On acceptance, `seal_result()` points to a 70-byte record containing the mode,
output-hash tag, little-endian exit code, output digest, and ELF SHA-256. The next reservation or
verification invalidates that record.

| `seal_last_error()` | Meaning |
| --- | --- |
| 0 | Success |
| 1 | Invalid input or allocation failure |
| 2 | Seal key mismatch |
| 3 | Public output mismatch |
| 4 | Invalid receipt |
| 5 | Invalid AIR catalog |
| 6 | Invalid proof |
| 7 | Nonzero guest exit code |
