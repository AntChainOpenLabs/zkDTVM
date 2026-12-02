# zkdtvm-verifier

Portable `#![no_std] + alloc` verifier for zkDTVM Seal proofs. It checks a bare Seal (`DT_SEAL\0`) or a receipt (`DT_RCPT\0`) against a trusted 32-byte `SealKey`.

The crate embeds the compressed Seal AIR catalog (`seal-air.deflate`) that every `SealKey` commits to, and depends only on `whir-verify`, `protocol`, `blake3`, and `miniz_oxide`. It contains no prover, CUDA, `p3-field`, or `serde` code.

| Feature | Default | Purpose |
| --- | :---: | --- |
| `catalog` | Yes | Embedded catalog and the `Verifier` type |
| `std` | No | Caches the decoded catalog for the process lifetime |

```rust,ignore
use zkdtvm_verifier::{SealKey, Verifier};

let key: SealKey = "zkdt:<64-hex>".parse()?;
let verifier = Verifier::new()?;
let verified = verifier.verify_seal(&key, seal_bytes, Some(expected_public))?;
// `verified.mode`, `verified.output_digest`, `verified.elf_sha256`, `verified.exit_code`
```

Most applications should use the [`zkdtvm`](../../sdk/README.md) SDK, which re-exports this verifier. The same library backs the [`zkdtvm-verify`](../cli/README.md) binary and the [WebAssembly verifier](../wasm/README.md).
