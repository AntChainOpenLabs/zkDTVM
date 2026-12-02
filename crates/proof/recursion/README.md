# recursion

Internal crate that owns zkDTVM's recursive verification circuits and proof composition, from Hart certificates through the terminal Seal:

```text
Hart → Bridge → [Fold* → Apex] → Seal
```

- **Programs**: a fixed set of recursion programs per stage, compiled ahead of time from trusted chip geometry. `Bridge` verifies the Hart certificates of one region, `Fold` merges two child certificates, `Apex` verifies the final frontier, and `Seal` produces the terminal proof with the fixed BLAKE3 Stacked WHIR suite.
- **Statement binding**: recursion constraints authenticate the application, public output, proof configuration, and regional coverage at every stage.
- **Keys**: setup checks the compiled Seal AIRs against the static catalog embedded in `zkdtvm-verifier` and derives the 32-byte `SealKey`, which binds all four terminal mode pins and the public-output hash.
- **Output**: `SealProof` holds the bare `DT_SEAL\0` bytes checked by the standalone verifier.

Stage parameters come from `prover-core::protocol`. Orchestration and scheduling live in `prover`, and the public proving API in the `zkdtvm` SDK. See [Architecture](../../../docs/architecture.md).
