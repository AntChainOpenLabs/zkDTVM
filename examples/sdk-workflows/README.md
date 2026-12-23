# SDK workflows

The CUDA example takes an ELF and one raw input frame. It writes a `.receipt`, a bare `.seal`, and a `.key` containing the key URI, then reloads and authenticates the receipt.

```sh
cargo run --release --locked -p sdk-workflows --features cuda --bin local_gpu -- ELF INPUT proof.receipt
```

Choose three unused paths outside the guest package. Each file is created exclusively. `local_gpu` authenticates the receipt for the chosen ELF. The caller must independently check the business result for that input.

Derive the trusted key from the intended ELF with `zkdtvm key --elf ELF --uri > guest.key`. Use it to verify the saved receipt or the bare Seal. Pass the expected public file to the standalone verifier to check its digest.

```sh
cargo run --release --locked -p sdk-workflows --bin verify_receipt -- guest.key RECEIPT
cargo run --release --locked -p zkdtvm-verify -- guest.key SEAL PUBLIC
```

[User guide](../../docs/user-guide.md)
