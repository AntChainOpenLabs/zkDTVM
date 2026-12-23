# Architecture

> [!NOTE]
> This document covers the RV64IM architecture in this checkout. For the RV32IM design, see the [v1.0.0-alpha architecture](https://github.com/AntChainOpenLabs/zkDTVM/blob/v1.0.0-alpha/docs/architecture.md). The [Security Analysis](security.md) describes the current protocol parameters and soundness model.

## 1. End-to-End Proving Pipeline

```mermaid
flowchart LR
    ELF["RV64IM ELF + Input"] --> CAP["Sequential Capture<br/>rv64tox86 AOT (Linux x86-64) or<br/>Portable RV64 Stepper"]
    CAP --> REP["Parallel Window Replay<br/>CPU · Twist · 128-Bucket RAM · ALU · Precompiles"]
    REP --> HART["Hart Stage<br/>(Native Chips · Compact WHIR)"]
    HART --> BRIDGE["Bridge Stage<br/>(Compact WHIR)"]
    BRIDGE -->|"Direct (fits single-region Seal budget)"| SEAL["Terminal Seal<br/>(Stacked WHIR + LogUp-GKR)<br/>Bare .seal ≤ 300,000 B"]
    BRIDGE -->|"Single / Pair / Multi (multi-region frontier)"| FOLD["Fold* → Apex<br/>(Compact WHIR)"]
    FOLD --> SEAL
    SEAL --> VER["Standalone Verifiers<br/>32-byte SealKey + Baked Catalog<br/>no_std Rust · Native CLI · WASM"]
```

zkDTVM captures compact execution windows sequentially, replays them in parallel into per-chip-family pools, and emits typed **units** and shared-opening **cohorts** as each chip family reaches its physical height capacity. Recursion then aggregates these units and closes into a single terminal proof.

**Bridge** is the boundary between the two halves of the pipeline. Hart proofs live in the RISC-V world: each follows the column layout, lookups, and opening schedule of a particular execution chip. Bridge verifies them inside fixed recursion circuits and re-expresses their results as uniform regional certificates with compact summaries (lookup poles, byte-scope usage, memory and time continuity). From that point on, Fold, Apex, and Seal handle only recursion-native certificates and never see RISC-V chip details.

All stages work over the KoalaBear base field ($p = 2^{31} - 2^{24} + 1$) with challenges drawn from the degree-5 extension $\mathbb{F}_{p^5}$. From `Hart` through `Seal`, PCS commitments, Fiat–Shamir transcripts, grinding, and their recursive verification use BLAKE3-256 without Poseidon. Guest hashing includes Keccak-256 and SHA-256 precompiles. `syscall_blake2b_rounds` exposes BLAKE2F compression, leaving message processing to the guest. The application key binds the selected public-output digest, `OutputHash::Sha256` by default or `OutputHash::Blake3`.

---

## 2. Stages at a Glance

| Stage | What it proves | Commitment scheme | Output |
| --- | --- | --- | --- |
| **Hart** | Native execution chips (CPU, registers, RAM, ALU, hashes, precompiles, `TailBundle`) for one unit or cohort | Compact WHIR, 8-column leaf groups (32-column for `TailBundle`) | Hart certificates |
| **Bridge** | Crosses from the RISC-V world into the recursion world: verifies the Hart certificates of one region and summarizes lookup poles, byte-scope usage, and memory/time continuity | Compact WHIR, 32-column leaf groups | Regional certificate |
| **Fold** | Verifies and merges two child certificates in a binary tree | Compact WHIR, 32-column leaf groups | Fold certificate |
| **Apex** | Verifies the final frontier of one to four Regional or Fold certificates | Compact WHIR, 32-column leaf groups | Apex certificate |
| **Seal** | Verifies the Bridge certificate (`Direct`) or the Apex certificate (`Single` / `Pair` / `Multi`) | Stacked WHIR + LogUp-GKR | Bare `.seal` proof |

---

## 3. Execution, Memory, and Native AIRs (`Hart`)

- **ELF decoding and window replay**. `rv64::Image` validates and decodes the ELF once. The portable RV64 stepper and the Linux x86-64 AOT runner capture bounded execution windows. Each window records its start and end states, event counts, previous RAM values, and syscall data. Workers replay the windows concurrently to populate the CPU, Twist, RAM, ALU, and precompile pools.
- **CPU layouts and chip inventory**. Hart has **59 logical profiles** and **60 physical profiles** including `TailBundle`. Dense power-of-two runs use the 80-column `CpuFull` projection with a derived clock. The 104-column `Cpu` layout carries explicit lifecycle fields for padding and multi-row instructions. Both use the same decoder and instruction equations. The execution report counts ADDI, LUI and basic FENCE under ADD.
- **Heterogeneous memory checking (Twist registers, 128-bucket RAM, read-only ROM)**: Rather than forcing every memory tier through one uniform protocol, zkDTVM matches each memory class to its address-space size, access rate, and mutability:
  - *Architectural registers*. Twist authenticates 32 registers. Its logical layout has 41 columns, comprising three 12-column read ports, a write flag and four 16-bit result limbs. The write reuses the third read address. The dense CPU projects this layout. Register digests link the two ends of each shard.
  - *Mutable RAM* (sparse, aligned 8-byte cells shared by CPU, precompiles, and `HINT_READ`) uses offline chronological memory checking via request-global LogUp: accesses are partitioned into 128 address buckets, anchored to the ELF image or fresh uninitialized `HINT_READ` imports in `RamOrigin` (short-circuiting empty frames), and checked in `(addr, step_hi, step_lo, site)` order in `SortedRam` (four accesses per row).
  - *Program code (ROM)* is verified separately as a read-only static dictionary (`ProgramDictionary`) via lookup with sentinel cancellation for microsteps and padding rows, keeping instruction fetches off the mutable RAM bus.
- **Witness separation (`HINT_ORACLE`)**: 10 host hint operations (field inverses, square roots, and pairing final exponentiation) supply untrusted values that the guest checks algebraically with base-field and curve precompiles.
- **Shared byte dictionary and `TailBundle`**: Byte-range, bitwise, shift, BLAKE3 rotation, and 5×3-bit Keccak chi lookups share one `RequestByte` dictionary table spanning up to 31 committed scopes (with scope 0 partitioned into 5 disjoint opcode classes and 30 additional scalar scopes), so every multiplicity stays strictly below $p$. Lightly used precompiles coalesce into `TailBundle` instead of paying for a separate commitment tree per rarely called chip—a layout made practical by Compact WHIR's wide-table opening compression, which keeps the merged `Bridge` input small.

---

## 4. Asymmetric Recursion and Terminal Modes

zkDTVM chooses each stage's commitment scheme for the party that verifies it. Its central enabling technique is **Compact WHIR** (a compact multilinear PCS) across all inner stages, paired with **Stacked WHIR + LogUp-GKR** only at the terminal `Seal`.

1. **Inner stages (`Hart → Bridge → Fold → Apex`) use Compact WHIR without GKR, with LogUp accumulation embedded in the main sumcheck.** Their verifier is the next recursion circuit.
   - *Why Compact WHIR is the core enabler*: Compact WHIR captures most of Stacked WHIR's opening-size reduction while avoiding Stacked WHIR's extra multilinear sumcheck, which adds substantial latency and memory-bandwidth overhead on GPUs. Keeping inner proofs compact unlocks two structural advantages:
     1. **Offsetting BLAKE3's in-circuit cost**: BLAKE3-256 is substantially heavier inside arithmetic circuits than field-native hashes, and that overhead concentrates in recursion where every opened leaf, Merkle path, and transcript element must be hashed in-circuit. Compressing inner opening proofs (and sharing one opening point across compatible **cohorts**) sharply reduces in-circuit BLAKE3 hashing, reducing the work of the BLAKE3-256 proof stack.
     2. **Enabling small-chip merging (`TailBundle`)**: Coalescing many small, lightly used Hart chips into one `TailBundle` would otherwise produce an ultra-wide commitment whose opening proof overwhelms `Bridge`. Compact WHIR compresses wide-table openings (`32`-column leaf groups for `TailBundle` and recursion, `8`-column groups for `Hart`) so `Bridge` inputs stay compact.
   - *No GKR and no `next`-row LogUp columns*: Avoiding GKR keeps in-circuit sumcheck claims and transcript absorption small. For cross-unit LogUp, each lookup batch commits only its batched inverse columns—never a running-sum column. Instead of enforcing `next`-row running-sum transition constraints, the main joint multilinear sumcheck combines `eq`-weighted gate and inverse-check equations with unweighted numerator-inverse products ($N(x) \cdot I(x)$), so summing over the Boolean hypercube computes the cumulative LogUp sum $\sigma$ directly with no `next`-row evaluation. The recursion root enforces [integer conservation bounds](security.md#23-native-lookup-gate-and-admission-bounds) to prevent modulo-$p$ wraparound.
2. **The terminal stage (`Seal`) uses Stacked WHIR with LogUp-GKR.** Its verifier is a host CPU or WebAssembly runtime, and its output is the transmitted proof. LogUp-GKR removes the auxiliary extension-field lookup columns from the terminal commitment. Stacked WHIR keeps the bare `.seal` within the 300,000 B wire ceiling across all four modes, with a 285,000 B engineering target for Ethereum block proofs.
3. **Recursion programs are fixed; trace heights are not.** Each recursion stage runs a fixed set of verification programs compiled ahead of time from trusted chip geometry, so preparation requires no sample proofs. The traces of the specialized recursion chips (BLAKE3, lookups, memory) scale with each input. Regional merging uses a small set of capacity tiers to keep preparation time and memory low.

For each execution, the [topology planner](#7-topology-planning-host-memory-and-cuda-execution) selects the recursion tree and terminal mode:

| Mode | Path | Selected when |
| --- | --- | --- |
| `Direct` | `Hart → Bridge → Seal` | The single-region summary fits the conservative Seal width and byte budgets |
| `Single` | `Hart → Bridge → [Fold*] → Apex → Seal` | The Apex frontier holds one certificate |
| `Pair` | `Hart → Bridge → [Fold*] → Apex → Seal` | The Apex frontier holds two certificates |
| `Multi` | `Hart → Bridge → [Fold*] → Apex → Seal` | The Apex frontier holds three or four certificates |

Rate, query, folding, and grinding parameters for every stage are listed in the [Security Analysis](security.md#2-protocol-parameters).

---

## 5. Keys, Proof Format, and Verification

### 5.1 Preparation

`ApplicationAuthority` compiles recursion readers directly from trusted chip geometry. `zkdtvm key` and `derive_seal_key` run a lightweight `KeyOnly` preparation that computes only the commitments needed for the key, with no AOT compilation and no GPU. `Prover::prepare` runs `Proving` preparation, which keeps backend proving keys and attaches CPU or CUDA execution resources.

### 5.2 The 32-Byte `SealKey`

Each terminal mode has a **mode pin** that commits to the baked Seal AIR catalog and that mode's verifying key. The `SealKey` binds the protocol, the guest program, and all four pins:

```text
mode_pin(m) = BLAKE3-derive_key(MODE_CONTEXT, catalog_digest || tag(m) || SealModeVk(m))
SealKey     = BLAKE3-derive_key(APP_CONTEXT, protocol_id || elf_sha256 || output_hash_tag
                                 || application || mode_pin(Direct) || mode_pin(Single)
                                 || mode_pin(Pair) || mode_pin(Multi))
```

`application` commits to the native preprocessing of the guest program. The verifying keys of every inner recursion program are absorbed into the preprocessed commitments of the stage above, so they never appear outside the proof. A verifier therefore stores one 32-byte key per guest ELF, plus the verifier binary with its embedded catalog, and can accept proofs in any of the four modes.

### 5.3 Bare Seal and Receipt Layout

A bare Seal (`DT_SEAL\0`, at most `300,000 B`) starts with a short header followed by the Stacked WHIR proof:

| Header field | Purpose |
| --- | --- |
| Magic, version, mode tag, output-hash tag | Wire identification and mode selection |
| ELF SHA-256 | Guest program identity |
| `SealModeVk` of the selected mode | Preprocessed root, allowed and preprocessed chip IDs and heights, required-chip mask, width limit |
| Three sibling mode pins | Pins of the modes not used by this proof |
| Public statement | Output digest, application digest, guest exit code |
| Main commitment root and active chip geometry | Inputs to the terminal WHIR verification |

The verifier recomputes the selected mode pin from its own catalog digest and the carried `SealModeVk`, combines it with the three sibling pins, and checks the result against the trusted `SealKey` before verifying the WHIR proof. The header takes a few hundred bytes; almost all of a Seal consists of WHIR authentication paths and opening values.

A receipt (`DT_RCPT\0`) bundles a bare Seal with the raw public output bytes and the prover-reported cycle count. The cycle count is operational metadata and is not proved.

### 5.4 Portable Verification

`zkdtvm-verifier` (`#![no_std] + alloc`) embeds the compressed `seal-air.deflate` catalog and verifies both bare Seals and receipts. The same library powers the Rust SDK, the `zkdtvm-verify` binary, and `zkdtvm-verifier-wasm`. It depends only on `whir-verify`, `protocol` (`no_std`), `blake3`, and optionally `miniz_oxide`, with no prover, CUDA, `p3-field`, or `serde` code.

---

## 6. Crate Layering and Ownership

`crates/` is partitioned into eight layers. Lower layers never depend on the SDK or CUDA layers.

| Layer | Crates | Responsibility |
| --- | --- | --- |
| **Foundation** | `abi`, `protocol`, `curves`, `derive` | Guest ABI and memory layout; chip identities, interaction kinds, protocol versions, and domain tags; fixed-width big integers and elliptic-curve parameters; the `AlignedBorrow` column-layout macro. |
| **Guest** | `zkdtvm-guest` | RV64IM entrypoint, allocators, typed and raw I/O, `HINT_ORACLE` client, precompile `ecall` wrappers, and optional memory-stream wrappers. |
| **Runtime** | `rv64`, `rv64-vm`, `aot` | ELF loading and RV64IM instruction semantics, the portable interpreter and syscall handlers, and `rv64tox86` AOT translator integration on Linux x86-64. |
| **Proof** | `blake3-air`, `rv64-air`, `prover-core`, `recursion`, `prover` | BLAKE3 circuits; native Hart chips; the KoalaBear WHIR and sumcheck engine with the native BLAKE3 transcript and host memory admission; recursive verifier circuits (`Bridge`, `Fold`, `Apex`, `Seal`); CPU/GPU pipeline scheduling. |
| **CUDA** | `cuda-kernels`, `cuda-backend` | CUDA witness generation, NTT/LDE, BLAKE3 Merkle trees, NVRTC JIT constraint evaluation, and WHIR/stacking kernels; stream-ordered device memory pools, pinned DMA staging, and 1–2 GPU scheduling. |
| **Verifier** | `zkdtvm-verifier`, `zkdtvm-verify`, `zkdtvm-verifier-wasm` | The `no_std + alloc` Seal verifier with its embedded catalog, the standalone native CLI, and the zero-import WebAssembly module. |
| **SDK** | `zkdtvm` | Public synchronous Rust API (`execute`, `derive_seal_key`, `Prover::{cpu, cuda}`, `App`, `Receipt`, `Verifier`), with `no_std` verification by default and optional `cpu` / `cuda` proving features. |
| **Tooling** | `zkdtvm-build`, `zkdtvm-cli` (`zkdtvm`), `seal-bake` | Isolated guest ELF builder pinned to `nightly-2026-06-30`, the unified `zkdtvm` CLI, and the offline compiler for `seal-air.deflate`. |

Runnable demonstrations live under [`examples/`](../examples/README.md). End-to-end guest conformance suites (`tests/`) and workspace engineering tasks (`xtask/`) sit outside `crates/`, so ordinary host builds and unit tests do not need the RISC-V guest toolchain.

The [root Cargo manifest](../Cargo.toml) pins the `whir-pcs` Git dependency to `v1.0.0-alpha`. It provides the KoalaBear5 field, Compact and Stacked WHIR proving, and `#![no_std]` verification.

Guest workspaces select [accelerated crates](https://github.com/AntChainOpenLabs/zkDTVM-patches) by Git tag. The `substrate-bn`, `k256`, and `p256` patches use `zkdtvm-patch-support`. The `sha3` patch calls `syscall_keccak_permute` directly via `extern "C"`, and `ecdsa` has no `zkdtvm` dependency.

---

## 7. Topology Planning, Host Memory, and CUDA Execution

- **Proving topology planner**: Once the Hart fragment inventory is known, a dynamic-programming planner searches over candidate cohort groupings, `Bridge` region partitions, binary `Fold` trees, `Apex` frontiers, and the `Direct` path. Every candidate is filtered against hard host-memory (`WorkingSet`), batching, and `SealSizePlan` (`≤ 300,000 B`) admission bounds; feasible topologies are priced by a physical work model (`WorkVector × DeviceRates`) and evaluated by a discrete-event `TimelineSimulator` to select the minimum-makespan recursion tree, terminal mode, and dispatch order.
- **Bounded host admission (`WorkingSet`)**: Host proving allocations are governed by explicit memory budgets (`CpuConfig::new(gib)?` or `GpuConfig::with_host_memory_gb`). The session accounts for queued input, retained public output, write scratch space and oracle frames during capture. Concurrent native windows reserve additional memory before allocation. This budget excludes caller-owned inputs before admission, returned results and process overhead.
- **Typed trace projection and NVRTC JIT**: Circuits build host trace matrices that backends project into device buffers. On CUDA, NVRTC JIT-compiles a constraint-evaluation kernel per AIR, optionally cached on disk via `ZKDTVM_CUDA_CACHE_DIR`. Host-to-device uploads separate small descriptor slabs from double-buffered DMA staging for large matrices.
- **1–2 GPU execution**: Dual-GPU sessions acquire device reservations in ascending device-ID order with deadlock-free blocking wait. Following the planner's schedule, native Hart work is balanced across devices, and recursive jobs run on whichever device is admitted first (or cooperatively across both GPUs on tail stages). No CUDA peer-to-peer transfers are required: child certificates return to host memory and are handed to parent stages in two steps (`CertificateBody` immediately for parent recording, followed by `OpeningCompletion`).

## RV64 boundaries

The loader accepts only RISC-V ELF64 `ET_EXEC`. Before allocation, the ELF word budget sums `ceil(p_memsz / 4)` separately for each LOAD segment, including zero-initialized space. The static image catalog budgets eight-byte cells and zero-valued gaps separately. The interpreter and native runner execute RV64IM guests using the LP64 ABI. The CPU and CUDA backends share the instruction constraints and program dictionary.

**Data addresses** fall in `[32, 2^48)`. The native runner maps the low 4 GiB and routes higher addresses to the sparse memory handler. The default guest allocator stops at `0x7f00_0000`. Each eight-byte RAM cell is represented by four 16-bit limbs in little-endian order.

**Instruction fetch** uses a 64-bit byte program counter (PC). The PC must be a multiple of four between 32 and `0xffff_fffc` inclusive and point to a decoded instruction. Code must fit in the low 4 GiB. The program dictionary holds at most $2^{23}$ instructions (32 MiB).

**Instruction indices** in the authenticated program, entry point, CPU rows, and shard boundaries are absolute (`PC / 4`). Each index fits in 30 bits and one KoalaBear element. Zero denotes HALT. A sequential step increments the index by one. JALR clears bit zero of the 64-bit target before checking four-byte alignment. Link registers and AUIPC results retain byte addresses, so a jump at `0xffff_fffc` can write `0x1_0000_0000` to the link register.

The first Input packet starts with the halt flag clear. The final packet ends with it set. The unique HALT row can supply one empty predecessor for the entire Keccak request. Each new session consumes that predecessor or the key of a closed session. Keys increase strictly by destination and then by step. An unfinished session can only continue at its own address. This orders all calls for each destination across packet boundaries and permits reuse after FINAL or SHORT. Permutation reuse is independent of session order.
