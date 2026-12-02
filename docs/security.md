# Security Analysis

zkDTVM targets **128 bits** of classical soundness. With the reference parameters exported from the prover, the joint list-decoding bound under the [soundcalc](https://github.com/ethereum/soundcalc) model is **128.061920 bits**.

> [!WARNING]
> zkDTVM's circuits, prover, and verifiers have **not** undergone a formal third-party security audit. **Do not use zkDTVM in production.** For verification trust boundaries, AOT deployment hardening, and vulnerability disclosure, see [SECURITY.md](../SECURITY.md).

---

## 1. Summary of `soundcalc` Results

[`scripts/soundness.py`](../scripts/soundness.py) reads the protocol constants exported by `prover-core` (`protocol-spec`) and applies `soundcalc`'s `JohnsonBoundRegime` and `WHIR` proximity models. For the joint bounds it adds the largest modeled inner error over the supported heights to the error for one terminal `Seal`.

### 1.1 Modeled Contributions

| Contribution | Decoding Regime / Parameters | Classical Bits ($-\log_2 \varepsilon$) |
| --- | --- | ---: |
| Native global lookup phase | Johnson list size $\ell_{\max} = 17$, $L_{\text{key}} = 71$, 23-bit PoW | `131.787716` |
| Native $\beta$-dependent gates | List size $\ell_{\max} = 17$, $L_{\text{gate}} = 95$, 23-bit PoW | `151.284719` |
| Recursive local LogUp lookup | $M < p$, $D \le 1{,}024$, 20-bit PoW | `133.953331` |
| Inner Compact WHIR PCS (accumulated, worst $h \in [3, 22]$) | Johnson bound ($m = 8$), rate $1/4$ | `129.024281` |
| Inner stage total (PCS + native lookup/gates + row/prefix checks + recursive lookup) | List-decoding model ($L_{\text{key}} = 71$) | `128.595189` |
| Outer terminal `Seal` total (Stacked WHIR + local LogUp + LogUp-GKR) | Johnson bound (optimal $m = 3$), rate $1/16$, $w \le 1{,}200$ | `129.756181` |

### 1.2 Aggregate Bounds

| Bound | Model | Classical Bits |
| --- | --- | ---: |
| Round-by-round minimum (`overall_rbr`) | Weakest individual modeled round across all stages | **`131.091023`** |
| Joint bound (`joint_unique`) | Unique decoding for the native global lookup, conservative $L_{\text{key}} = 256$ | **`128.150747`** |
| Joint bound (`joint_list`) | List decoding for the native global lookup, $L_{\text{key}} = 71$ | **`128.061920`** |

All logarithms are base two. The script sums the modeled error probabilities using IEEE-754 binary64 before conversion to bits. The table rounds the results to six decimal places. Generic collision resistance for 256-bit BLAKE3 digests is 128 bits.

---

## 2. Protocol Parameters

The parameters used in this analysis are defined in [protocol configuration](../crates/proof/prover-core/src/protocol/config.rs), [native lookup limits](../crates/proof/prover-core/src/schema/range.rs), [interaction budgets](../crates/foundation/protocol/src/interaction.rs), and [shared protocol pins](../crates/foundation/protocol/src/pins.rs). `protocol_id()` binds the encoded proving configuration and selected limits and version pins (including `MAX_NATIVE_POLES`, `NATIVE_POW_BITS`, `LOCAL_LOOKUP_POW_BITS`, `MAX_BYTE_SCOPES`, `NATIVE_RELATION_BUDGETS`, `range::VERSION`, `physical::VERSION`, `profile::COUNT`, and `BYTE_DEMAND_CLASSES`) into every `SealKey` and baked AIR catalog. Inventory counts bind cardinality. Changes to ordering or fixed-table contents use the corresponding version pins.

### 2.1 Field and Hash Instantiation

- **Base field (KoalaBear)**: prime $p = 2^{31} - 2^{24} + 1 = 2{,}130{,}706{,}433$ (`0x7f00_0001`), two-adicity `24`.
- **Challenge extension field**: degree-5 extension $\mathbb{F}_{p^5}$ of size $|F| = p^5$ ($\log_2 |F| \approx 154.943423\text{ bits}$).
- **Proof hashing**: **BLAKE3-256** (`hash_size_bits = 256`) with domain-separated `derive_key` contexts for PCS Merkle commitments, Fiat–Shamir transcripts, grinding, and their recursive verification across `Hart`, `Bridge`, `Fold`, `Apex`, and `Seal`. The proof stack uses no Poseidon. Guest execution provides Keccak-256 and SHA-256 precompiles.
- **Public output digest**: `OutputHash::Sha256` (default) or `OutputHash::Blake3`, selected independently at key derivation and bound into `SealKey`.

### 2.2 Polynomial Commitment Stages

| Parameter | Inner Stages (`Hart` / `Bridge` / `Fold` / `Apex`) | Terminal Stage (`Seal`) |
| --- | --- | --- |
| PCS construction | Compact WHIR (8-lane ordinary `Hart`, 32-lane `TailBundle` and recursion; no GKR) | Stacked WHIR + LogUp-GKR |
| Initial code rate ($\rho$) | `1/4` (`log_blowup = 2`) | `1/16` (`log_blowup = 4`) |
| Physical / max original log height | `22` / `23` (`Hart`), `22` / `18` (`TailBundle`), `22` / `22` (`Bridge`/`Fold`/`Apex`) | `20` / `19` |
| Max stacked physical width (Prep + Main) | — | `1,200` columns |
| Batching & folding schedule | 16-bit multilinear EQ batching; stepwise fold → terminal $2^6$ | Power batching (constraint deg 3); 3 rounds `[4, 4, 4]` → terminal $2^8$ |
| Out-of-domain (OOD) samples | — | `2` per non-terminal round |
| Queries | `122` per check | `[63, 35, 24]` across the 3 rounds |
| Grinding bits (batching / folding / query) | `22` / `18` (height-scoped) / `22` | `25` / `22` per fold step / `20` per round |
| Proximity analysis regime | Johnson bound ($m = 8$, $\ell_{\max} \le 17$) | Johnson bound ($m \in \{2, 3, 4\}$, tightest at $m = 3$) |

For inner Compact WHIR, folding grinding at remaining log-height $k \le 22$ is height-scoped: $\max(1,\; 18 - \lfloor(22 - k)/2\rfloor)$.

### 2.3 Native Lookup, Gate, and Admission Bounds

The recursion root checks independent integer budgets for lookup poles, typed input sites, each native relation, and committed byte scopes. Together with the per-member bounds below, these limits keep multiplicity accounting below the field characteristic wherever a balance is interpreted over integers and prevent modulo-$p$ wraparound.

| Invariant / Bound | Value | Role in Soundness |
| --- | ---: | --- |
| `MAX_NATIVE_POLES` ($M_{\max}$) | `64,042,896,400` | Total native lookup poles across a request; the recursion root caps observed poles at `MAX_NATIVE_POLES - 1`, reserving one global pole for the explicit CPU ROM sentinel correction |
| Root native relation budgets | `input_global_sites <= p - 1` and `10` independent relation budgets (`NATIVE_RELATION_BUDGETS`), each at most $p - 1$ | Bound typed input sites, `CPU_ROWS`, `RAM_LEDGER`, and the 8 bounded call/round relations (`NumericCall`, `KeccakRound`, `ShaExtendRound`, `ShaCompressRound`, `BitwiseEffect`, `ShiftEffect`, `MulDivEffect`, `U256ExtraCall`), with compiler-enforced nonnegative unit selectors ($m(m - 1) = 0$) outside trusted fixed dictionaries |
| Member-scoped private lookups | Private member namespaces (`JUMPDEST_FSM_BUS` and `K1Recover` / `K1CombPrep` buses) | Compiler enforces unit sends ($m(m - 1) = 0$). Setup bounds member send sites and weighted receives by $p - 1$. The `JumpdestFsm` dictionary is static. `K1Recover` receives at most 65 subset uses per row and `K1CombPrep` has 256 rows with `u16` frequencies. |
| `MAX_NATIVE_KEY_DEGREE` ($L_{\text{key}}$) | `71` (`256` conservative model budget) | Exported max lookup fingerprint degree enforced during `prepare` |
| `MAX_NATIVE_GATE_DEGREE` ($L_{\text{gate}}$) | `95` | Exported max $\beta$-degree on native originals enforced during `prepare` |
| `NATIVE_POW_BITS` | `23` | Grinding once per request before sampling native global lookup challenges |
| `RequestByte` classes and scopes | `31` committed scopes, with `5` disjoint classes in scope 0 | Each class in scope 0 and each subsequent scope has a send-site limit of $p - 1$ |
| Physical manifest port limit (`u16::MAX`) | $2^{16} - 1 = 65{,}535$ | Upper bound on physical manifest ports per request |
| `TailBundle` geometry (`CompactGeometry::BUNDLE`) | `source_log_height = 18`, `COMPACT_BATCH_BLOCKS = 65,536` | Bounds row height and batched block count for `TailBundle` coalesced packets (`KeccakRounds` excluded) |
| `LOCAL_LOOKUP_POW_BITS` for recursive and `Seal` local LogUp | `20` bits ($M < p$, $D \le 1{,}024$) | Bounds stage-local LogUp sumchecks (outer `Seal` adds LogUp-GKR sumcheck error $(2^{18} + 26\cdot 8 + 19\cdot 8)/|F| \approx 2^{-136.941444}$) |
| `MAX_SEAL_BYTES` | `300,000` B | Hard wire ceiling on bare `.seal` proofs across `Direct`, `Single`, `Pair`, and `Multi`. Ethereum block proofs target at most 285,000 B. |

---

## 3. Reproducing the Calculation

Export the live protocol specification from `prover-core` and run [`scripts/soundness.py`](../scripts/soundness.py) against the pinned commit of [ethereum/soundcalc](https://github.com/ethereum/soundcalc/tree/2af5e7dfc01e4aef1bc0e544a3b75c1940b1dded) (Python 3.11+):

```bash
work=$(mktemp -d)
git clone https://github.com/ethereum/soundcalc.git "$work/soundcalc"
git -C "$work/soundcalc" checkout --detach 2af5e7dfc01e4aef1bc0e544a3b75c1940b1dded
python3 -m venv "$work/venv"
"$work/venv/bin/python" -m pip install toml==0.10.2
cargo run --release --locked -p prover-core --bin protocol-spec > "$work/protocol-spec.json"
sha256sum "$work/protocol-spec.json"
"$work/venv/bin/python" scripts/soundness.py "$work/protocol-spec.json" "$work/soundcalc"
```

The reference parameter export SHA-256 is `669422400325c1560480deffd3881de7b7388995cd27992fbd7e6337e598e681`. Re-export the parameters after a protocol change (or run `cargo xtask soundness --model-dir "$work/soundcalc"` when using the workspace Python environment). The script verifies that the `soundcalc` checkout is a clean working tree at the pinned commit and enforces `min(overall_rbr, joint_unique, joint_list) >= 128.0` before printing the three aggregate bounds.

---

## 4. Scope and Assumptions

- **IOP model vs. non-interactive security**: As documented by [soundcalc](https://github.com/ethereum/soundcalc#non-interactive-vs-interactive-security), these estimates bound interactive oracle proof (IOP) soundness under the stated Johnson-bound proximity regimes. Non-interactive security additionally relies on modeling domain-separated BLAKE3-256 Fiat–Shamir transcripts, Merkle commitments, and challenge-position grinding in the Random Oracle Model (ROM).
- **Soundness vs. privacy and implementation review**: This report evaluates proof soundness only—witness privacy, side channels, circuit-level constraint review, guest logic, and verifier key management each require separate evaluation. After changes to circuit admission caps, lookup degrees, hash domains, or WHIR parameters, re-export `protocol-spec` and rerun `scripts/soundness.py`. If the key derivation inputs change, derive and distribute the updated trusted `SealKey`.
