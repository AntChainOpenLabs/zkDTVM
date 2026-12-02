"""Calculate the joint proof bound from protocol-spec JSON and soundcalc."""

import json
import math
from pathlib import Path
import subprocess
import sys

SOUNDCALC_COMMIT = "2af5e7dfc01e4aef1bc0e544a3b75c1940b1dded"

if len(sys.argv) != 3:
    sys.exit(f"usage: {sys.argv[0]} PROTOCOL_SPEC_JSON SOUNDCALC_DIR")

spec = json.loads(Path(sys.argv[1]).read_text())
assert spec["schema"] == 1
soundcalc_head = subprocess.run(
    ["git", "-C", sys.argv[2], "rev-parse", "HEAD"],
    capture_output=True, text=True, check=True,
).stdout.strip()
assert soundcalc_head == SOUNDCALC_COMMIT, (
    f"soundcalc checkout {soundcalc_head} is not pinned commit {SOUNDCALC_COMMIT}"
)
soundcalc_status = subprocess.run(
    ["git", "-C", sys.argv[2], "status", "--porcelain"],
    capture_output=True, text=True, check=True,
).stdout.strip()
assert soundcalc_status == "", f"soundcalc checkout is dirty:\n{soundcalc_status}"
sys.path.insert(0, sys.argv[2])

from soundcalc.common.fields import FieldParams
from soundcalc.proxgaps.johnson_bound import JohnsonBoundRegime
from soundcalc.common.utils import apply_grinding
from soundcalc.pcs.whir import WHIR, WHIRConfig

field_spec = spec["field"]
p = field_spec["order"]
degree = field_spec["extension_degree"]
F = float(p ** degree)
field = FieldParams("KoalaBear5", p, degree, F, field_spec["two_adicity"])
bits = lambda eps: float("inf") if eps <= 0.0 else -math.log2(eps)
native = spec["native"]
inner = spec["inner"]
seal = spec["seal"]
outer_width = seal["max_width"]
outer_height = seal["log_height"]
outer_rate = seal["log_blowup"]
outer_batch_pow = seal["batching_pow"]
outer_fold_pow = seal["folding_pow"]
outer_query_pow = seal["query_pow"]
outer_queries = seal["round_queries"]
outer_ood = seal["ood_samples"]
outer_terminal = seal["terminal_bits"]
left = outer_height - outer_terminal
outer_folds = [(left + len(outer_queries) - i - 1) // len(outer_queries)
               for i in range(len(outer_queries))]
M_max = native["max_poles"]
L_key_exact = native["max_key_degree"]
L_gate = native["max_gate_degree"]
native_pow = native["grinding_bits"]
local_pow = native["local_grinding_bits"]
byte_classes = native["byte_classes"]
byte_scopes = native["byte_scopes"]
relation_budgets = native["relation_budgets"]
assert (native_pow, local_pow, byte_classes, byte_scopes, relation_budgets) == (23, 20, 5, 31, 10)

r_in = 2 ** -inner["log_blowup"]
q_in = inner["queries"]
query_bits = inner["query_pow"]
terminal_in = inner["terminal_bits"]
max_height = inner["log_height"]
batching_bits = inner["batching_pow"]
fold_bits = inner["folding_pow"]
batching_dimensions = inner["batching_dimensions"]

print("=== 1. Field, Hash Functions and Protocol Invariants ===")
print(f"p={p}, ext_deg={degree}, |F|={F:.6e} (log2={math.log2(F):.6f})")
print(f"Inner PCS/FS: {spec['hash']}")
print(f"Outer Seal PCS/FS: {spec['hash']}")
print("Model inputs and assumptions:")
print(f"  - CPU ROM three-port fetch tuple length = 49 <= MAX_NATIVE_KEY_DEGREE ({L_key_exact})")
print("  - JumpdestFsm uses a private member namespace with bounded unit sends.")
print("  - K1Recover and K1CombPrep use private member namespaces with bounded weighted receives.")
print("  - One global pole is reserved for the explicit CPU ROM sentinel correction.")
print(f"  - RequestByte uses up to {byte_scopes} committed scopes and one dictionary per active scope.")
print(f"    Scope zero bounds each of {byte_classes} disjoint demand classes by p - 1.")
print("    The subsequent scopes bound all send sites by p - 1. Scope occupies beta^1.")
print("    Byte send slots and added dictionary receives remain charged to M.")
print("    KeccakChi lookups share the RequestByte dictionary.")
print("  - Native global relations use nonnegative unit selectors outside trusted fixed dictionaries.")
print(f"    The root enforces input_global_sites <= p - 1 and {relation_budgets} independent p - 1 relation budgets, including CPU_ROWS and RAM_LEDGER.")
print("  - Input private groups join committed nonnegative slot prefixes; each endpoint is charged to M.")
print("    Cross-group typed sites keep their own integer capacity and queue tally constraints.")
print(f"  - Prepare validates native lookup-key degree <= {L_key_exact} and native gate beta degree <= {L_gate}.")
print("  - TailBundle uses CompactGeometry::BUNDLE with a source log height of 18 and COMPACT_BATCH_BLOCKS. KeccakRounds uses its own packet.")
print(f"  - Seal stack H={outer_height}, b={outer_rate}, round queries={outer_queries}, max width={outer_width}")
print("  - CpuFull proof clock uses 31 bits within the execution field bound")
print("  - Shared Shift and Bitwise openings retain each member's counts and lookup poles")

print("\n=== 2. Inner Global Lookup Phase & Recursive Local Lookup (First Principles) ===")
L_key_cons = 256       # conservative budget
model_in = JohnsonBoundRegime(field, explicit_m=8)
l_in_max = model_in.get_max_list_size(r_in, 2**max_height)
ports = 2**16 - 1
eps_global_exact = apply_grinding((L_key_exact + 1) * M_max / F, native_pow)
eps_global_cons = apply_grinding((L_key_cons + 1) * M_max / F, native_pow)
eps_global_list_exact = apply_grinding(l_in_max * (L_key_exact + 1) * M_max / F, native_pow)
# For each committed member a violated gate supplies a nonzero polynomial in beta.
# Charge the child list factor and the maximum physical ports plus logical bundle members.
eps_native_gate = apply_grinding(l_in_max * L_gate * (ports + 64) / F, native_pow)
eps_rec_local = apply_grinding((1024 + 1) * (p - 1) / F, local_pow)
print(f"M_max={M_max}, NATIVE_POW_BITS={native_pow}, l_max(h={max_height},r=1/{2**inner['log_blowup']},m=8)={l_in_max:.4f}")
print(f"  Global phase (unique, L_key={L_key_exact}):               {bits(eps_global_exact):.6f} bits")
print(f"  Global phase (unique, L_key={L_key_cons}):              {bits(eps_global_cons):.6f} bits")
print(f"  Global phase (list*{l_in_max:.2f}, L_key={L_key_exact}):         {bits(eps_global_list_exact):.6f} bits")
print(f"  Native beta-dependent gates:                   {bits(eps_native_gate):.6f} bits")
print(f"  Recursive local lookup (M<p, D<=1024, PoW={local_pow}): {bits(eps_rec_local):.6f} bits")

print("\n=== 3. Inner Compact WHIR (Hart / Bundle / Bridge / Fold / Apex) ===")
eps_inner_rows = ports * 23 * 7 / F
eps_prefix_proj = ports / float(p ** 10)
print(f"manifest_ports={ports}, inner_rows={bits(eps_inner_rows):.6f} bits, prefix_proj={bits(eps_prefix_proj):.6f} bits (birthday={0.5*math.log2(p**10):.4f} bits)")

worst_in_h = None
worst_in_pcs = 0.0
worst_in_unique = 0.0
worst_in_list_exact = 0.0
worst_in_rbr = float("inf")
for h in range(3, max_height + 1):
    n = 2 ** h
    listing = model_in.get_max_list_size(r_in, n)
    batch = apply_grinding(model_in.get_error_multilinear(r_in, n, 2**batching_dimensions), batching_bits)
    fold_rounds = [apply_grinding(
        model_in.get_error_linear(r_in, 2**(k - 1)) + 2 * listing / F,
        max(1, fold_bits - (max_height - k) // 2),
    ) for k in range(h, terminal_in, -1)]
    fold = sum(fold_rounds)
    query = apply_grinding((1.0 - model_in.get_proximity_parameter(r_in, n)) ** q_in, query_bits)
    checks = math.ceil(max(0, h - terminal_in) / 3) + 2
    pcs_eps = batch + fold + checks * query + 2 * listing * min(h, terminal_in) / F
    tot_unique = eps_global_cons + eps_native_gate + eps_rec_local + pcs_eps + eps_inner_rows + eps_prefix_proj
    tot_list_exact = eps_global_list_exact + eps_native_gate + eps_rec_local + pcs_eps + eps_inner_rows + eps_prefix_proj
    rbr_h = min([bits(batch), bits(query)] + [bits(fr) for fr in fold_rounds])
    worst_in_rbr = min(worst_in_rbr, rbr_h)
    if pcs_eps > worst_in_pcs:
        worst_in_pcs = pcs_eps
        worst_in_h = h
        worst_in_unique = tot_unique
        worst_in_list_exact = tot_list_exact
    if h in (3, 12, 18, 19, 20, 21, max_height):
        print(f"  h={h:2d}: batch={bits(batch):.4f} fold={bits(fold):.4f} q*chk={bits(checks*query):.4f} pcs={bits(pcs_eps):.6f} inner(u,L{L_key_cons})={bits(tot_unique):.6f} inner(l*{l_in_max:.2f},L{L_key_exact})={bits(tot_list_exact):.6f}")

print(f"--> Worst Inner RBR min (h<={max_height}): {worst_in_rbr:.6f} bits")
print(f"--> Worst Inner PCS sum (h={worst_in_h}): {bits(worst_in_pcs):.6f} bits")
print(f"--> Worst Inner Total sum (unique, L={L_key_cons} + rec_local): {bits(worst_in_unique):.6f} bits")
print(f"--> Worst Inner Total sum (list*{l_in_max:.2f}, L={L_key_exact} + rec_local): {bits(worst_in_list_exact):.6f} bits")

print("\n=== 4. Outer Stacked BLAKE3 Seal (IEEE-754 binary64 floating-point errors, no floor) ===")
eps_seal_lookup = apply_grinding((1024 + 1) * (p - 1) / F, local_pow)
eps_seal_gkr = (2**18 + 26 * 8 + 19 * 8) / F

def eval_seal(width):
    best_sum = None
    best_info = None
    for m_val in [2, 3, 4]:
        reg = JohnsonBoundRegime(field, explicit_m=m_val)
        cfg = WHIRConfig(
            hash_size_bits=256,
            log_inv_rate=outer_rate,
            num_iterations=len(outer_queries),
            folding_factors=outer_folds,
            field=field,
            log_degree=outer_height,
            batch_size=width,
            power_batching=True,
            grinding_batching_phase=outer_batch_pow,
            constraint_degree=3,
            grinding_bits_folding=[[outer_fold_pow] * n for n in outer_folds],
            num_queries=outer_queries,
            grinding_bits_queries=[outer_query_pow] * len(outer_queries),
            num_ood_samples=[outer_ood] * (len(outer_queries) - 1),
            grinding_bits_ood=[0] * (len(outer_queries) - 1),
        )
        whir = WHIR(cfg)
        terms = {}
        terms["batch"] = whir._get_batching_error(reg)
        for s in range(1, outer_folds[0] + 1):
            terms[f"f0_{s}"] = whir._epsilon_fold(0, s, reg)
        for it, k in enumerate(outer_folds[1:], start=1):
            terms[f"ood{it}"] = whir._epsilon_out(it, reg)
            terms[f"shift{it}"] = whir._epsilon_shift(it, reg)
            for s in range(1, k + 1):
                terms[f"f{it}_{s}"] = whir._epsilon_fold(it, s, reg)
        terms["fin"] = whir._epsilon_final(reg)
        err_sum = sum(terms.values())
        if best_sum is None or err_sum < best_sum:
            best_sum = err_sum
            best_info = (m_val, terms)
    return best_sum, best_info

print(f"Seal PoW batching/query/folding = {outer_batch_pow}/{outer_query_pow}/{outer_fold_pow}")
pcs_err, (m_val, terms) = eval_seal(outer_width)
outer_err = pcs_err + eps_seal_lookup + eps_seal_gkr
joint_u = worst_in_unique + outer_err
joint_l = worst_in_list_exact + outer_err
max_k = max(terms, key=terms.get)
rbr_overall = min(
    worst_in_rbr,
    bits(eps_global_list_exact),
    bits(eps_native_gate),
    bits(eps_rec_local),
    bits(eps_seal_lookup),
    bits(eps_seal_gkr),
    bits(terms[max_k]),
)
print(f"  w={outer_width} (m={m_val}): outer_rbr_min={bits(terms[max_k]):.6f} ({max_k}) "
      f"overall_rbr={rbr_overall:.6f} outer_sum={bits(outer_err):.6f}")
print(f"  joint_sum(unique,L{L_key_cons})={bits(joint_u):.6f} joint_sum(list,L{L_key_exact})={bits(joint_l):.6f}")
assert min(rbr_overall, bits(joint_u), bits(joint_l)) >= 128.0
print(f"overall_rbr={rbr_overall!r} joint_unique={bits(joint_u)!r} joint_list={bits(joint_l)!r}")
