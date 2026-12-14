"""EIGEN_BUDDY Wave 5 R3 & R6 upgrades: Multi-Token Catalytic Adapter (V=248K) + Mid-Body Scope VSA.

Part A (R3 Multi-Token Autoregressive Catalytic Adapter over exact V = 248,000):
  Uses opt-in core/forward_adapter_v2.py (CatalyticForwardAdapterV2 wrapping 2-layer NativeEigenCoreV2):
    - Strictly torch.no_grad() (ZERO .backward(), ZERO autograd, ZERO W_out^T weight transport).
    - Output errors project strictly through fixed uncorrelated random B_out (248,000 x d).
    - Every update step borrows a dirty int32 tape, XORs quantized phase-delta updates into it,
      uncomputes via exact self-inverse XOR, and checks byte-exact SHA-256 restoration.
    - Predicts EVERY next token across multi-token Python sequences (7 next-token positions per
      sequence) on strictly held-out unseen sequences (vs shuffled-target and skipped-uncompute nulls).

Part B (R6 Scope-Aware Mid-Body Local Variable Catalytic VSA + Functional exec() Verification):
  Extends Wave 4's header-only catalytic role VSA to handle UNSEEN mid-body local variables
  (e.g., `running = 0`, `prod_val = 1`, `best = lhs`, `delta = px - py`) and loop iterators
  (`for elem in items:`) automatically from raw prompt tokens with ZERO manual role dicts,
  ZERO attention, ZERO gradients, and ZERO grammar masks.
  Verifies every generated completion via:
    1. Exact ast.parse() syntax check,
    2. Real isolated exec() functional unit tests on 3 distinct inputs per function,
    3. 100% byte-exact SHA-256 holographic dirty-tape restoration,
  contrasted against raw-token VSA, Wave 4 header-only VSA, and phase-stripped negative control.
"""
from __future__ import annotations

import ast
import hashlib
import json
import keyword
import math
import random
import signal
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

LAB = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(LAB))

from EIGEN_HOLO.eigen_buddy.core.forward_adapter_v2 import CatalyticForwardAdapterV2
from EIGEN_HOLO.eigen_buddy.benchmarks.frontier_r1_r2_r5.r6_vsa_syntax import (
    PurePhaseVSA,
    sha256_complex,
)

VOCAB_SIZE = 248_000
UNIFORM_CE = math.log(VOCAB_SIZE)
PY_BUILTINS = {"len", "range", "abs", "min", "max", "int", "float", "str", "list", "sum", "True", "False", "None"}


# ---------------------------------------------------------------------------
# Part A: R3 Multi-Token Autoregressive Catalytic Adapter over V = 248,000
# ---------------------------------------------------------------------------

def build_multitoken_dataset(seed: int = 2026) -> tuple[list[list[int]], list[list[int]], dict[str, int]]:
    """Build 8-token Python code sequences mapped to sparse IDs across 0..247,999."""
    vars_pool = ["a", "b", "x", "y", "m", "n", "k", "t"]
    ops = ["+", "-", "*"]
    consts = ["0", "1", "2", "3"]
    seqs_str: list[list[str]] = []

    for v in vars_pool:
        for c in consts:
            seqs_str.append(["if", v, "<=", c, ":", "return", c, "<EOS>"])
            seqs_str.append(["if", v, "==", c, ":", "return", v, "<EOS>"])
            seqs_str.append(["acc", "=", c, ";", "return", "acc", "+", v])
        for op in ops:
            seqs_str.append(["res", "=", v, op, "1", ";", "return", "res"])
            seqs_str.append(["if", v, ">", "0", ":", "return", v, op])

    # Deduplicate and shuffle into strictly disjoint train/test sequences
    uniq = sorted(set(tuple(s) for s in seqs_str))
    rng = random.Random(seed)
    rng.shuffle(uniq)

    toks = sorted(set(tok for seq in uniq for tok in seq))
    # Map tokens deterministically to sparse IDs spread across the full 248,000 vocabulary
    tok_to_id = {}
    used_ids: set[int] = set()
    for tok in toks:
        h = int(hashlib.sha256(f"r3_mt_{tok}".encode("ascii")).hexdigest()[:8], 16) % VOCAB_SIZE
        while h in used_ids:
            h = (h + 1) % VOCAB_SIZE
        used_ids.add(h)
        tok_to_id[tok] = h

    all_ids = [[tok_to_id[t] for t in seq] for seq in uniq]
    train_seqs = all_ids[:100]
    test_seqs = all_ids[100:136]  # 36 strictly unseen sequences * 7 positions = 252 held-out targets
    return train_seqs, test_seqs, tok_to_id


def eval_multitoken(model: CatalyticForwardAdapterV2, seqs: list[list[int]]) -> dict:
    x = torch.tensor([s[:-1] for s in seqs], dtype=torch.long)
    y = torch.tensor([s[1:] for s in seqs], dtype=torch.long)
    with torch.no_grad():
        logits, _, _, _ = model.forward_states(x)
        B, S, V = logits.shape
        lf = logits.reshape(B * S, V)
        yf = y.reshape(B * S)
        ce = float(F.cross_entropy(lf, yf).item())
        preds = logits.argmax(dim=-1)
        tok_acc = float((preds == y).float().mean().item())
        per_pos_acc = [round(float((preds[:, p] == y[:, p]).float().mean().item()), 4) for p in range(S)]
        # Full-suffix exact match on last 4 positions (after the 3-token prefix identifies the template)
        suffix4_exact = float(((preds[:, 3:] == y[:, 3:]).all(dim=1)).float().mean().item())
    return {
        "ce": round(ce, 4),
        "token_acc": round(tok_acc, 4),
        "suffix4_exact_match": round(suffix4_exact, 4),
        "per_pos_acc": per_pos_acc,
        "n_sequences": len(seqs),
        "n_targets": B * S,
    }


def run_r3_multitoken_benchmark(seed: int = 0, steps: int = 85, batch_seqs: int = 24) -> dict:
    train_seqs, test_seqs, _ = build_multitoken_dataset(seed=2026)
    x_tr = torch.tensor([s[:-1] for s in train_seqs], dtype=torch.long)
    y_tr = torch.tensor([s[1:] for s in train_seqs], dtype=torch.long)
    n_tr = x_tr.shape[0]

    # 1. Main run: 100% weight-transport-free B_out DFA + byte-exact catalytic dirty-tape restoration
    model = CatalyticForwardAdapterV2(vocab_size=VOCAB_SIZE, d=32, heads=4, layers=2, seed=seed)
    cos_init = model.init_wout_bout_cosine()
    gen_tape = torch.Generator().manual_seed(999111)
    dirty_tape = torch.randint(-2 ** 30, 2 ** 30, (2048,), dtype=torch.int32, generator=gen_tape)
    gen_b = torch.Generator().manual_seed(seed + 42)

    t0 = time.perf_counter()
    mutated_steps = 0
    restored_steps = 0
    for step in range(steps):
        idx = torch.randint(0, n_tr, (batch_seqs,), generator=gen_b)
        lr = 0.45 * (0.5 * (1.0 + math.cos(math.pi * step / steps))) + 0.04
        rec = model.catalytic_dfa_step(x_tr[idx], y_tr[idx], lr=lr, dirty_tape=dirty_tape, corrupt_uncompute=False)
        mutated_steps += int(rec["tape_mutated"])
        restored_steps += int(rec["tape_restored"])
    elapsed = round(time.perf_counter() - t0, 2)
    tr_eval = eval_multitoken(model, train_seqs)
    te_eval = eval_multitoken(model, test_seqs)

    # 2. Negative control A: shuffled-target null (matched B_out DFA, zero structure)
    model_shuf = CatalyticForwardAdapterV2(vocab_size=VOCAB_SIZE, d=32, heads=4, layers=2, seed=seed)
    y_shuf = y_tr.reshape(-1)[torch.randperm(y_tr.numel(), generator=torch.Generator().manual_seed(55))].reshape_as(y_tr)
    tape_shuf = dirty_tape.clone()
    gen_bs = torch.Generator().manual_seed(seed + 42)
    for step in range(steps):
        idx = torch.randint(0, n_tr, (batch_seqs,), generator=gen_bs)
        lr = 0.45 * (0.5 * (1.0 + math.cos(math.pi * step / steps))) + 0.04
        model_shuf.catalytic_dfa_step(x_tr[idx], y_shuf[idx], lr=lr, dirty_tape=tape_shuf, corrupt_uncompute=False)
    shuf_te = eval_multitoken(model_shuf, test_seqs)

    # 3. Negative control B: skipped uncompute must fail SHA-256 tape restoration immediately
    tape_bad = dirty_tape.clone()
    bad_rec = model.catalytic_dfa_step(x_tr[:8], y_tr[:8], lr=0.1, dirty_tape=tape_bad, corrupt_uncompute=True)

    print(
        f"[R3 MultiToken V=248K] init_cos={cos_init:.5f} | {elapsed}s | "
        f"test_ce={te_eval['ce']:.4f} (<4.0: {te_eval['ce'] < 4.0}) | "
        f"tok_acc={te_eval['token_acc']:.4f} | suffix4={te_eval['suffix4_exact_match']:.4f} | "
        f"tape_mut={mutated_steps}/{steps} tape_rest={restored_steps}/{steps}",
        flush=True,
    )
    print(
        f"[R3 Controls         ] shuffled_test_ce={shuf_te['ce']:.4f} acc={shuf_te['token_acc']:.4f} | "
        f"corrupt_uncompute_restored={bad_rec['tape_restored']}",
        flush=True,
    )
    return {
        "vocab_size": VOCAB_SIZE,
        "uniform_ce": round(UNIFORM_CE, 4),
        "autograd_used": False,
        "weight_transport_used": False,
        "init_wout_bout_cosine": round(cos_init, 6),
        "train_s": elapsed,
        "steps": steps,
        "tape_mutated_steps": f"{mutated_steps}/{steps}",
        "tape_restored_steps": f"{restored_steps}/{steps}",
        "train": tr_eval,
        "test": te_eval,
        "controls": {
            "shuffled_target_null_test": shuf_te,
            "corrupt_uncompute_tape_restored": bool(bad_rec["tape_restored"]),
        },
    }


# ---------------------------------------------------------------------------
# Part B: R6 Scope-Aware Mid-Body Local Variable Catalytic VSA + Functional exec()
# ---------------------------------------------------------------------------

def is_ident_tok(tok: str) -> bool:
    return tok.isidentifier() and (not keyword.iskeyword(tok)) and (tok not in PY_BUILTINS)


def scan_scope_roles(tokens: list[str], mode: str) -> tuple[dict[str, str], dict[str, str]]:
    """Automatically extract identifier -> role mappings directly from raw prompt tokens.

    Modes:
      - 'raw':    empty mapping (no canonicalization)
      - 'header': Wave 4 parameter-only scanner (inside `def f(...):` only)
      - 'scope':  Wave 5 full scope scanner:
                    * `def <fn> ( p0 , p1 , ... )` -> PARAM0, PARAM1, ...
                    * mid-body `<ident> =`         -> LOC0, LOC1, ...
                    * `for <ident> in`             -> ITER0, ITER1, ...
    """
    if mode == "raw":
        return {}, {}

    fwd: dict[str, str] = {}
    rev: dict[str, str] = {}
    p_cnt = 0
    l_cnt = 0
    i_cnt = 0

    def bind(name: str, role: str) -> None:
        if name not in fwd:
            fwd[name] = role
            rev[role] = name

    # 1. Scan `def <fn> ( ... )` header
    in_hdr = False
    n = len(tokens)
    for idx, tok in enumerate(tokens):
        if tok == "def" and idx + 1 < n and is_ident_tok(tokens[idx + 1]):
            bind(tokens[idx + 1], "FN")
        if tok == "(" and idx >= 2 and tokens[idx - 2] == "def":
            in_hdr = True
            continue
        if in_hdr:
            if tok == ")":
                in_hdr = False
            elif is_ident_tok(tok) and tok not in fwd:
                bind(tok, f"PARAM{p_cnt}")
                p_cnt += 1

    if mode == "header":
        return fwd, rev

    # 2. Scan mid-body assignments (`<ident> =` or `<ident> , <ident> =`) and loop iterators (`for <ident> in`)
    for idx, tok in enumerate(tokens):
        if tok == "for" and idx + 2 < n and tokens[idx + 2] == "in" and is_ident_tok(tokens[idx + 1]):
            if tokens[idx + 1] not in fwd:
                bind(tokens[idx + 1], f"ITER{i_cnt}")
                i_cnt += 1
        if idx + 1 < n and tokens[idx + 1] == "=" and is_ident_tok(tok):
            # Avoid matching `==`, `<=`, `>=`, `!=` (tokenized separately)
            if tok not in fwd:
                bind(tok, f"LOC{l_cnt}")
                l_cnt += 1
    return fwd, rev


def apply_role_map(tokens: list[str], fwd: dict[str, str]) -> list[str]:
    return [fwd.get(t, t) for t in tokens]


def render_multiline_python(tokens: list[str]) -> str:
    """Deterministic renderer converting flat NL/INDENT/DEDENT token streams to executable Python."""
    lines: list[str] = []
    cur: list[str] = []
    indent = 0
    for tok in tokens:
        if tok == "<NL>":
            lines.append("    " * indent + " ".join(cur))
            cur = []
        elif tok == "<INDENT>":
            indent += 1
        elif tok == "<DEDENT>":
            indent = max(0, indent - 1)
        elif tok == "<EOS>":
            break
        else:
            cur.append(tok)
    if cur:
        lines.append("    " * indent + " ".join(cur))
    # Clean spacing around parens/commas/colons for readability
    cleaned = []
    for ln in lines:
        s = ln.replace(" ( ", "(").replace(" )", ")").replace(" , ", ", ").replace(" :", ":")
        cleaned.append(s)
    return "\n".join(cleaned)


def build_midbody_r6_suite():
    """12 realistic multi-line Python idioms with mid-body locals & loop iterators + real unit tests."""
    # Training corpus: 5 distinct identifier tuples per idiom = 60 functions (completely disjoint from held-out!)
    train_specs = [
        ("a", "b", "c", "acc", "i"),
        ("x", "y", "z", "tot", "j"),
        ("m", "n", "k", "res", "idx"),
        ("u", "v", "w", "val", "it"),
        ("d1", "d2", "d3", "cur", "step"),
    ]
    train_seqs: list[list[str]] = []
    for fi, (p0, p1, p2, loc, it) in enumerate(train_specs):
        # 1. sum_to_n
        train_seqs.append(
            f"def f_sum_{fi} ( {p0} ) : <NL> <INDENT> {loc} = 0 <NL> for {it} in range ( {p0} ) : <NL> <INDENT> {loc} = {loc} + {it} <NL> <DEDENT> return {loc} <EOS>".split()
        )
        # 2. factorial_loop
        train_seqs.append(
            f"def f_fac_{fi} ( {p0} ) : <NL> <INDENT> {loc} = 1 <NL> for {it} in range ( 1 , {p0} + 1 ) : <NL> <INDENT> {loc} = {loc} * {it} <NL> <DEDENT> return {loc} <EOS>".split()
        )
        # 3. max_of_two
        train_seqs.append(
            f"def f_max_{fi} ( {p0} , {p1} ) : <NL> <INDENT> {loc} = {p0} <NL> if {p1} > {loc} : <NL> <INDENT> {loc} = {p1} <NL> <DEDENT> return {loc} <EOS>".split()
        )
        # 4. min_of_two
        train_seqs.append(
            f"def f_min_{fi} ( {p0} , {p1} ) : <NL> <INDENT> {loc} = {p0} <NL> if {p1} < {loc} : <NL> <INDENT> {loc} = {p1} <NL> <DEDENT> return {loc} <EOS>".split()
        )
        # 5. count_pos
        train_seqs.append(
            f"def f_cpos_{fi} ( {p0} ) : <NL> <INDENT> {loc} = 0 <NL> for {it} in {p0} : <NL> <INDENT> if {it} > 0 : <NL> <INDENT> {loc} = {loc} + 1 <NL> <DEDENT> <DEDENT> return {loc} <EOS>".split()
        )
        # 6. sum_squares
        train_seqs.append(
            f"def f_ssq_{fi} ( {p0} ) : <NL> <INDENT> {loc} = 0 <NL> for {it} in range ( {p0} ) : <NL> <INDENT> {loc} = {loc} + {it} * {it} <NL> <DEDENT> return {loc} <EOS>".split()
        )
        # 7. clamp_val
        train_seqs.append(
            f"def f_clmp_{fi} ( {p0} , {p1} , {p2} ) : <NL> <INDENT> {loc} = {p0} <NL> if {loc} < {p1} : <NL> <INDENT> {loc} = {p1} <NL> <DEDENT> if {loc} > {p2} : <NL> <INDENT> {loc} = {p2} <NL> <DEDENT> return {loc} <EOS>".split()
        )
        # 8. square_plus
        train_seqs.append(
            f"def f_sqp_{fi} ( {p0} ) : <NL> <INDENT> {loc} = {p0} * {p0} <NL> return {loc} + 1 <EOS>".split()
        )
        # 9. dot_scale
        train_seqs.append(
            f"def f_dote_{fi} ( {p0} , {p1} ) : <NL> <INDENT> {loc} = {p0} + {p1} <NL> return {loc} * 2 <EOS>".split()
        )
        # 10. abs_diff
        train_seqs.append(
            f"def f_adif_{fi} ( {p0} , {p1} ) : <NL> <INDENT> {loc} = {p0} - {p1} <NL> if {loc} < 0 : <NL> <INDENT> {loc} = - {loc} <NL> <DEDENT> return {loc} <EOS>".split()
        )
        # 11. power_int
        train_seqs.append(
            f"def f_pow_{fi} ( {p0} , {p1} ) : <NL> <INDENT> {loc} = 1 <NL> for {it} in range ( {p1} ) : <NL> <INDENT> {loc} = {loc} * {p0} <NL> <DEDENT> return {loc} <EOS>".split()
        )
        # 12. gcd_loop
        train_seqs.append(
            f"def f_gcd_{fi} ( {p0} , {p1} ) : <NL> <INDENT> while {p1} != 0 : <NL> <INDENT> {loc} = {p0} % {p1} <NL> {p0} = {p1} <NL> {p1} = {loc} <NL> <DEDENT> return {p0} <EOS>".split()
        )

    # 12 strictly held-out test cases with COMPLETELY UNSEEN params, mid-body locals, and loop iterators!
    heldout = [
        {
            "name": "sum_to_n",
            "fn": "h_sum",
            "prompt": "def h_sum ( lim ) : <NL> <INDENT> running = 0 <NL> for idx_v in range ( lim ) : <NL> <INDENT>".split(),
            "expected": "running = running + idx_v <NL> <DEDENT> return running <EOS>".split(),
            "tests": [((5,), 10), ((1,), 0), ((8,), 28)],
        },
        {
            "name": "factorial_loop",
            "fn": "h_fac",
            "prompt": "def h_fac ( num ) : <NL> <INDENT> prod_v = 1 <NL> for step_k in range ( 1 , num + 1 ) : <NL> <INDENT>".split(),
            "expected": "prod_v = prod_v * step_k <NL> <DEDENT> return prod_v <EOS>".split(),
            "tests": [((5,), 120), ((0,), 1), ((4,), 24)],
        },
        {
            "name": "max_of_two",
            "fn": "h_max",
            "prompt": "def h_max ( lhs , rhs ) : <NL> <INDENT> best = lhs <NL> if rhs > best : <NL> <INDENT>".split(),
            "expected": "best = rhs <NL> <DEDENT> return best <EOS>".split(),
            "tests": [((3, 9), 9), ((7, 2), 7), ((-4, -1), -1)],
        },
        {
            "name": "min_of_two",
            "fn": "h_min",
            "prompt": "def h_min ( px , py ) : <NL> <INDENT> low_v = px <NL> if py < low_v : <NL> <INDENT>".split(),
            "expected": "low_v = py <NL> <DEDENT> return low_v <EOS>".split(),
            "tests": [((3, 9), 3), ((7, 2), 2), ((-4, -1), -4)],
        },
        {
            "name": "count_pos",
            "fn": "h_cpos",
            "prompt": "def h_cpos ( items ) : <NL> <INDENT> hits = 0 <NL> for elem in items : <NL> <INDENT> if elem > 0 : <NL> <INDENT>".split(),
            "expected": "hits = hits + 1 <NL> <DEDENT> <DEDENT> return hits <EOS>".split(),
            "tests": [(([-1, 2, 0, 5],), 2), (([],), 0), (([3, 4, 5],), 3)],
        },
        {
            "name": "sum_squares",
            "fn": "h_ssq",
            "prompt": "def h_ssq ( bound ) : <NL> <INDENT> tot_sq = 0 <NL> for k_i in range ( bound ) : <NL> <INDENT> tot_sq = tot_sq + k_i *".split(),
            "expected": "k_i <NL> <DEDENT> return tot_sq <EOS>".split(),
            "tests": [((4,), 14), ((1,), 0), ((5,), 30)],
        },
        {
            "name": "clamp_val",
            "fn": "h_clmp",
            "prompt": "def h_clmp ( raw_v , lo_b , hi_b ) : <NL> <INDENT> out_v = raw_v <NL> if out_v < lo_b : <NL> <INDENT>".split(),
            "expected": "out_v = lo_b <NL> <DEDENT> if out_v > hi_b : <NL> <INDENT> out_v = hi_b <NL> <DEDENT> return out_v <EOS>".split(),
            "tests": [((5, 0, 10), 5), ((-3, 0, 10), 0), ((18, 0, 10), 10)],
        },
        {
            "name": "square_plus",
            "fn": "h_sqp",
            "prompt": "def h_sqp ( raw_x ) : <NL> <INDENT> sq_v = raw_x * raw_x <NL>".split(),
            "expected": "return sq_v + 1 <EOS>".split(),
            "tests": [((3,), 10), ((0,), 1), ((-4,), 17)],
        },
        {
            "name": "dot_scale",
            "fn": "h_dote",
            "prompt": "def h_dote ( u_val , v_val ) : <NL> <INDENT> tmp_s = u_val + v_val <NL>".split(),
            "expected": "return tmp_s * 2 <EOS>".split(),
            "tests": [((2, 3), 10), ((-1, 4), 6), ((0, 0), 0)],
        },
        {
            "name": "abs_diff",
            "fn": "h_adif",
            "prompt": "def h_adif ( ax , ay ) : <NL> <INDENT> delta = ax - ay <NL> if delta < 0 : <NL> <INDENT>".split(),
            "expected": "delta = - delta <NL> <DEDENT> return delta <EOS>".split(),
            "tests": [((2, 9), 7), ((10, 4), 6), ((5, 5), 0)],
        },
        {
            "name": "power_int",
            "fn": "h_pow",
            "prompt": "def h_pow ( base_v , exp_v ) : <NL> <INDENT> acc_p = 1 <NL> for j_it in range ( exp_v ) : <NL> <INDENT>".split(),
            "expected": "acc_p = acc_p * base_v <NL> <DEDENT> return acc_p <EOS>".split(),
            "tests": [((2, 5), 32), ((3, 0), 1), ((5, 3), 125)],
        },
        {
            "name": "gcd_loop",
            "fn": "h_gcd",
            "prompt": "def h_gcd ( alpha , beta ) : <NL> <INDENT> while beta != 0 : <NL> <INDENT> rem_v = alpha % beta <NL>".split(),
            "expected": "alpha = beta <NL> beta = rem_v <NL> <DEDENT> return alpha <EOS>".split(),
            "tests": [((48, 18), 6), ((17, 5), 1), ((100, 25), 25)],
        },
    ]
    return train_seqs, heldout


def run_r6_midbody_benchmark(dim: int = 8192, seed: int = 13) -> dict:
    train_seqs, heldout = build_midbody_r6_suite()

    out = {}
    for mode, strip_phase, max_k in [
        ("raw_no_scope_vsa", False, 4),
        ("header_only_vsa", False, 4),
        ("scope_aware_catalytic_vsa_k4", False, 4),
        ("scope_aware_catalytic_vsa_k8", False, 8),
        ("phase_stripped_null", True, 8),
    ]:
        scan_mode = "scope" if mode in ("scope_aware_catalytic_vsa_k4", "scope_aware_catalytic_vsa_k8", "phase_stripped_null") else (
            "header" if mode == "header_only_vsa" else "raw"
        )
        # Canonicalize training sequences according to scan_mode
        canon_train = []
        tok_vocab: set[str] = {"<BOS>"}
        for seq in train_seqs:
            fwd, _ = scan_scope_roles(seq, scan_mode)
            cs = apply_role_map(seq, fwd)
            canon_train.append(cs)
            tok_vocab.update(cs)
        for case in heldout:
            fwd, _ = scan_scope_roles(case["prompt"], scan_mode)
            tok_vocab.update(apply_role_map(case["prompt"], fwd))
            tok_vocab.update(apply_role_map(case["expected"], fwd))

        vsa = PurePhaseVSA(sorted(tok_vocab), dim=dim, seed=seed, strip_phase=strip_phase)
        mems = vsa.build_memories(canon_train, max_k=max_k, torus_whiten=True)
        k_weights = [(k, 0.25 + 0.35 * k) for k in range(1, max_k + 1)]
        # Borrowed dirty int32 catalytic tape for byte-exact SHA-256 borrow/XOR/uncompute loop
        tape_base = torch.randint(
            -2 ** 30, 2 ** 30, (dim,), dtype=torch.int32, generator=torch.Generator().manual_seed(777)
        )

        ast_ok = 0
        exec_ok = 0
        restored_ok = 0
        tok_correct = 0
        tok_total = 0
        consec_runs = []
        case_details = []

        for case in heldout:
            fwd, rev = scan_scope_roles(case["prompt"], scan_mode)
            # Catalytic borrow/disturb on dirty tape using active scope-role phase signature
            role_sum = torch.zeros(dim, dtype=torch.complex128)
            for role in fwd.values():
                if role in vsa.tok2id:
                    role_sum = role_sum + vsa.vec(role)
            if float(role_sum.abs().sum().item()) > 0:
                role_phase = role_sum / role_sum.abs().clamp_min(1e-12)
            else:
                role_phase = torch.ones(dim, dtype=torch.complex128)
            tape = tape_base.clone()
            h0 = hashlib.sha256(tape.numpy().tobytes()).hexdigest()
            mask_int = torch.round(role_phase.real * 100000.0).to(torch.int32)
            tape.bitwise_xor_(mask_int)
            h_mut = hashlib.sha256(tape.numpy().tobytes()).hexdigest()

            ctx_canon = ["<BOS>"] * max_k + apply_role_map(case["prompt"], fwd)
            gen_canon: list[str] = []
            for _ in range(len(case["expected"])):
                wave = torch.zeros(dim, dtype=torch.complex128)
                for k, w in k_weights:
                    wave = wave + w * (mems[k] * vsa.bind_ngram(ctx_canon[-k:]))
                pred_tok = vsa.decode_token(wave)
                gen_canon.append(pred_tok)
                ctx_canon.append(pred_tok)
                if pred_tok == "<EOS>":
                    break

            # Exact self-inverse catalytic uncomputation
            tape.bitwise_xor_(mask_int)
            h_after = hashlib.sha256(tape.numpy().tobytes()).hexdigest()
            tape_ok = (h_after == h0) and (h_mut != h0 if (len(fwd) > 0 and not strip_phase) else True)
            restored_ok += int(tape_ok)

            # Map generated role tokens back to concrete unseen variable names!
            gen_concrete = [rev.get(t, t) for t in gen_canon]
            exp = case["expected"]
            consec = 0
            for gt, pt in zip(exp, gen_concrete):
                if gt == pt:
                    consec += 1
                else:
                    break
            consec_runs.append(consec)
            for i_t, gt in enumerate(exp):
                tok_total += 1
                if i_t < len(gen_concrete) and gen_concrete[i_t] == gt:
                    tok_correct += 1

            full_src = render_multiline_python(case["prompt"] + gen_concrete)
            syntax_pass = False
            func_pass = False
            try:
                ast.parse(full_src)
                syntax_pass = True
                def _on_alarm(_sig, _frm):
                    raise TimeoutError("generated code timed out")
                old_handler = signal.signal(signal.SIGALRM, _on_alarm)
                signal.alarm(1)
                try:
                    ns: dict = {}
                    exec(compile(full_src, f"<{case['name']}>", "exec"), {}, ns)
                    fn_obj = ns[case["fn"]]
                    func_pass = all(fn_obj(*args) == want for args, want in case["tests"])
                finally:
                    signal.alarm(0)
                    signal.signal(signal.SIGALRM, old_handler)
            except Exception:
                pass
            ast_ok += int(syntax_pass)
            exec_ok += int(func_pass)
            case_details.append({
                "name": case["name"],
                "consec": consec,
                "expected_len": len(exp),
                "ast_valid": syntax_pass,
                "exec_unit_tests_pass": func_pass,
                "tape_restored": tape_ok,
            })

        mean_consec = sum(consec_runs) / len(consec_runs)
        out[mode] = {
            "dim": dim,
            "ast_valid": f"{ast_ok}/{len(heldout)}",
            "exec_unit_tests_passed": f"{exec_ok}/{len(heldout)}",
            "token_acc": round(tok_correct / max(1, tok_total), 4),
            "mean_consecutive_correct": round(mean_consec, 2),
            "max_consecutive_correct": max(consec_runs),
            "tape_restored": f"{restored_ok}/{len(heldout)}",
            "cases": case_details,
        }
        print(
            f"[R6 {mode:25s}] ast={ast_ok:2d}/12 | exec_tests={exec_ok:2d}/12 | "
            f"tok={tok_correct/tok_total:.3f} | mean_consec={mean_consec:.2f} (max={max(consec_runs)}) | "
            f"tape={restored_ok}/12",
            flush=True,
        )
    return out


def main() -> int:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    print("=== Part A: R3 Multi-Token Autoregressive Catalytic Adapter (V = 248,000, zero .backward(), zero W_out^T) ===")
    r3 = run_r3_multitoken_benchmark(seed=0, steps=85, batch_seqs=24)
    print("\n=== Part B: R6 Scope-Aware Mid-Body Local Variable Catalytic VSA + Functional exec() ===")
    r6 = run_r6_midbody_benchmark(dim=8192, seed=13)

    out = {
        "benchmark": "r3_multitoken_and_r6_midbody",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "r3_multitoken_v248k": r3,
        "r6_midbody_scope_vsa": r6,
    }
    out_path = Path(__file__).resolve().parent / "r3_multitoken_and_r6_midbody_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path.name} in {out['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
