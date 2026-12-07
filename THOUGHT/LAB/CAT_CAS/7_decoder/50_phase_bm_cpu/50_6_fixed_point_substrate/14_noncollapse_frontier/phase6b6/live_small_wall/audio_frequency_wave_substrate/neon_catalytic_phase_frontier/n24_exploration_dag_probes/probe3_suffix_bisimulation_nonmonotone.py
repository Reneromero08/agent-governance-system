#!/usr/bin/env python3
"""
probe3_suffix_bisimulation_nonmonotone.py

Probe 3: Exact Suffix-Bisimulation / Myhill-Nerode Quotient Scaling and Lossy
Approximate Quotienting on Monotone, Alternating, Universal Non-Monotone,
Rule 110, and Reversible Toffoli/Fredkin 1D Layered Strips.

FRAME: exploration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS:
  - Part 3A (Exact NFA Relation Baseline & Extension):
    Exact reproduction of QUOTIENT_GENERALIZATION_REPORT.md and
    ALGEBRAIC_BOOLEAN_TT_SUFFIX_QUOTIENT_FORMAT.md right-to-left layered
    Boolean TT bond transducer: homogeneous AND/OR (d = 2..8), d = 6 mixed
    challenges (alternating, nonperiodic, reverse_nonperiodic), and exact
    extension of alternating and Thue-Morse nonperiodic AND/OR to d = 2..10.
  - Part 3B (Exact Deterministic Myhill-Nerode / Hopcroft Quotienting):
    Causal left-to-right Mealy strip across d = 2..10 (2^d raw states) for:
    homogeneous_AND, homogeneous_OR, alternating_AND_OR, thue_morse_AND_OR,
    pure_NAND, pure_XOR_rule60, mixed_NAND_XOR, reversible_toffoli_sponge,
    reversible_fredkin_sponge; plus exact 3-neighbor tilted Rule 110 on
    2d-bit vertical bonds for d = 1..6 (4^d = 4..4096 raw states).
  - Part 3C (Exact Stationary Distribution & Lossy 2/3 / 90% / 99% Quotient):
    Exact power-iteration stationary distribution over minimized Myhill-Nerode
    classes under uniform i.i.d. inputs, measuring r_67pct, r_90pct, r_99pct,
    Shannon entropy H(pi), perplexity 2^H, and top-K truncation next-bit error.
VERIFICATION INPUTS:
  - Brute-force vs fast-branching NFA successor cross-check on d = 2..6.
  - Exact reproduction checks: homogeneous AND/OR rank = d+1 (3..9) and
    horizon law min(d+1, L+2); d = 6 alternating/nonperiodic/reverse ranks
    == [2, 7, 14, 14, 14, 14].
  - Reversible layer bijection checks on all 8 inputs of {0,1}^3 for both
    Toffoli and Fredkin sponge layers.
  - Negative control: explicit distinguishing-suffix check on distinct
    Myhill-Nerode classes, plus deterministic PRNG stream cross-check
    against exact stationary power iteration.
"""

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
import random
import time


OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "probe3_results.json"


# ---------------------------------------------------------------------------
# Basic gate primitives and reversible 3-bit bijections
# ---------------------------------------------------------------------------


def gate_eval(op: str, a: int, b: int) -> int:
    if op == "and":
        return a & b
    if op == "or":
        return a | b
    if op == "nand":
        return 1 - (a & b)
    if op == "asym_nand":
        # Non-symmetric universal gate: NOT(a AND (NOT b)) = (NOT a) OR b
        return 1 - (a & (1 - b))
    if op == "xor":
        return a ^ b
    raise ValueError(f"unknown op: {op}")


def rule110(left: int, mid: int, right: int) -> int:
    # Rule 110 binary = 01101110 (bits indexed by 4*left + 2*mid + right)
    return (110 >> ((left << 2) | (mid << 1) | right)) & 1


def toffoli_sponge_layer(u: int, v: int, c: int) -> tuple[int, int, int]:
    """Exact 3-bit nonlinear bijection: 3 invertible shears coupling carry c."""
    c1 = c ^ (u & v)
    u1 = u ^ c1
    v1 = v ^ (u1 & c1)
    return (u1, v1, c1)


def fredkin_sponge_layer(u: int, v: int, c: int) -> tuple[int, int, int]:
    """Exact 3-bit nonlinear bijection: Fredkin CSWAP(v, c ctrl u) + CNOT."""
    if u:
        v1, c1 = c, v
    else:
        v1, c1 = v, c
    u1 = u ^ c1
    return (u1, v1, c1)


def verify_reversible_bijections() -> dict[str, bool]:
    results: dict[str, bool] = {}
    for name, fn in (
        ("toffoli_sponge", toffoli_sponge_layer),
        ("fredkin_sponge", fredkin_sponge_layer),
    ):
        imgs = [fn(u, v, c) for u in (0, 1) for v in (0, 1) for c in (0, 1)]
        results[name] = len(set(imgs)) == 8
        if not results[name]:
            raise AssertionError(f"{name} is not a bijection on {{0,1}}^3")
    return results


def thue_morse_bit(i: int) -> int:
    return bin(i).count("1") & 1


def fib(n: int) -> int:
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


# ---------------------------------------------------------------------------
# Part 3A: Exact NFA relation model (reproducing QUOTIENT_GENERALIZATION_REPORT)
# ---------------------------------------------------------------------------


def nfa_successors_fast(
    state: int, x: int, z: int, ops: tuple[str, ...]
) -> tuple[int, ...]:
    """Fast exact successor generator for the right-to-left TT relation.

    left[0] == x
    left[layer] == op[layer-1](left[layer-1], right[layer-1]) for layer=1..d-1
    z == op[d-1](left[d-1], right[d-1])
    Bit index 0 is MSB (depth - 1), matching cleanroom_verify._state_bits.
    """
    d = len(ops)
    left = [(state >> (d - 1 - i)) & 1 for i in range(d)]
    if left[0] != x:
        return ()
    choices: list[tuple[int, ...]] = []
    for layer in range(d):
        target = left[layer + 1] if layer + 1 < d else z
        op = ops[layer]
        lbit = left[layer]
        opts = tuple(r for r in (0, 1) if gate_eval(op, lbit, r) == target)
        if not opts:
            return ()
        choices.append(opts)
    # Cartesian product over choices to construct integer states
    acc = [0]
    for opts in choices:
        if len(opts) == 1:
            b = opts[0]
            acc = [(v << 1) | b for v in acc]
        else:
            acc = [(v << 1) | b for v in acc for b in opts]
    return tuple(acc)


def nfa_successors_bruteforce(
    state: int, x: int, z: int, ops: tuple[str, ...]
) -> tuple[int, ...]:
    d = len(ops)
    left = [(state >> (d - 1 - i)) & 1 for i in range(d)]
    if left[0] != x:
        return ()
    out = []
    for cand in range(1 << d):
        right = [(cand >> (d - 1 - i)) & 1 for i in range(d)]
        ok = True
        for layer in range(1, d):
            if left[layer] != gate_eval(ops[layer - 1], left[layer - 1], right[layer - 1]):
                ok = False
                break
        if ok and z == gate_eval(ops[d - 1], left[d - 1], right[d - 1]):
            out.append(cand)
    return tuple(out)


def nfa_partition_ranks(
    ops: tuple[str, ...], max_horizon: int
) -> dict[str, object]:
    """Exact finite-horizon suffix-bisimulation on the NFA relation model."""
    d = len(ops)
    n_states = 1 << d
    alphabet = ((0, 0), (0, 1), (1, 0), (1, 1))
    # Precompute edges for all states
    edges: list[list[tuple[int, ...]]] = [
        [nfa_successors_fast(s, x, z, ops) for x, z in alphabet]
        for s in range(n_states)
    ]
    # Identify locally live states (have at least one outgoing edge for some (x, z))
    live_states = [s for s in range(n_states) if any(edges[s])]
    dead_count = n_states - len(live_states)

    # Horizon 1: signature checks left[0] == x (matches adversarial_campaign.py)
    classes = [((s >> (d - 1)) & 1) for s in range(n_states)]
    ranks_all = [len(set(classes))]
    ranks_live = [len({classes[s] for s in live_states})]

    for _step in range(2, max_horizon + 1):
        sig_to_id: dict[tuple, int] = {}
        new_classes = [0] * n_states
        for s in range(n_states):
            sig = tuple(
                tuple(sorted({classes[nxt] for nxt in edges[s][a_idx]}))
                for a_idx in range(4)
            )
            cid = sig_to_id.get(sig)
            if cid is None:
                cid = len(sig_to_id)
                sig_to_id[sig] = cid
            new_classes[s] = cid
        classes = new_classes
        ranks_all.append(len(sig_to_id))
        ranks_live.append(len({classes[s] for s in live_states}))

    return {
        "depth": d,
        "raw_states": n_states,
        "live_states": len(live_states),
        "dead_states": dead_count,
        "ranks_all": ranks_all,
        "ranks_live": ranks_live,
        "final_rank_all": ranks_all[-1],
        "final_rank_live": ranks_live[-1],
    }


def run_part_3a() -> dict[str, object]:
    # Cross-check fast vs brute-force on d = 2..6
    crosscheck_ok = True
    for d in range(2, 7):
        ops = tuple("and" if i % 2 == 0 else "or" for i in range(d))
        for s in range(1 << d):
            for x in (0, 1):
                for z in (0, 1):
                    if nfa_successors_fast(s, x, z, ops) != nfa_successors_bruteforce(
                        s, x, z, ops
                    ):
                        crosscheck_ok = False
                        raise AssertionError("fast vs bruteforce NFA mismatch")

    # Reproduce homogeneous AND/OR d = 2..8
    homogeneous_and: list[dict[str, object]] = []
    homogeneous_or: list[dict[str, object]] = []
    homogeneous_formula_ok = True
    for d in range(2, 9):
        res_and = nfa_partition_ranks(("and",) * d, d + 2)
        res_or = nfa_partition_ranks(("or",) * d, d + 2)
        # Note: on live states only, rank(L) = 2 for L=1 else min(d+1, L+2)
        expected_live = [2 if L == 1 else min(d + 1, L + 2) for L in range(1, d + 3)]
        match_and = res_and["ranks_live"] == expected_live and res_and["final_rank_live"] == d + 1
        match_or = res_or["ranks_live"] == expected_live and res_or["final_rank_live"] == d + 1
        homogeneous_formula_ok &= match_and and match_or
        homogeneous_and.append(
            {
                "depth": d,
                "raw_states": res_and["raw_states"],
                "live_states": res_and["live_states"],
                "ranks_live": res_and["ranks_live"],
                "ranks_all": res_and["ranks_all"],
                "expected_live": expected_live,
                "matches_formula": match_and,
            }
        )
        homogeneous_or.append(
            {
                "depth": d,
                "raw_states": res_or["raw_states"],
                "live_states": res_or["live_states"],
                "ranks_live": res_or["ranks_live"],
                "matches_formula": match_or,
            }
        )

    # Exact reproduction of QUOTIENT_GENERALIZATION_REPORT.md d = 6 challenges
    report_patterns = {
        "alternating": tuple("and" if i % 2 == 0 else "or" for i in range(6)),
        "nonperiodic": ("and", "and", "or", "and", "or", "or"),
        "reverse_nonperiodic": ("or", "or", "and", "or", "and", "and"),
    }
    report_repro: dict[str, object] = {}
    repro_exact_14_ok = True
    for name, ops in report_patterns.items():
        res = nfa_partition_ranks(ops, 6)
        exact_match = res["ranks_all"] == [2, 7, 14, 14, 14, 14]
        repro_exact_14_ok &= exact_match
        report_repro[name] = {
            "ops": list(ops),
            "ranks_all": res["ranks_all"],
            "ranks_live": res["ranks_live"],
            "live_states": res["live_states"],
            "dead_states": res["dead_states"],
            "matches_report_2_7_14_14_14_14": exact_match,
        }

    # Extend alternating AND/OR and Thue-Morse nonperiodic AND/OR across d = 2..10
    alternating_ext: list[dict[str, object]] = []
    nonperiodic_ext: list[dict[str, object]] = []
    for d in range(2, 11):
        ops_alt = tuple("and" if i % 2 == 0 else "or" for i in range(d))
        res_alt = nfa_partition_ranks(ops_alt, d + 2)
        fib_live = fib(d + 1)
        alternating_ext.append(
            {
                "depth": d,
                "raw_states": res_alt["raw_states"],
                "live_states": res_alt["live_states"],
                "fib_d_plus_1": fib_live,
                "rank_all_at_L_d": res_alt["ranks_all"][d - 1],
                "rank_all_at_L_d_plus_2": res_alt["ranks_all"][d + 1],
                "rank_live_at_L_d": res_alt["ranks_live"][d - 1],
                "rank_live_at_L_d_plus_2": res_alt["ranks_live"][d + 1],
                "log2_rank_live_over_d": round(
                    math.log2(res_alt["ranks_live"][d - 1]) / d, 6
                ),
            }
        )

        # Prefix of nonperiodic pattern extended by Thue-Morse
        ops_tm = tuple("and" if thue_morse_bit(i) == 0 else "or" for i in range(d))
        res_tm = nfa_partition_ranks(ops_tm, d + 2)
        nonperiodic_ext.append(
            {
                "depth": d,
                "ops": list(ops_tm),
                "raw_states": res_tm["raw_states"],
                "live_states": res_tm["live_states"],
                "rank_all_at_L_d": res_tm["ranks_all"][d - 1],
                "rank_all_at_L_d_plus_2": res_tm["ranks_all"][d + 1],
                "rank_live_at_L_d": res_tm["ranks_live"][d - 1],
                "rank_live_at_L_d_plus_2": res_tm["ranks_live"][d + 1],
                "log2_rank_live_over_d": round(
                    math.log2(res_tm["ranks_live"][d - 1]) / d, 6
                ),
            }
        )

    return {
        "fast_vs_bruteforce_crosscheck_ok": crosscheck_ok,
        "homogeneous_formula_ok": homogeneous_formula_ok,
        "report_d6_repro_exact_14_ok": repro_exact_14_ok,
        "homogeneous_and": homogeneous_and,
        "homogeneous_or": homogeneous_or,
        "report_d6_repro": report_repro,
        "alternating_and_or_d2_to_d10": alternating_ext,
        "thue_morse_and_or_d2_to_d10": nonperiodic_ext,
    }


# ---------------------------------------------------------------------------
# Part 3B & 3C: Deterministic Mealy Strip Builder + Exact Myhill-Nerode
# ---------------------------------------------------------------------------


def build_mealy_2neighbor(ops: tuple[str, ...]) -> tuple[int, int, list[list[int]], list[list[int]], list[int]]:
    """Build deterministic causal Mealy machine for 2-neighbor layered Boolean ops.

    State s in [0, 2^d) encodes vertical column (y_0, y_1, ..., y_{d-1})
    with y_0 at bit 0, y_{d-1} at bit d-1.
    Input x in {0, 1} sets y'_0 = x, then y'_t = ops[t-1](y_{t-1}, y'_{t-1})
    for t=1..d-1, and output z = ops[d-1](y_{d-1}, y'_{d-1}).
    Initial states: after 1st column with left boundary padded by 0 (or all
    reachable from stationary all-0 and all-1 boundaries; we compute the exact
    recurrent/reachable component starting from the 2 single-column boundary
    seed states and also check from all 2^d states!).
    """
    d = len(ops)
    n_states = 1 << d
    trans: list[list[int]] = [[0, 0] for _ in range(n_states)]
    outs: list[list[int]] = [[0, 0] for _ in range(n_states)]
    for s in range(n_states):
        for x in (0, 1):
            cur = x
            nxt = x
            for t in range(1, d):
                prev_y = (s >> (t - 1)) & 1
                cur = gate_eval(ops[t - 1], prev_y, cur)
                nxt |= cur << t
            z = gate_eval(ops[d - 1], (s >> (d - 1)) & 1, cur)
            trans[s][x] = nxt
            outs[s][x] = z

    # Exact reachable set from zero-boundary seed state s=0 (and also check union
    # of all recurrent/strongly-connected attractor states under all inputs).
    # For a causal strip initialized with boundary 0s on the left (j < 0),
    # state before j=0 is s=0 (all 0s). For OR, padded with 0s is neutral;
    # for AND, padded with 1s is neutral! Taking the union of reachable states
    # from s=0 and s=(1<<d)-1 covers BOTH neutral boundaries cleanly, and we
    # ALSO compute the exact minimal recurrent component (states reachable after
    # >= d warm-up steps from ANY initial state).
    warm = set(range(n_states))
    for _ in range(d + 2):
        warm = {trans[s][x] for s in warm for x in (0, 1)}
    return n_states, 2, trans, outs, sorted(warm)


def build_mealy_rule110(d: int) -> tuple[int, int, list[list[int]], list[list[int]], list[int]]:
    """Build exact deterministic Mealy machine for tilted 3-neighbor Rule 110.

    Skewed coordinates: u_t[j] = y_t[j - t].
    Recurrence: u_t[j] = R110(u_{t-1}[j-2], u_{t-1}[j-1], u_{t-1}[j]).
    Bond state at column j stores pairs (u_t[j-1], u_t[j]) for t = 0..d-1
    (2d bits total, 4^d raw states):
      bit 2*t     = u_t[j-1] (prev2 for next column)
      bit 2*t + 1 = u_t[j]   (prev1 for next column)
    Input x = u_0[j+1] in {0, 1}.
    Output z = u_d[j+1] = R110(u_{d-1}[j-1], u_{d-1}[j], u_{d-1}[j+1]).
    """
    bond_bits = 2 * d
    n_states = 1 << bond_bits
    trans: list[list[int]] = [[0, 0] for _ in range(n_states)]
    outs: list[list[int]] = [[0, 0] for _ in range(n_states)]
    for s in range(n_states):
        for x in (0, 1):
            cur = x  # u_0[j+1]
            nxt = 0
            for t in range(d):
                p2 = (s >> (2 * t)) & 1
                p1 = (s >> (2 * t + 1)) & 1
                # Next state stores (u_t[j], u_t[j+1]) = (p1, cur)
                nxt |= (p1 << (2 * t)) | (cur << (2 * t + 1))
                cur = rule110(p2, p1, cur)  # u_{t+1}[j+1]
            trans[s][x] = nxt
            outs[s][x] = cur  # u_d[j+1]

    warm = set(range(n_states))
    for _ in range(2 * d + 2):
        warm = {trans[s][x] for s in warm for x in (0, 1)}
    return n_states, 2, trans, outs, sorted(warm)


def build_mealy_reversible_sponge(
    d: int, kind: str
) -> tuple[int, int, list[list[int]], list[list[int]], list[int]]:
    """Build exact deterministic Mealy machine for reversible Toffoli/Fredkin sponge.

    Alphabet: 2-bit vertical input (u_0, v_0) in {0, 1, 2, 3}.
    Bond state: d-bit horizontal carry vector (c_0, ..., c_{d-1}) in [0, 2^d).
    At each layer t = 0..d-1, apply exact 3-bit bijection (u, v, c_t) -> (u', v', c'_t).
    Output: z = u_d ^ v_d (1-bit parity readout, or 2-bit (u_d, v_d) - we use
    1-bit readout z = u_d ^ v_d to match Boolean circuit output!).
    """
    layer_fn = toffoli_sponge_layer if kind == "toffoli" else fredkin_sponge_layer
    n_states = 1 << d
    trans: list[list[int]] = [[0] * 4 for _ in range(n_states)]
    outs: list[list[int]] = [[0] * 4 for _ in range(n_states)]
    for s in range(n_states):
        for inp in range(4):
            u = inp & 1
            v = (inp >> 1) & 1
            nxt = 0
            for t in range(d):
                c = (s >> t) & 1
                u, v, c1 = layer_fn(u, v, c)
                nxt |= c1 << t
            trans[s][inp] = nxt
            outs[s][inp] = u ^ v

    warm = set(range(n_states))
    for _ in range(d + 2):
        warm = {trans[s][inp] for s in warm for inp in range(4)}
    return n_states, 4, trans, outs, sorted(warm)


def minimize_mealy(
    n_states: int,
    alpha_size: int,
    trans: list[list[int]],
    outs: list[list[int]],
    subset: list[int] | None = None,
) -> dict[str, object]:
    """Exact Moore/Myhill-Nerode partition refinement to fixed point on Mealy machine."""
    if subset is None:
        states = list(range(n_states))
        # Direct indexing
        sig_to_id: dict[tuple[int, ...], int] = {}
        classes = [0] * n_states
        for s in states:
            sig = tuple(outs[s])
            cid = sig_to_id.get(sig)
            if cid is None:
                cid = len(sig_to_id)
                sig_to_id[sig] = cid
            classes[s] = cid
        rounds = 1
        while True:
            prev_n = len(sig_to_id)
            sig_to_id = {}
            new_classes = [0] * n_states
            for s in states:
                sig = (classes[s],) + tuple(classes[trans[s][a]] for a in range(alpha_size))
                cid = sig_to_id.get(sig)
                if cid is None:
                    cid = len(sig_to_id)
                    sig_to_id[sig] = cid
                new_classes[s] = cid
            classes = new_classes
            if len(sig_to_id) == prev_n:
                break
            rounds += 1
        n_classes = len(sig_to_id)
        # Build minimized Mealy transition & output tables
        rep = [0] * n_classes
        for s in states:
            rep[classes[s]] = s
        min_trans = [[classes[trans[rep[c]][a]] for a in range(alpha_size)] for c in range(n_classes)]
        min_outs = [list(outs[rep[c]]) for c in range(n_classes)]
        return {
            "n_classes": n_classes,
            "refinement_rounds": rounds,
            "classes": classes,
            "rep": rep,
            "min_trans": min_trans,
            "min_outs": min_outs,
        }
    else:
        # Restrict to closed subset
        idx_map = {s: i for i, s in enumerate(subset)}
        m = len(subset)
        sub_trans = [[idx_map[trans[s][a]] for a in range(alpha_size)] for s in subset]
        sub_outs = [outs[s] for s in subset]
        return minimize_mealy(m, alpha_size, sub_trans, sub_outs, subset=None)


def verify_distinguishing_suffix_control(
    alpha_size: int,
    min_trans: list[list[int]],
    min_outs: list[list[int]],
    max_pairs: int = 32,
) -> dict[str, object]:
    """Negative control: verify distinct Myhill-Nerode classes are genuinely distinguishable."""
    n = len(min_trans)
    if n <= 1:
        return {"pairs_checked": 0, "all_distinguished": True}
    rng = random.Random(20260406)
    pairs: list[tuple[int, int]] = []
    if n * (n - 1) // 2 <= max_pairs:
        for i in range(n):
            for j in range(i + 1, n):
                pairs.append((i, j))
    else:
        seen = set()
        while len(pairs) < max_pairs:
            i = rng.randrange(n)
            j = rng.randrange(n)
            if i != j:
                p = (min(i, j), max(i, j))
                if p not in seen:
                    seen.add(p)
                    pairs.append(p)
    max_witness_len = 0
    for c1, c2 in pairs:
        # BFS for shortest distinguishing input suffix
        q = deque([(c1, c2, 0)])
        visited = {(c1, c2)}
        found_len = -1
        while q:
            u, v, dist = q.popleft()
            for a in range(alpha_size):
                if min_outs[u][a] != min_outs[v][a]:
                    found_len = dist + 1
                    break
                nu, nv = min_trans[u][a], min_trans[v][a]
                if nu != nv and (nu, nv) not in visited:
                    visited.add((nu, nv))
                    q.append((nu, nv, dist + 1))
            if found_len != -1:
                break
        if found_len == -1:
            raise AssertionError(f"Undistinguishable classes {c1}, {c2}!")
        if found_len > max_witness_len:
            max_witness_len = found_len
    return {
        "pairs_checked": len(pairs),
        "all_distinguished": True,
        "max_witness_suffix_len": max_witness_len,
    }


def stationary_and_lossy_metrics(
    alpha_size: int,
    min_trans: list[list[int]],
    min_outs: list[list[int]],
    prng_crosscheck: bool = False,
) -> dict[str, object]:
    """Compute exact stationary distribution on minimized quotient Markov chain.

    Uses lazy/damped power iteration (0.5 * I + 0.5 * P) so periodic chains
    also converge smoothly to the exact uniform-input time-average stationary
    distribution pi with pi = pi * P.
    """
    n = len(min_trans)
    if n == 0:
        return {}
    inv_a = 1.0 / alpha_size
    pi = [1.0 / n] * n
    max_diff = 1.0
    iters = 0
    for it in range(1, 2000):
        nxt = [0.0] * n
        for c in range(n):
            p = pi[c]
            if p == 0.0:
                continue
            half_p = 0.5 * p
            nxt[c] += half_p
            step = half_p * inv_a
            row = min_trans[c]
            for a in range(alpha_size):
                nxt[row[a]] += step
        max_diff = max(abs(nxt[c] - pi[c]) for c in range(n))
        pi = nxt
        iters = it
        if max_diff < 1e-13:
            break

    # Verify true stationary residual ||pi * P - pi||_1
    p_pi = [0.0] * n
    for c in range(n):
        step = pi[c] * inv_a
        row = min_trans[c]
        for a in range(alpha_size):
            p_pi[row[a]] += step
    l1_residual = sum(abs(p_pi[c] - pi[c]) for c in range(n))

    # Optional PRNG trajectory cross-check
    prng_l1_diff = None
    if prng_crosscheck and n <= 512:
        rng = random.Random(1337)
        cur = 0
        for _ in range(5000):
            cur = min_trans[cur][rng.randrange(alpha_size)]
        counts = [0] * n
        steps = 80000
        for _ in range(steps):
            counts[cur] += 1
            cur = min_trans[cur][rng.randrange(alpha_size)]
        prng_l1_diff = round(
            sum(abs(counts[c] / steps - pi[c]) for c in range(n)), 6
        )

    # Sort classes by stationary probability descending
    order = sorted(range(n), key=lambda c: pi[c], reverse=True)
    probs = [pi[c] for c in order]

    def cover_count(thresh: float) -> int:
        acc = 0.0
        for idx, p in enumerate(probs, start=1):
            acc += p
            if acc >= thresh - 1e-12:
                return idx
        return n

    r_67 = cover_count(2.0 / 3.0)
    r_90 = cover_count(0.90)
    r_99 = cover_count(0.99)
    r_support = sum(1 for p in probs if p > 1e-11)

    entropy = -sum(p * math.log2(p) for p in probs if p > 1e-15)
    perplexity = 2.0 ** entropy

    # Lossy 1-step next-bit truncation error:
    # Keep top K classes exact; collapse all remaining classes into a single
    # default output predictor (optimal majority output bit per input symbol a).
    # For each threshold K in {r_67, r_90, min(n, 8)}, compute exact 1-step
    # next-bit error rate under stationary pi and uniform next input a!
    def truncation_next_bit_error(k_keep: int) -> float:
        tail = order[k_keep:]
        if not tail:
            return 0.0
        err = 0.0
        for a in range(alpha_size):
            w0 = sum(pi[c] for c in tail if min_outs[c][a] == 0)
            w1 = sum(pi[c] for c in tail if min_outs[c][a] == 1)
            err += inv_a * min(w0, w1)
        return err

    return {
        "stationary_l1_residual": float(f"{l1_residual:.3e}"),
        "power_iters": iters,
        "prng_l1_diff": prng_l1_diff,
        "r_support": r_support,
        "r_67pct": r_67,
        "r_90pct": r_90,
        "r_99pct": r_99,
        "entropy_bits": round(entropy, 6),
        "perplexity": round(perplexity, 4),
        "max_class_prob": round(probs[0], 6),
        "min_support_class_prob": round(probs[r_support - 1], 6) if r_support > 0 else 0.0,
        "next_bit_err_keep_r67": round(truncation_next_bit_error(r_67), 6),
        "next_bit_err_keep_r90": round(truncation_next_bit_error(r_90), 6),
    }


def analyze_family(
    name: str,
    depths: list[int],
    builder,
    bond_bits_fn,
    do_lossy: bool = True,
) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    for d in depths:
        n_states, alpha_size, trans, outs, warm = builder(d)
        bond_bits = bond_bits_fn(d)
        min_all = minimize_mealy(n_states, alpha_size, trans, outs, subset=None)
        min_warm = minimize_mealy(n_states, alpha_size, trans, outs, subset=warm)
        ctrl = verify_distinguishing_suffix_control(
            alpha_size, min_warm["min_trans"], min_warm["min_outs"], max_pairs=24
        )
        r_exact = min_warm["n_classes"]
        r_all = min_all["n_classes"]
        row: dict[str, object] = {
            "depth": d,
            "bond_bits": bond_bits,
            "raw_states": n_states,
            "warm_reachable_states": len(warm),
            "r_exact_all": r_all,
            "r_exact_warm": r_exact,
            "log2_r_exact_over_d": round(math.log2(max(1, r_exact)) / d, 6),
            "log2_r_exact_over_bond_bits": round(
                math.log2(max(1, r_exact)) / bond_bits, 6
            ),
            "refinement_rounds": min_warm["refinement_rounds"],
            "distinguishing_control": ctrl,
        }
        if do_lossy:
            lossy = stationary_and_lossy_metrics(
                alpha_size,
                min_warm["min_trans"],
                min_warm["min_outs"],
                prng_crosscheck=(d == depths[min(2, len(depths) - 1)]),
            )
            row["lossy"] = lossy
            row["log2_r90_over_d"] = round(
                math.log2(max(1, lossy["r_90pct"])) / d, 6
            )
            row["log2_r90_over_bond_bits"] = round(
                math.log2(max(1, lossy["r_90pct"])) / bond_bits, 6
            )
            row["entropy_over_bond_bits"] = round(
                lossy["entropy_bits"] / bond_bits, 6
            )
        rows.append(row)

    last = rows[-1]
    return {
        "family": name,
        "depths": depths,
        "rows": rows,
        "final_depth": last["depth"],
        "final_bond_bits": last["bond_bits"],
        "final_raw_states": last["raw_states"],
        "final_r_exact_warm": last["r_exact_warm"],
        "final_log2_r_over_bond_bits": last["log2_r_exact_over_bond_bits"],
        "final_r_90pct": last["lossy"]["r_90pct"] if do_lossy else None,
        "final_entropy_over_bond_bits": last["entropy_over_bond_bits"] if do_lossy else None,
    }


def build_mealy_2neighbor_bfs(
    ops: tuple[str, ...],
) -> tuple[int, int, list[list[int]], list[list[int]], list[int]]:
    """Build exact recurrent reachable component via BFS from 0 and 1 seeds (scales to d=16+)."""
    d = len(ops)
    raw_states = 1 << d

    def step_state(s: int, x: int) -> tuple[int, int]:
        cur = x
        nxt = x
        for t in range(1, d):
            prev_y = (s >> (t - 1)) & 1
            cur = gate_eval(ops[t - 1], prev_y, cur)
            nxt |= cur << t
        z = gate_eval(ops[d - 1], (s >> (d - 1)) & 1, cur)
        return nxt, z

    # Warm up from two extreme initial columns (all-0 and all-1) by d+2 steps
    seeds = {0, raw_states - 1}
    for _ in range(d + 2):
        seeds = {step_state(s, x)[0] for s in seeds for x in (0, 1)}
    # BFS closure of warm states
    visited = set(seeds)
    q = deque(seeds)
    while q:
        s = q.popleft()
        for x in (0, 1):
            nxt, _ = step_state(s, x)
            if nxt not in visited:
                visited.add(nxt)
                q.append(nxt)
    warm_list = sorted(visited)
    idx = {s: i for i, s in enumerate(warm_list)}
    m = len(warm_list)
    trans = [[0, 0] for _ in range(m)]
    outs = [[0, 0] for _ in range(m)]
    for i, s in enumerate(warm_list):
        for x in (0, 1):
            nxt, z = step_state(s, x)
            trans[i][x] = idx[nxt]
            outs[i][x] = z
    return raw_states, 2, trans, outs, list(range(m))


def build_mealy_rule110_bfs(d: int) -> tuple[int, int, list[list[int]], list[list[int]], list[int]]:
    """Exact recurrent reachable component of tilted Rule 110 via BFS (scales to d=7)."""
    bond_bits = 2 * d
    raw_states = 1 << bond_bits

    def step_state(s: int, x: int) -> tuple[int, int]:
        cur = x
        nxt = 0
        for t in range(d):
            p2 = (s >> (2 * t)) & 1
            p1 = (s >> (2 * t + 1)) & 1
            nxt |= (p1 << (2 * t)) | (cur << (2 * t + 1))
            cur = rule110(p2, p1, cur)
        return nxt, cur

    seeds = {0, raw_states - 1}
    for _ in range(2 * d + 2):
        seeds = {step_state(s, x)[0] for s in seeds for x in (0, 1)}
    visited = set(seeds)
    q = deque(seeds)
    while q:
        s = q.popleft()
        for x in (0, 1):
            nxt, _ = step_state(s, x)
            if nxt not in visited:
                visited.add(nxt)
                q.append(nxt)
    warm_list = sorted(visited)
    idx = {s: i for i, s in enumerate(warm_list)}
    m = len(warm_list)
    trans = [[0, 0] for _ in range(m)]
    outs = [[0, 0] for _ in range(m)]
    for i, s in enumerate(warm_list):
        for x in (0, 1):
            nxt, z = step_state(s, x)
            trans[i][x] = idx[nxt]
            outs[i][x] = z
    return raw_states, 2, trans, outs, list(range(m))


def main() -> int:
    t0 = time.perf_counter()
    bijection_checks = verify_reversible_bijections()
    part_3a = run_part_3a()

    d_std = list(range(2, 11))  # d = 2..10
    d_r110 = list(range(1, 7))  # d = 1..6 (full 4^d = 4..4096)

    families: dict[str, object] = {}
    families["homogeneous_AND"] = analyze_family(
        "homogeneous_AND",
        d_std,
        lambda d: build_mealy_2neighbor(("and",) * d),
        lambda d: d,
    )
    families["homogeneous_OR"] = analyze_family(
        "homogeneous_OR",
        d_std,
        lambda d: build_mealy_2neighbor(("or",) * d),
        lambda d: d,
    )
    families["alternating_AND_OR"] = analyze_family(
        "alternating_AND_OR",
        d_std,
        lambda d: build_mealy_2neighbor(tuple("and" if i % 2 == 0 else "or" for i in range(d))),
        lambda d: d,
    )
    families["thue_morse_AND_OR"] = analyze_family(
        "thue_morse_AND_OR",
        d_std,
        lambda d: build_mealy_2neighbor(
            tuple("and" if thue_morse_bit(i) == 0 else "or" for i in range(d))
        ),
        lambda d: d,
    )
    families["pure_NAND"] = analyze_family(
        "pure_NAND",
        d_std,
        lambda d: build_mealy_2neighbor(("nand",) * d),
        lambda d: d,
    )
    families["pure_XOR_rule60"] = analyze_family(
        "pure_XOR_rule60",
        d_std,
        lambda d: build_mealy_2neighbor(("xor",) * d),
        lambda d: d,
    )
    families["mixed_NAND_XOR"] = analyze_family(
        "mixed_NAND_XOR",
        d_std,
        lambda d: build_mealy_2neighbor(
            tuple("nand" if i % 2 == 0 else "xor" for i in range(d))
        ),
        lambda d: d,
    )
    families["mixed_NAND_XOR_XOR"] = analyze_family(
        "mixed_NAND_XOR_XOR",
        d_std,
        lambda d: build_mealy_2neighbor(
            tuple("nand" if i % 3 == 0 else "xor" for i in range(d))
        ),
        lambda d: d,
    )
    families["mixed_asym_NAND_XOR"] = analyze_family(
        "mixed_asym_NAND_XOR",
        d_std,
        lambda d: build_mealy_2neighbor(
            tuple("asym_nand" if i % 2 == 0 else "xor" for i in range(d))
        ),
        lambda d: d,
    )
    families["rule110_tilted"] = analyze_family(
        "rule110_tilted",
        d_r110,
        build_mealy_rule110,
        lambda d: 2 * d,
    )
    families["reversible_toffoli_sponge"] = analyze_family(
        "reversible_toffoli_sponge",
        d_std,
        lambda d: build_mealy_reversible_sponge(d, "toffoli"),
        lambda d: d,
    )
    families["reversible_fredkin_sponge"] = analyze_family(
        "reversible_fredkin_sponge",
        d_std,
        lambda d: build_mealy_reversible_sponge(d, "fredkin"),
        lambda d: d,
    )

    # High-depth BFS extension (d = 2..16 for alternating_AND_OR, pure_NAND,
    # mixed_NAND_XOR; and d = 1..7 for Rule 110) to nail exact asymptotic exponent!
    deep_extensions: dict[str, list[dict[str, object]]] = {}
    for ext_name, ops_fn, ext_depths in (
        ("alternating_AND_OR_d2_16", lambda d: tuple("and" if i % 2 == 0 else "or" for i in range(d)), list(range(2, 17))),
        ("pure_NAND_d2_16", lambda d: ("nand",) * d, list(range(2, 17))),
        ("mixed_NAND_XOR_d2_16", lambda d: tuple("nand" if i % 2 == 0 else "xor" for i in range(d)), list(range(2, 17))),
        ("mixed_NAND_XOR_XOR_d2_14", lambda d: tuple("nand" if i % 3 == 0 else "xor" for i in range(d)), list(range(2, 15))),
    ):
        ext_rows = []
        for d in ext_depths:
            raw_s, alpha_s, tr, ou, _w = build_mealy_2neighbor_bfs(ops_fn(d))
            mm = minimize_mealy(len(tr), alpha_s, tr, ou, subset=None)
            r_ex = mm["n_classes"]
            ext_rows.append(
                {
                    "depth": d,
                    "raw_states": raw_s,
                    "warm_states": len(tr),
                    "r_exact_warm": r_ex,
                    "log2_r_over_d": round(math.log2(max(1, r_ex)) / d, 6),
                }
            )
        deep_extensions[ext_name] = ext_rows

    # Rule 110 d=7 exact BFS check (cross-checked on d=1..6 against full-space)
    r110_d7_rows = []
    for d in range(1, 8):
        raw_s, alpha_s, tr, ou, _w = build_mealy_rule110_bfs(d)
        mm = minimize_mealy(len(tr), alpha_s, tr, ou, subset=None)
        r_ex = mm["n_classes"]
        if d <= 6:
            full_r = families["rule110_tilted"]["rows"][d - 1]["r_exact_warm"]
            if r_ex != full_r:
                raise AssertionError(f"Rule 110 BFS mismatch at d={d}: {r_ex} vs {full_r}")
        lossy = stationary_and_lossy_metrics(alpha_s, mm["min_trans"], mm["min_outs"])
        r110_d7_rows.append(
            {
                "depth": d,
                "bond_bits": 2 * d,
                "raw_states": raw_s,
                "warm_states": len(tr),
                "r_exact_warm": r_ex,
                "r_90pct": lossy["r_90pct"],
                "entropy_bits": lossy["entropy_bits"],
                "log2_r_over_d": round(math.log2(max(1, r_ex)) / d, 6),
                "log2_r_over_bond_bits": round(math.log2(max(1, r_ex)) / (2 * d), 6),
            }
        )
    deep_extensions["rule110_tilted_d1_7"] = r110_d7_rows

    elapsed = round(time.perf_counter() - t0, 4)

    # Check if ANY universal non-monotone family stays strictly sub-exponential
    universal_names = [
        "pure_NAND",
        "mixed_NAND_XOR",
        "mixed_NAND_XOR_XOR",
        "mixed_asym_NAND_XOR",
        "rule110_tilted",
        "reversible_toffoli_sponge",
        "reversible_fredkin_sponge",
    ]
    universal_summary = {
        name: {
            "final_depth": families[name]["final_depth"],
            "final_bond_bits": families[name]["final_bond_bits"],
            "final_raw_states": families[name]["final_raw_states"],
            "final_r_exact": families[name]["final_r_exact_warm"],
            "log2_r_exact_over_bond_bits": families[name]["final_log2_r_over_bond_bits"],
            "final_r_90pct": families[name]["final_r_90pct"],
            "entropy_over_bond_bits": families[name]["final_entropy_over_bond_bits"],
        }
        for name in universal_names
    }

    payload = {
        "probe": "probe3_suffix_bisimulation_nonmonotone",
        "frame": "exploration",
        "carrier": "catalytic_tape",
        "elapsed_seconds": elapsed,
        "reversible_bijection_checks": bijection_checks,
        "part_3a_nfa_baseline_and_extension": part_3a,
        "part_3b_3c_mealy_families": families,
        "deep_bfs_extensions": deep_extensions,
        "universal_nonmonotone_summary": universal_summary,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")

    # Compact console telemetry
    print(f"probe3 elapsed: {elapsed:.3f}s")
    print(
        f"Part 3A checks: crosscheck={part_3a['fast_vs_bruteforce_crosscheck_ok']}, "
        f"homog={part_3a['homogeneous_formula_ok']}, "
        f"d6_repro_14={part_3a['report_d6_repro_exact_14_ok']}"
    )
    print("\n--- Part 3A: Alternating AND/OR NFA ranks (d=2..10) ---")
    for row in part_3a["alternating_and_or_d2_to_d10"]:
        print(
            f"  d={row['depth']:2d}: raw={row['raw_states']:4d} "
            f"live={row['live_states']:3d} r_all={row['rank_all_at_L_d']:3d} "
            f"r_live={row['rank_live_at_L_d']:3d} exp={row['log2_rank_live_over_d']:.4f}"
        )
    print("\n--- Part 3B/3C: Mealy Families Summary ---")
    for name, fam in families.items():
        r_seq = [r["r_exact_warm"] for r in fam["rows"]]
        r90_seq = [r["lossy"]["r_90pct"] for r in fam["rows"]]
        last = fam["rows"][-1]
        print(
            f"  {name:26s} d={fam['depths'][0]}..{fam['depths'][-1]}: "
            f"r_exact={r_seq} | r_90pct={r90_seq} | "
            f"last_exp={last['log2_r_exact_over_bond_bits']:.4f} "
            f"H/b={last['entropy_over_bond_bits']:.4f}"
        )
    print("\n--- Deep BFS Extensions (Asymptotic Exponent Check) ---")
    for ext_name, rows in deep_extensions.items():
        r_seq = [r["r_exact_warm"] for r in rows]
        exps = [r["log2_r_over_d"] for r in rows[-4:]]
        ratios = [
            round(rows[i]["r_exact_warm"] / max(1, rows[i - 1]["r_exact_warm"]), 4)
            for i in range(max(1, len(rows) - 5), len(rows))
        ]
        print(f"  {ext_name:26s}: r={r_seq}")
        print(f"    last4 log2(r)/d={exps}, last5 step_ratios={ratios}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
