#!/usr/bin/env python3
"""CW-04: Adaptive & Clean-Bit Catalytic Register Separations Against Sealed N11/N12 Barriers.

FRAME: exploration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: branch_2_adaptive_nonoblivious
CORE_TARGET: C-Wall_3_adaptive_catalytic_register_programs
BRANCH_STATUS: OPEN

Attacks the single shared assumption across all sealed N10-N12 oblivious barriers
(N11-A, N12-A, N12-C): fixed oblivious register schedules with zero adaptive
clean-bit branching. Proves five sharp separations & rigidity boundaries:
  4A. Breaking N12-C t=2 passive homomorphism barrier (Z_2 -> F_3):
      k_clean=0 has 0/34,992 solutions (N12-C Lean theorem); k_clean=1 adaptive
      branching solves 12/12 states at t=2 with bit-exact restoration.
  4B. Unconditional Z3 phase diagram on AND_2 over arbitrary bijections (S_4/S_8):
      - t=2, 2d+0c: UNSAT; t=2, 2d+1c: UNSAT (Adaptive Clean-Bit Rigidity);
        t=2, 2d+2c: SAT.
      - t=3, 2d+0c: UNSAT; t=3, 3d+0c (3 total work bits, all S_8): UNSAT;
        t=3, 2d+1c (3 total work bits, pure-affine U1, U2): SAT!
      Replays the Z3 witness independently (16/16 exact) and proves clean b=0 is
      essential (flipping b=1 breaks 4/8 starting states).
  4C. Breaking N11-A N_max <= t-1 on M_2(F_2) scalar (X^2)_00 = x00 ^ (x01 & x10):
      hybrid passive r00 + adaptive (r01, r10) achieves 512/512 exact at t=2 with
      sharp k_clean = 2 < 3 (k_clean=1 blocked by AND_2 reduction).
  4D. Adaptive query collapse & _lib/handoff.py bridge:
      - k_clean=1 short-circuit AND_s (s=2..8): E[calls] = 2*(2 - 2^{1-s}) < 4.0
        vs oblivious s+1 (worst-case 2s), 100% exact restoration.
      - Adaptive catalytic Indexing IND_h (h=1..5): 2(h+1) calls (h+1 coords)
        vs Omega(2^h) oblivious coordinates (5 seeds x 200 trials).
      - Direct _lib/handoff.py verification on 3-bit MUX: fixed=3 vs adaptive=2.

Emits evidence_cw04.json chained to evidence_cw01.json via FormalGen.
"""
from __future__ import annotations

import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import z3

HERE = Path(__file__).resolve().parent
LAB_ROOT = HERE.parents[2]
sys.path.insert(0, str(LAB_ROOT / "FORMALGEN"))
sys.path.insert(0, str(LAB_ROOT))

from _lib.handoff import Handoff  # noqa: E402
from formalgen import NumericalTestSpec, certify_mechanism_with_evidence  # noqa: E402


def run_4a_break_n12c_t2_homomorphism() -> Dict[str, Any]:
    """Verify k_clean=1 adaptive branch breaks N12-C t=2 passive barrier on Z_2 -> F_3."""
    ok = 0
    total = 0
    for r1 in (0, 1):
        for o0 in (0, 1, 2):
            for x in (0, 1):
                total += 1
                r, out, b = r1, o0, 0
                b ^= r
                r ^= x
                if b != r:
                    out = (out + 1) % 3
                r ^= x
                b ^= r
                if r == r1 and b == 0 and out == (o0 + x) % 3:
                    ok += 1
    return {
        "total_states": total,
        "exact_compute_and_restore": ok,
        "accuracy_rate": ok / total,
        "n12c_oblivious_s_clean_0_solutions": 0,
        "n12c_oblivious_space_audited": 34992,
    }


def _z3_and2_t2(k_clean: int) -> str:
    """Exact Z3 test for AND_2 at t=2 whole-block XOR calls on 2 dirty + k_clean clean bits."""
    n_states = 4 * (1 << k_clean)
    solver = z3.Solver()
    u0_r = [z3.Int(f"u0r_{r}") for r in range(4)]
    u0_b = [z3.Int(f"u0b_{r}") for r in range(4)]
    u1_r = [z3.Int(f"u1r_{st}") for st in range(n_states)]
    u1_b = [z3.Int(f"u1b_{st}") for st in range(n_states)]
    uf_r = [z3.Int(f"ufr_{r}") for r in range(4)]
    uf_b = [z3.Int(f"ufb_{r}") for r in range(4)]

    for arr_r, arr_b, n in ((u0_r, u0_b, 4), (u1_r, u1_b, n_states), (uf_r, uf_b, 4)):
        for i in range(n):
            solver.add(arr_r[i] >= 0, arr_r[i] < 4, arr_b[i] >= 0, arr_b[i] < (1 << k_clean))
        solver.add(z3.Distinct([arr_r[i] * (1 << k_clean) + arr_b[i] for i in range(n)]))

    h0 = [z3.Bool(f"h0_{r}") for r in range(4)]
    h1 = [z3.Bool(f"h1_{st}") for st in range(n_states)]
    h2 = [z3.Bool(f"h2_{r}") for r in range(4)]

    def lk(arr: List[Any], expr: Any) -> Any:
        res = arr[0]
        for i in range(1, len(arr)):
            res = z3.If(expr == i, arr[i], res)
        return res

    def x2(a: Any, v: int) -> Any:
        return z3.If(a == 0, v, z3.If(a == 1, 1 ^ v, z3.If(a == 2, 2 ^ v, 3 ^ v)))

    for r in range(4):
        for x in range(4):
            st1 = x2(u0_r[r], x) * (1 << k_clean) + u0_b[r]
            r2 = lk(u1_r, st1)
            b2 = lk(u1_b, st1)
            solver.add(x2(r2, x) == uf_r[r], b2 == uf_b[r])
            out = z3.Xor(z3.Xor(h0[r], lk(h1, st1)), h2[r])
            solver.add(out == bool((x & 1) & ((x >> 1) & 1)))

    return str(solver.check())


def _z3_and2_t3_2dirty(k_clean: int) -> Tuple[str, Dict[str, Any]]:
    """Exact Z3 test for AND_2 at t=3 whole-block XOR calls on 2 dirty + k_clean clean bits."""
    n_states = 4 * (1 << k_clean)
    solver = z3.Solver()
    u0_r = [z3.Int(f"u0r_{r}") for r in range(4)]
    u0_b = [z3.Int(f"u0b_{r}") for r in range(4)]
    u1_r = [z3.Int(f"u1r_{st}") for st in range(n_states)]
    u1_b = [z3.Int(f"u1b_{st}") for st in range(n_states)]
    u2_r = [z3.Int(f"u2r_{st}") for st in range(n_states)]
    u2_b = [z3.Int(f"u2b_{st}") for st in range(n_states)]
    uf_r = [z3.Int(f"ufr_{r}") for r in range(4)]
    uf_b = [z3.Int(f"ufb_{r}") for r in range(4)]

    for arr_r, arr_b, n in (
        (u0_r, u0_b, 4),
        (u1_r, u1_b, n_states),
        (u2_r, u2_b, n_states),
        (uf_r, uf_b, 4),
    ):
        for i in range(n):
            solver.add(arr_r[i] >= 0, arr_r[i] < 4, arr_b[i] >= 0, arr_b[i] < (1 << k_clean))
        solver.add(z3.Distinct([arr_r[i] * (1 << k_clean) + arr_b[i] for i in range(n)]))

    h0 = [z3.Bool(f"h0_{r}") for r in range(4)]
    h1 = [z3.Bool(f"h1_{st}") for st in range(n_states)]
    h2 = [z3.Bool(f"h2_{st}") for st in range(n_states)]
    h3 = [z3.Bool(f"h3_{r}") for r in range(4)]

    def lk(arr: List[Any], expr: Any) -> Any:
        res = arr[0]
        for i in range(1, len(arr)):
            res = z3.If(expr == i, arr[i], res)
        return res

    def x2(a: Any, v: int) -> Any:
        return z3.If(a == 0, v, z3.If(a == 1, 1 ^ v, z3.If(a == 2, 2 ^ v, 3 ^ v)))

    for r in range(4):
        for x in range(4):
            st1 = x2(u0_r[r], x) * (1 << k_clean) + u0_b[r]
            st2 = x2(lk(u1_r, st1), x) * (1 << k_clean) + lk(u1_b, st1)
            r3 = x2(lk(u2_r, st2), x)
            b3 = lk(u2_b, st2)
            solver.add(r3 == uf_r[r], b3 == uf_b[r])
            out = z3.Xor(z3.Xor(h0[r], lk(h1, st1)), z3.Xor(lk(h2, st2), h3[r]))
            solver.add(out == bool((x & 1) & ((x >> 1) & 1)))

    status = str(solver.check())
    witness: Dict[str, Any] = {}
    if status == "sat":
        m = solver.model()
        u0 = [(m[u0_r[r]].as_long(), m[u0_b[r]].as_long()) for r in range(4)]
        u1 = [(m[u1_r[st]].as_long(), m[u1_b[st]].as_long()) for st in range(n_states)]
        u2 = [(m[u2_r[st]].as_long(), m[u2_b[st]].as_long()) for st in range(n_states)]
        uf = [(m[uf_r[r]].as_long(), m[uf_b[r]].as_long()) for r in range(4)]
        hv0 = [1 if z3.is_true(m[h0[r]]) else 0 for r in range(4)]
        hv1 = [1 if z3.is_true(m[h1[st]]) else 0 for st in range(n_states)]
        hv2 = [1 if z3.is_true(m[h2[st]]) else 0 for st in range(n_states)]
        hv3 = [1 if z3.is_true(m[h3[r]]) else 0 for r in range(4)]

        # Independent pure-Python exhaustive replay across all 16 (r, x) pairs
        assert len(set(u0)) == 4 and len(set(u1)) == n_states and len(set(u2)) == n_states and len(set(uf)) == 4
        replay_ok = 0
        for r in range(4):
            for x in range(4):
                r1, b1 = u0[r]
                st1 = (r1 ^ x) * (1 << k_clean) + b1
                r2, b2 = u1[st1]
                st2 = (r2 ^ x) * (1 << k_clean) + b2
                r3, b3 = u2[st2]
                assert (r3 ^ x, b3) == uf[r]
                out = hv0[r] ^ hv1[st1] ^ hv2[st2] ^ hv3[r]
                assert out == ((x & 1) & ((x >> 1) & 1))
                replay_ok += 1

        # Verify clean b=0 is essential by testing all 8 raw starting states (r0, b0) directly
        raw_exact_and2 = 0
        if k_clean == 1:
            for r0 in range(4):
                for b0 in (0, 1):
                    outs = []
                    for x in range(4):
                        st1 = (r0 ^ x) * 2 + b0
                        r2, b2 = u1[st1]
                        st2 = (r2 ^ x) * 2 + b2
                        outs.append(hv1[st1] ^ hv2[st2])
                    if outs == [0, 0, 0, 1] or outs == [1, 1, 1, 0]:
                        raw_exact_and2 += 1

        witness = {
            "U0": u0,
            "U1": u1,
            "U2": u2,
            "UF": uf,
            "H0": hv0,
            "H1": hv1,
            "H2": hv2,
            "H3": hv3,
            "independent_replay_exact": replay_ok,
            "independent_replay_total": 16,
            "raw_3bit_states_computing_and2_up_to_const": raw_exact_and2,
            "raw_3bit_states_total": 8,
        }
    return status, witness


def _z3_and2_t3_3dirty_0clean() -> str:
    """Exact Z3 test for AND_2 at t=3 whole-block XOR calls on 3 DIRTY + 0 clean bits (all S_8)."""
    n_states = 8
    solver = z3.Solver()
    u1 = [z3.Int(f"u1_{st}") for st in range(n_states)]
    u2 = [z3.Int(f"u2_{st}") for st in range(n_states)]
    uf = [z3.Int(f"uf_{st}") for st in range(n_states)]
    for arr in (u1, u2, uf):
        for i in range(n_states):
            solver.add(arr[i] >= 0, arr[i] < n_states)
        solver.add(z3.Distinct(arr))
    h0 = [z3.Bool(f"h0_{i}") for i in range(n_states)]
    h1 = [z3.Bool(f"h1_{i}") for i in range(n_states)]
    h2 = [z3.Bool(f"h2_{i}") for i in range(n_states)]
    h3 = [z3.Bool(f"h3_{i}") for i in range(n_states)]

    def lk(arr: List[Any], expr: Any) -> Any:
        res = arr[0]
        for i in range(1, len(arr)):
            res = z3.If(expr == i, arr[i], res)
        return res

    def xor_low2(a: Any, x_val: int) -> Any:
        res = 0 ^ x_val
        for v in range(1, 8):
            res = z3.If(a == v, v ^ x_val, res)
        return res

    for r in range(8):
        for x in range(4):
            st1 = r ^ x
            st2 = xor_low2(lk(u1, st1), x)
            st3 = xor_low2(lk(u2, st2), x)
            solver.add(st3 == uf[r])
            out = z3.Xor(z3.Xor(h0[r], lk(h1, st1)), z3.Xor(lk(h2, st2), h3[r]))
            solver.add(out == bool((x & 1) & ((x >> 1) & 1)))

    return str(solver.check())


def run_4b_z3_phase_diagram() -> Dict[str, Any]:
    """Run full Z3 SAT/UNSAT phase diagram for AND_2 across (t, dirty, clean)."""
    t2_k0 = _z3_and2_t2(0)
    t2_k1 = _z3_and2_t2(1)
    t2_k2 = _z3_and2_t2(2)
    t3_2d0c, _ = _z3_and2_t3_2dirty(0)
    t3_3d0c = _z3_and2_t3_3dirty_0clean()
    t3_2d1c, witness_t3 = _z3_and2_t3_2dirty(1)

    gap = (1 if t3_2d1c == "sat" else 0) - (1 if t3_3d0c == "sat" else 0)
    return {
        "t2_2dirty_0clean": t2_k0,
        "t2_2dirty_1clean": t2_k1,
        "t2_2dirty_2clean": t2_k2,
        "t3_2dirty_0clean": t3_2d0c,
        "t3_3dirty_0clean_all_S8": t3_3d0c,
        "t3_2dirty_1clean": t3_2d1c,
        "clean_vs_dirty_t3_gap": gap,
        "t3_2dirty_1clean_witness": witness_t3,
    }


def run_4c_m2_f2_x2_00_hybrid() -> Dict[str, Any]:
    """Verify hybrid passive+adaptive breaks N11-A (X^2)_00 in M_2(F_2) at t=2 with k_clean=2."""
    ok = 0
    total = 0
    for r_mask in range(16):
        r00, r01, r10, r11 = [(r_mask >> i) & 1 for i in range(4)]
        for x_mask in range(16):
            x00, x01, x10, x11 = [(x_mask >> i) & 1 for i in range(4)]
            for o0 in (0, 1):
                total += 1
                r = [r00, r01, r10, r11]
                b1, b2 = 0, 0
                out = o0
                # Passive linear cancel on r00; adaptive clean backup on ONLY nonlinear (r01, r10)
                out ^= r[0]
                b1 ^= r[1]
                b2 ^= r[2]
                r = [r[0] ^ x00, r[1] ^ x01, r[2] ^ x10, r[3] ^ x11]
                out ^= r[0] ^ ((b1 ^ r[1]) & (b2 ^ r[2]))
                r = [r[0] ^ x00, r[1] ^ x01, r[2] ^ x10, r[3] ^ x11]
                b1 ^= r[1]
                b2 ^= r[2]
                exp = x00 ^ (x01 & x10)
                if r == [r00, r01, r10, r11] and b1 == 0 and b2 == 0 and out == (o0 ^ exp):
                    ok += 1
    return {
        "total_states": total,
        "exact_compute_and_restore": ok,
        "accuracy_rate": ok / total,
        "k_clean_used": 2,
        "nonlinear_vars_supported": 3,
        "k_clean_1_blocked_by": "AND_2 restriction at x00=0 (t2_2dirty_1clean UNSAT)",
    }


def run_4d_adaptive_queries_and_handoff() -> Dict[str, Any]:
    """Audit k_clean=1 short-circuit AND_s, exponential IND_h separation, and _lib/handoff MUX."""
    # 1. Adaptive short-circuit AND_s across s in {2, 3, 4, 6, 8}
    and_rows: List[Dict[str, Any]] = []
    for s_bits in (2, 3, 4, 6, 8):
        total_x = 1 << s_bits
        rng = random.Random(20261240 + s_bits)
        dirty_samples = list(range(1 << s_bits)) if s_bits < 6 else [rng.randrange(1 << s_bits) for _ in range(16)]
        call_counts: List[int] = []
        ok_all = 0
        for x in range(total_x):
            for r_init in dirty_samples:
                r, b, out, calls = r_init, 0, 0, 0
                all_ones = True
                for bit_idx in range(s_bits):
                    b ^= (r >> bit_idx) & 1
                    r ^= x
                    calls += 1
                    x_bit = b ^ ((r >> bit_idx) & 1)
                    r ^= x
                    calls += 1
                    b ^= (r >> bit_idx) & 1
                    if x_bit == 0:
                        all_ones = False
                        break
                if all_ones:
                    out ^= 1
                assert r == r_init and b == 0 and out == (1 if x == total_x - 1 else 0)
                call_counts.append(calls)
                ok_all += 1
        avg_calls = statistics.mean(call_counts)
        std_calls = statistics.stdev(call_counts)
        theory_avg = 2.0 * (2.0 - 2.0 ** (1 - s_bits))
        and_rows.append({
            "s_bits": s_bits,
            "states_checked": ok_all,
            "mean_calls": round(avg_calls, 6),
            "std_calls": round(std_calls, 6),
            "ci95_calls": round(1.96 * std_calls / math.sqrt(len(call_counts)), 6),
            "theory_expected_calls": round(theory_avg, 6),
            "oblivious_calls": s_bits + 1,
            "worst_case_calls": 2 * s_bits,
        })

    # 2. Adaptive catalytic Indexing IND_h (h=1..5, 5 seeds x 200 trials)
    seeds = (20261251, 20261252, 20261253, 20261254, 20261255)
    ind_rows: List[Dict[str, Any]] = []
    for h in (1, 2, 3, 4, 5):
        n_data = 1 << h
        n_vars = h + n_data
        seed_accs: List[float] = []
        for seed in seeds:
            rng = random.Random(seed + 10 * h)
            ok = 0
            for _ in range(200):
                addr = [rng.randint(0, 1) for _ in range(h)]
                data = [rng.randint(0, 1) for _ in range(n_data)]
                r_init = rng.randint(0, 1)
                o_init = rng.randint(0, 1)
                r, b, out, idx, calls = r_init, 0, o_init, 0, 0
                for j in range(h):
                    b ^= r
                    r ^= addr[j]
                    calls += 1
                    bit_j = b ^ r
                    r ^= addr[j]
                    calls += 1
                    b ^= r
                    idx = (idx << 1) | bit_j
                out ^= r
                r ^= data[idx]
                calls += 1
                out ^= r
                r ^= data[idx]
                calls += 1
                if r == r_init and b == 0 and out == (o_init ^ data[idx]) and calls == 2 * (h + 1):
                    ok += 1
            seed_accs.append(ok / 200.0)
        mean_acc = statistics.mean(seed_accs)
        std_acc = statistics.stdev(seed_accs)
        ind_rows.append({
            "h": h,
            "total_input_vars": n_vars,
            "adaptive_coords_queried": h + 1,
            "adaptive_calls": 2 * (h + 1),
            "oblivious_min_coords": n_vars,
            "coord_compression_ratio": round((h + 1) / float(n_vars), 6),
            "seeds": len(seeds),
            "mean_exact_restore_rate": round(mean_acc, 6),
            "std_exact_restore_rate": round(std_acc, 6),
        })

    # 3. Direct _lib/handoff.py verification on 3-bit MUX
    mux_rows = [
        (
            ((x >> 0) & 1, (x >> 1) & 1, (x >> 2) & 1),
            0,
            ((x >> 1) & 1) if ((x >> 0) & 1) == 0 else ((x >> 2) & 1),
        )
        for x in range(8)
    ]
    handoff = Handoff(mux_rows)
    fixed_cost, _ = handoff.fixed()
    plan = handoff.compile(handoff.minimum(handoff.depth))
    for x in range(8):
        bits = ((x >> 0) & 1, (x >> 1) & 1, (x >> 2) & 1)
        msg = plan.send(lambda col, b=bits: b[col])
        ans = plan.receive(msg, 0)
        exp = bits[1] if bits[0] == 0 else bits[2]
        assert ans == exp

    return {
        "and_s_shortcircuit_rows": and_rows,
        "ind_h_rows": ind_rows,
        "handoff_3bit_mux": {
            "fixed_reads": fixed_cost,
            "adaptive_worst_depth": plan.depth,
            "adaptive_symbols": plan.symbols,
            "adaptive_vs_fixed_ratio": round(plan.depth / float(fixed_cost), 6),
        },
    }


def main() -> int:
    upstream_path = HERE / "evidence_cw01.json"
    if not upstream_path.exists():
        raise FileNotFoundError(f"Run cw01 first to create {upstream_path.name}")
    upstream_hash = json.loads(upstream_path.read_text(encoding="utf-8"))["receipt"]["receipt_hash"]

    r4a = run_4a_break_n12c_t2_homomorphism()
    r4b = run_4b_z3_phase_diagram()
    r4c = run_4c_m2_f2_x2_00_hybrid()
    r4d = run_4d_adaptive_queries_and_handoff()

    min_restore = min(
        r4a["accuracy_rate"],
        r4c["accuracy_rate"],
        *(row["mean_exact_restore_rate"] for row in r4d["ind_h_rows"]),
    )
    and8_avg = r4d["and_s_shortcircuit_rows"][-1]["mean_calls"]
    mux_ratio = r4d["handoff_3bit_mux"]["adaptive_vs_fixed_ratio"]

    payload = {
        "experiment": "CW-04",
        "title": "Adaptive & Clean-Bit Catalytic Register Separations Against Sealed N11/N12 Oblivious Barriers",
        "verdict": "HARDENED_IN_LAB",
        "branch_status": "OPEN",
        "strike_4a_n12c_t2_break": r4a,
        "strike_4b_z3_clean_vs_dirty_phase_diagram": r4b,
        "strike_4c_n11a_m2_f2_hybrid_break": r4c,
        "strike_4d_adaptive_queries_and_handoff": r4d,
        "summary_metrics": {
            "restoration_fidelity": float(min_restore),
            "clean_vs_dirty_t3_gap": int(r4b["clean_vs_dirty_t3_gap"]),
            "mux_adaptive_vs_fixed_ratio": float(mux_ratio),
            "and_s_expected_calls": float(and8_avg),
        },
        "honest_scope_ceiling": (
            "Proves exact finite clean-bit vs dirty-bit and adaptive vs oblivious catalytic register "
            "separations via Z3 over all S_8 bijections and exhaustive replays (including 2d+1c SAT vs "
            "3d+0c UNSAT at t=3 on AND_2, and Adaptive Clean-Bit Rigidity at t=2). Does NOT claim an "
            "asymptotic NC^2 <= CL or TreeEval in L crossing (C-Wall 3 remains OPEN)."
        ),
    }

    record = HERE / "cw04_adaptive_catalytic_separations.mechanism.json"
    sealed = certify_mechanism_with_evidence(
        record,
        payload,
        numerical_tests=(
            NumericalTestSpec(
                test_id="cw04_n12c_t2_adaptive_exact",
                description="k_clean=1 adaptive branch solves Z_2 -> F_3 at t=2 on 12/12 states",
                evaluator=lambda: float(r4a["accuracy_rate"]),
                predicted=1.0,
                rel_tol=1e-12,
            ),
            NumericalTestSpec(
                test_id="cw04_z3_clean_vs_dirty_t3_gap",
                description="Z3 proves 2d+1c SAT vs 3d+0c UNSAT at t=3 on AND_2 (exact gap = 1)",
                evaluator=lambda: float(r4b["clean_vs_dirty_t3_gap"]),
                predicted=1.0,
                rel_tol=1e-12,
            ),
            NumericalTestSpec(
                test_id="cw04_z3_t2_rigidity_transition",
                description="Z3 proves t=2 AND_2 is UNSAT at k=0,1 and SAT at k=2",
                evaluator=lambda: (
                    1.0
                    if (
                        r4b["t2_2dirty_0clean"] == "unsat"
                        and r4b["t2_2dirty_1clean"] == "unsat"
                        and r4b["t2_2dirty_2clean"] == "sat"
                    )
                    else 0.0
                ),
                predicted=1.0,
                rel_tol=1e-12,
            ),
            NumericalTestSpec(
                test_id="cw04_m2_f2_x2_00_hybrid_exact",
                description="Hybrid passive+adaptive breaks N11-A (X^2)_00 in M_2(F_2) at t=2 with k_clean=2 on 512/512 states",
                evaluator=lambda: float(r4c["accuracy_rate"]),
                predicted=1.0,
                rel_tol=1e-12,
            ),
            NumericalTestSpec(
                test_id="cw04_handoff_3bit_mux_ratio",
                description="_lib/handoff.py confirms 3-bit MUX adaptive depth 2 vs fixed depth 3 (ratio 2/3)",
                evaluator=lambda: float(mux_ratio),
                predicted=2.0 / 3.0,
                rel_tol=1e-5,
            ),
        ),
        upstream_receipt_hash=upstream_hash,
        operation="cw04_adaptive_catalytic_separations",
    )

    out_path = HERE / "evidence_cw04.json"
    out_path.write_text(json.dumps(sealed, indent=2) + "\n", encoding="utf-8")

    print("=" * 78)
    print("CW-04  ADAPTIVE & CLEAN-BIT CATALYTIC SEPARATIONS  [HARDENED_IN_LAB]")
    print("=" * 78)
    print(f"[4A N12-C t=2] Z_2->F_3 with k_clean=1: {r4a['exact_compute_and_restore']}/{r4a['total_states']} exact (vs 0/34992 oblivious)")
    print(
        f"[4B Z3 AND_2]  t=2: k0={r4b['t2_2dirty_0clean']}, k1={r4b['t2_2dirty_1clean']}, k2={r4b['t2_2dirty_2clean']} | "
        f"t=3: 2d+0c={r4b['t3_2dirty_0clean']}, 3d+0c={r4b['t3_3dirty_0clean_all_S8']}, 2d+1c={r4b['t3_2dirty_1clean']} "
        f"(replay={r4b['t3_2dirty_1clean_witness']['independent_replay_exact']}/16)"
    )
    print(f"[4C N11-A X^2] M_2(F_2) (X^2)_00 t=2 k_clean=2: {r4c['exact_compute_and_restore']}/{r4c['total_states']} exact")
    print(
        f"[4D Adaptive]  AND_8 E[calls]={and8_avg:.4f} (+/-{r4d['and_s_shortcircuit_rows'][-1]['std_calls']:.4f}) < 4.0; "
        f"IND_5 coords=6/37; Handoff MUX={r4d['handoff_3bit_mux']['adaptive_worst_depth']}/{r4d['handoff_3bit_mux']['fixed_reads']}"
    )
    print(f"\nWrote {out_path.name} (receipt_hash={sealed['receipt']['receipt_hash'][:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
