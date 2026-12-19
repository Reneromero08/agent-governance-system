#!/usr/bin/env python3
"""run_z6_s4_pilot.py - Matched-budget pilot: S={1,2,3,5} vs HPR S={1,3,4} at t=4.

Research-Gate: diagnostic pilot only (no promotion authority)
MOONSHOT_BRANCH: c_wall_3_branch_1_treeeval_in_L
CORE_TARGET: z6_t4_size4_zeroset_vs_hpr_s134
BRANCH_STATUS: OPEN
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

DIR = Path(__file__).resolve().parent
BIN = DIR / "z6_s4_mv_search"
Q = 7
GAMMA = 3
GP = tuple(pow(GAMMA, e, Q) for e in range(6))
INV = (0,) + tuple(pow(a, -1, Q) for a in range(1, Q))

# Mode 0: HPR S={1,3,4}; Mode 1: NEW S={1,2,3,5}
SCHEDULES = {
    0: {"name": "HPR_S134", "forbidden": {0, 2, 5}, "exps": (0, 1, 2, 3), "deltas": (1, 1, 1, 3), "coeffs": (1, 1, 3, 3)},
    1: {"name": "NEW_S1235", "forbidden": {0, 4}, "exps": (0, 1, 3, 4), "deltas": (1, 2, 1, 2), "coeffs": (1, 3, 1, 3)},
}


def verify_mv_and_decode(U: List[List[int]], V: List[List[int]], mode: int, trials: int = 32) -> Dict[str, object]:
    sched = SCHEDULES[mode]
    n = len(U)
    h = len(U[0]) if n else 0
    forb = sched["forbidden"]
    # 1. Exact N^2 inner-product verification
    for a in range(n):
        for b in range(n):
            ip = sum(U[a][k] * V[b][k] for k in range(h)) % 6
            if a == b and ip != 0:
                raise AssertionError(f"Diagonal nonzero at {a}: {ip}")
            if a != b and ip in forb:
                raise AssertionError(f"Forbidden off-diagonal at ({a},{b}): {ip}")

    # 2. Live 4-call F_7 catalytic decoding + Custody SHA-256 + wrong-involution negative control
    rng = random.Random(20261216 + mode * 100 + h)
    table = [rng.randint(0, 7) for _ in range(n)]
    deltas = sched["deltas"]
    coeffs = sched["coeffs"]
    assert sum(deltas) % 6 == 0

    custody_ok = 0
    live_ok = 0
    neg_custody_ok = 0
    neg_live_fail = 0

    for t_idx in range(trials):
        x = t_idx % n
        dirty = [rng.randrange(6) for _ in range(h)]
        pre_sha = hashlib.sha256(bytes(dirty)).hexdigest()

        a_acc = b0 = b1 = b2 = 0
        for j in range(4):
            c = coeffs[j]
            for a in range(n):
                dot = sum(U[a][k] * dirty[k] for k in range(h)) % 6
                w = c * GP[dot]
                val = table[a]
                a_acc += w
                b0 += w * (val & 1)
                b1 += w * ((val >> 1) & 1)
                b2 += w * ((val >> 2) & 1)
            d = deltas[j]
            for k in range(h):
                dirty[k] = (dirty[k] + d * V[x][k]) % 6

        if hashlib.sha256(bytes(dirty)).hexdigest() == pre_sha:
            custody_ok += 1
        a_mod = a_acc % Q
        if a_mod != 0:
            inv = INV[a_mod]
            got = ((b0 % Q) * inv % Q) | (((b1 % Q) * inv % Q) << 1) | (((b2 % Q) * inv % Q) << 2)
            if got == table[x]:
                live_ok += 1

        # Wrong-involution negative control: shift by V[(x+1)%n] instead of V[x] (still restores SHA-256!)
        dirty_neg = list(dirty)
        x_wrong = (x + 1) % n
        a_acc = b0 = b1 = b2 = 0
        for j in range(4):
            c = coeffs[j]
            for a in range(n):
                dot = sum(U[a][k] * dirty_neg[k] for k in range(h)) % 6
                w = c * GP[dot]
                val = table[a]
                a_acc += w
                b0 += w * (val & 1)
                b1 += w * ((val >> 1) & 1)
                b2 += w * ((val >> 2) & 1)
            d = deltas[j]
            for k in range(h):
                dirty_neg[k] = (dirty_neg[k] + d * V[x_wrong][k]) % 6
        if hashlib.sha256(bytes(dirty_neg)).hexdigest() == pre_sha:
            neg_custody_ok += 1
        a_mod = a_acc % Q
        if a_mod != 0:
            inv = INV[a_mod]
            got_neg = ((b0 % Q) * inv % Q) | (((b1 % Q) * inv % Q) << 1) | (((b2 % Q) * inv % Q) << 2)
            if table[x_wrong] != table[x] and got_neg != table[x]:
                neg_live_fail += 1

    return {
        "N": n,
        "h": h,
        "cat_bits": round(h * math.log2(6), 4),
        "rate_log2N_over_h": round(math.log2(n) / h, 4) if n > 1 else 0.0,
        "custody_pass": f"{custody_ok}/{trials}",
        "live_decode_pass": f"{live_ok}/{trials}",
        "neg_ctrl_custody_pass": f"{neg_custody_ok}/{trials}",
        "neg_ctrl_live_failures_caught": neg_live_fail,
    }


def main() -> int:
    t0 = time.perf_counter()
    rows = []
    for h in [4, 5, 6, 7, 8, 9]:
        pair = {"h": h, "cat_bits": round(h * math.log2(6), 4)}
        for mode in (0, 1):
            proc = subprocess.run(
                [str(BIN), str(h), str(mode), "2048", "300", str(20261216 + h)],
                check=True,
                capture_output=True,
                text=True,
            )
            data = json.loads(proc.stdout)
            ver = verify_mv_and_decode(data["U"], data["V"], mode, trials=min(32, data["N"]))
            pair[SCHEDULES[mode]["name"]] = ver
        rows.append(pair)

    out = {
        "research_gate": "diagnostic pilot only (no promotion authority)",
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "hpr_baseline_N64": {"h": 11, "cat_bits": round(11 * math.log2(6), 4), "t_calls": 4},
        "matched_comparison": rows,
    }
    out_path = DIR / "z6_s4_pilot_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
