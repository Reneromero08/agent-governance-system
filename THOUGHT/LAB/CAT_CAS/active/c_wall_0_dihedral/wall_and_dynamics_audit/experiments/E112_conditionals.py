"""E112: the exact QPE conditional bit probabilities at tiny N.

FRAME: readout

OFF-FRAME: this extracts the exact reference conditionals for the semiclassical QFT
derivation. It is a wall measurement, not a forward bridge.

E111 guessed the circuit family and failed beyond N=15. E112 computes the full QPE
state on tiny N, the exact bit marginals and conditionals, and the first-bit circuit
p0 for each candidate power. The reference conditionals are what a correct
semiclassical QFT must reproduce.

PREREG: goals/PREREG_E112_CONDITIONALS.md
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E112_CONDITIONALS.md"
sys.path.insert(0, str(HERE))
import e39_circuit as e39  # noqa: E402

CASES = [(15, 2), (21, 2), (33, 2)]


def qpe_state(N, a, t, w):
    dim_c = 1 << t
    dim_w = 1 << w
    state = np.zeros((dim_c, dim_w), dtype=complex)
    state[0, 1 % dim_w] = 1.0
    state = e39._hadamard_all(t) @ state
    for j in range(t):
        power = pow(a, 1 << j, N)
        perm = np.array([(power * y) % N if y < N else y for y in range(dim_w)],
                        dtype=np.int64)
        for x in range(dim_c):
            if (x >> j) & 1:
                old = state[x].copy()
                state[x, perm] = old
    grid = np.arange(dim_c)
    qft = np.exp(2j * np.pi * np.outer(grid, grid) / dim_c) / np.sqrt(dim_c)
    state = qft.conj().T @ state
    prob = (np.abs(state) ** 2).sum(axis=1)
    return state, prob / prob.sum()


def main() -> int:
    print("=" * 100)
    print("E112  THE EXACT QPE CONDITIONAL BIT PROBABILITIES")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    rows = []
    for N, a in CASES:
        w = N.bit_length()
        t = 2 * w
        state, P = qpe_state(N, a, t, w)
        # first bit (MSB t-1) marginal
        p1 = float(sum(P[x] for x in range(1 << t) if (x >> (t - 1)) & 1))
        # second conditional P(bit t-2 = 1 | bit t-1 = b)
        cond = {}
        for b in (0, 1):
            den = float(sum(P[x] for x in range(1 << t)
                            if ((x >> (t - 1)) & 1) == b))
            num = float(sum(P[x] for x in range(1 << t)
                            if ((x >> (t - 1)) & 1) == b
                            and ((x >> (t - 2)) & 1) == 1))
            cond[b] = num / den if den else float("nan")
        # first-bit circuit p0 for each power 2^p: (1+[a^(2^p)=1])/2
        first = []
        for p in range(t):
            hit = 1 if pow(a, 1 << p, N) == 1 else 0
            first.append(0.5 * (1 + hit))
        rows.append({"N": N, "a": a, "w": w, "t": t,
                     "p_sum": float(P.sum()),
                     "support": int((P > 1e-9).sum()),
                     "first_marginal": p1, "cond": cond,
                     "circuit_first_p0": first})
        print(f"N={N} w={w} t={t} support={int((P > 1e-9).sum())} "
              f"P(bit{t - 1}=1)={p1:.4f} "
              f"P(bit{t - 2}=1|bit{t - 1}=0)={cond[0]:.4f} "
              f"P(bit{t - 2}=1|bit{t - 1}=1)={cond[1]:.4f}")
        print(f"    circuit first p0 by power p=0..{t - 1}: "
              f"{[round(v, 3) for v in first]}")

    checks = []
    checks.append(("C1 every exact distribution sums to 1",
                   all(abs(r["p_sum"] - 1.0) < 1e-9 for r in rows)))
    checks.append(("C2 the first-bit marginal is 0.5",
                   all(abs(r["first_marginal"] - 0.5) < 1e-9 for r in rows)))
    checks.append(("C3 the first circuit p0 matches the marginal for some power",
                   all(any(abs(v - r["first_marginal"]) < 1e-9
                           for v in r["circuit_first_p0"]) for r in rows)))
    checks.append(("C4 the second conditional is not constant (correlation exists)",
                   all(abs(r["cond"][0] - r["cond"][1]) > 1e-6 for r in rows)))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E112_conditionals.json").write_text(json.dumps(out, indent=2))
    print("wrote E112_conditionals.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
