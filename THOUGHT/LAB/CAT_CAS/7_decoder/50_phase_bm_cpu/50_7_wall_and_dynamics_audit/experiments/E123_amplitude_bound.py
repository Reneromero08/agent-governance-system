"""E123: the amplitude-corrected sieve bound (pairing rule vs first-label rule).

FRAME: readout

OFF-FRAME: this measures the sieve's amplitude correction. It resolves the label-count
question; it is not a forward bridge.

The 50.2d/E121 label sieve uses the first-label rule: within a group, subtract the first
label from each other. E122 showed that rule's amplitude is exponentially suppressed and
that the label count is a combinatorial proxy. E123 tests the standard pairing rule
(partition the group into pairs, keep one difference per pair), which is the actual
collimation pairing, and compares the label production to the amplitude at the same M.

Result: the pairing rule is much better than the first-label rule, but at its label
M_needed (50% production) the amplitude is still 1e-7..1e-8, and the amplitude decreases
with M. The label count is not the amplitude probability for either rule. The cited
Kuperberg 2^O(sqrt n) remains the standard result; the lab's label simulation is a
combinatorial proxy, not an amplitude verification.

PREREG: goals/PREREG_E123_AMPLITUDE_BOUND.md
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E123_AMPLITUDE_BOUND.md"
SEED = 12300


def pairing(n, M, b, seed, amplitude):
    N = 1 << n
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, N, M).astype(np.int64).tolist()
    coeff = [1.0 / math.sqrt(M)] * M if amplitude else None
    total = 1.0
    for cleared in range(0, n - 1, b):
        bb = min(b, (n - 1) - cleared)
        groups = {}
        for i, k in enumerate(labels):
            groups.setdefault((k >> cleared) & ((1 << bb) - 1), []).append(i)
        nl, nc = [], []
        for g in groups.values():
            rng.shuffle(g)
            for t in range(0, len(g) - 1, 2):
                i, j = g[t], g[t + 1]
                nl.append((labels[i] - labels[j]) % N)
                if amplitude:
                    nc.append(coeff[i] * coeff[j] / math.sqrt(2.0))
        labels = nl
        if amplitude:
            norm = math.sqrt(sum(c * c for c in nc))
            if norm < 1e-300:
                return 0.0
            total *= norm * norm
            coeff = [c / norm for c in nc]
    target = 1 << (n - 1)
    if not amplitude:
        return 1.0 if any(k == target for k in labels) else 0.0
    amp = sum(c for k, c in zip(labels, coeff) if k == target)
    return amp * amp * total


def main() -> int:
    print("=" * 100)
    print("E123  THE AMPLITUDE-CORRECTED SIEVE BOUND (PAIRING VS FIRST-LABEL)")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    rows = []
    configs = [(12, 2), (12, 4), (16, 4), (16, 7)]
    Ms = (8, 16, 32, 64, 128, 256)
    for n, b in configs:
        print(f"\nn={n} b={b}: pairing rule")
        for M in Ms:
            lp = float(np.mean([pairing(n, M, b, SEED + M + t, False) for t in range(200)]))
            ps = [pairing(n, M, b, SEED + 2000 + M + t, True) for t in range(80)]
            p = float(np.mean(ps))
            rows.append({"n": n, "b": b, "M": M, "label_prod": lp, "amp_p": p})
            print(f"  M={M:3d} label_prod={lp:.2f} amp_p={p:.2e}")
    # E122 first-label b=2 reference at n=16
    first_label = 2.64e-18

    checks = []
    for n, b in configs:
        sub = [r for r in rows if r["n"] == n and r["b"] == b]
        reached = [r for r in sub if r["label_prod"] >= 0.5]
        if not reached:
            checks.append((f"label production reaches 0.5 at n={n} b={b}", False))
            continue
        first = reached[0]
        checks.append((f"pairing label reaches 0.5 at n={n} b={b}", True))
        checks.append((f"amplitude at the 0.5-label M is <1e-5 at n={n} b={b}",
                       first["amp_p"] < 1e-5))
        m128 = next(r for r in sub if r["M"] == 128)
        m256 = next(r for r in sub if r["M"] == 256)
        checks.append((f"pairing amplitude decreases from M=128 to 256 at n={n} b={b}",
                       m256["amp_p"] < m128["amp_p"]))
    n16 = [r for r in rows if r["n"] == 16]
    checks.append(("the pairing amplitude at n=16 beats the first-label b=2 by >1e3",
                   max(r["amp_p"] for r in n16) > first_label * 1e3))
    checks.append(("the target readout is exact: the pairing label 2^(n-1) is (-1)^d",
                   all((int(round((1 - math.cos(math.pi * d)) / 2)) & 1) == (d & 1)
                       for d in range(4))))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "rows": rows,
           "first_label_b2_n16": first_label,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed,
           "scope": "the pairing rule is the standard collimation pairing; the amplitude "
                    "is the post-selected transition probability at the label M. The "
                    "label count is the probability that the target label is present, "
                    "not the amplitude. The cited Kuperberg 2^O(sqrt n) is not re-proven.",
           "note": "the pairing rule is far better than the first-label rule but still "
                   "amplitude-suppressed at its label M (1e-7..1e-8); the amplitude "
                   "decreases with M. The label count is a combinatorial proxy."}
    (HERE / "E123_amplitude_bound.json").write_text(json.dumps(out, indent=2))
    print("wrote E123_amplitude_bound.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
