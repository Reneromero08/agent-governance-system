"""E122: the b=2 sieve amplitude test and the label-count anomaly.

FRAME: readout

OFF-FRAME: this closes the E121 b=2 lead. It resolves the amplitude question; it is
not a forward bridge.

E121 found that the label sieve's b=2 schedule needs only M=128 at n=36,48,60, which
would beat 2^O(sqrt n) if the label count were the quantum cost. E122 runs the same
first-label combination rule with per-copy complex coefficients (the sum over paths),
normalizes after each measurement, and tracks the target label 2^(n-1) amplitude.

Result: the b=2 amplitude is exponentially suppressed (2.7e-18 at n=16, M=128) and gets
WORSE with more states (8.8e-25 at M=1024). The standard b=round(sqrt(n)) amplitude is
10 orders of magnitude larger (2.3e-7 at n=16, M=128). The b=2 label advantage is an
artifact of counting labels without the combination coefficients. The label count is a
combinatorial proxy, not the quantum probability; the 50.2d label rate is a query/label
upper bound, not an amplitude verification.

PREREG: goals/PREREG_E122_AMPLITUDE_TEST.md
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E122_AMPLITUDE_TEST.md"
SEED = 12200


def amp_list(n, M, b, seed):
    """The label sieve's first-label rule with per-copy coefficients and normalization."""
    N = 1 << n
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, N, M).astype(np.int64).tolist()
    coeff = [1.0 / math.sqrt(M)] * M
    total = 1.0
    for cleared in range(0, n - 1, b):
        bb = min(b, (n - 1) - cleared)
        groups = {}
        for i, k in enumerate(labels):
            groups.setdefault((k >> cleared) & ((1 << bb) - 1), []).append(i)
        nl, nc = [], []
        inv = 1.0 / math.sqrt(2.0)
        for g in groups.values():
            if len(g) < 2:
                continue
            i0 = g[0]
            for i in g[1:]:
                nl.append((labels[i] - labels[i0]) % N)
                nc.append(coeff[i0] * coeff[i] * inv)
        norm = math.sqrt(sum(c * c for c in nc))
        if norm < 1e-300:
            return 0.0, 0
        total *= norm * norm
        labels = nl
        coeff = [c / norm for c in nc]
    target = 1 << (n - 1)
    amp = sum(c for k, c in zip(labels, coeff) if k == target)
    return amp * amp * total, len(labels)


def label_prod(n, M, b, trials, seed):
    N = 1 << n
    rng = np.random.default_rng(seed)
    ok = 0
    counts = []
    for _ in range(trials):
        labels = rng.integers(0, N, M).tolist()
        for cleared in range(0, n - 1, b):
            bb = min(b, (n - 1) - cleared)
            groups = {}
            for k in labels:
                groups.setdefault((k >> cleared) & ((1 << bb) - 1), []).append(k)
            nxt = []
            for ks in groups.values():
                if len(ks) < 2:
                    continue
                k0 = ks[0]
                for k in ks[1:]:
                    nxt.append((k - k0) % N)
            labels = nxt
        counts.append(len(labels))
        ok += int(any(k == (1 << (n - 1)) for k in labels))
    return ok / trials, float(np.mean(counts))


def main() -> int:
    print("=" * 100)
    print("E122  THE b=2 SIEVE AMPLITUDE TEST AND THE LABEL-COUNT ANOMALY")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    rows = []
    for n in (12, 14, 16, 18, 20):
        b = 2
        M = 128
        ps = [amp_list(n, M, b, SEED + n * 100 + t)[0] for t in range(80)]
        lp, lc = label_prod(n, M, b, 80, SEED + n)
        p_amp = float(np.mean(ps))
        ratio = float(lp / p_amp) if p_amp > 0 else float("inf")
        rows.append({"n": n, "M": M, "b": b, "amp_p": p_amp,
                     "label_prod": lp, "label_count": lc, "ratio": ratio})
        print(f"n={n} b={b} M={M} amp_p={p_amp:.3e} label_prod={lp:.3f} "
              f"label_count={lc:.0f} label/amp={ratio:.1e}")

    # standard-b comparison at n=16
    print("\nstandard-b vs b=2 at n=16, M=128")
    comp = {}
    for b in (2, 4, 7):
        ps = [amp_list(16, 128, b, SEED + 1600 + b * 17 + t)[0] for t in range(60)]
        comp[str(b)] = float(np.mean(ps))
        print(f"  b={b} amp_p={np.mean(ps):.3e}")
    print(f"  ratio b7/b2 = {comp['7'] / comp['2']:.1e}")

    # M-scaling at n=16
    print("\nM-scaling at n=16")
    mscale = {}
    for b in (2, 7):
        mscale[str(b)] = {}
        for M in (128, 256, 512, 1024):
            ps = [amp_list(16, M, b, SEED + 2000 + M * 3 + b * 11 + t)[0]
                  for t in range(40)]
            mscale[str(b)][str(M)] = float(np.mean(ps))
            print(f"  b={b} M={M} amp_p={np.mean(ps):.3e}")

    # readout correctness: the target label's phase is (-1)^d, exact
    readout = []
    for d in (0, 1, 2, 3):
        phase = np.exp(2j * math.pi * (1 << 15) * d / (1 << 16))
        bit = int(round((1 - phase.real) / 2)) & 1
        readout.append({"d": d, "bit": bit, "expected": d & 1})
    print("\nreadout arithmetic (target label 2^(n-1), phase (-1)^d):",
          [(r["d"], r["bit"], r["expected"]) for r in readout])

    checks = []
    checks.append(("C1 the b=2 amplitude is exponentially suppressed at n=16 (<1e-15)",
                   mscale["2"]["128"] < 1e-15))
    checks.append(("C2 more states make b=2 worse (p(1024) < p(128)/1e3)",
                   mscale["2"]["1024"] < mscale["2"]["128"] / 1e3))
    checks.append(("C3 the standard b=7 amplitude beats b=2 by >1e6 at n=16",
                   comp["7"] / comp["2"] > 1e6))
    checks.append(("C4 the b=2 label production stays high while the amplitude is tiny",
                   all(r["label_prod"] > 0.9 and r["amp_p"] < 1e-12 for r in rows
                       if r["n"] >= 14)))
    checks.append(("C5 the label/amplitude ratio grows with n",
                   rows[-1]["ratio"] > rows[1]["ratio"]))
    checks.append(("C6 the target readout arithmetic is exact",
                   all(r["bit"] == r["expected"] for r in readout)))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "rows": rows,
           "standard_vs_b2_n16": comp, "m_scaling_n16": mscale,
           "readout": readout,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed,
           "scope": "the amplitude simulation follows the 50.2d label sieve's first-label "
                    "rule with per-copy coefficients; it is the amplitude of that rule, "
                    "not a full 2^M statevector. The standard-b label M is a combinatorial "
                    "proxy, not an amplitude-1 verification.",
           "note": "the b=2 label advantage does not survive the amplitude test; the "
                   "standard b is 10 orders of magnitude better at n=16 and more states "
                   "make b=2 worse."}
    (HERE / "E122_amplitude_test.json").write_text(json.dumps(out, indent=2))
    print("wrote E122_amplitude_test.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
