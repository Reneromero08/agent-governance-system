"""E63b: the construction-budget control listed in PREREG_E63.

FRAME: calibration

CONSTRUCTION INPUTS: the 50.14 sample budget M = max(4*ceil(sqrt N), 48n) random cosine
frequencies, the range prior d in [1,N/2), and the exact posterior grid.

VERIFICATION INPUTS: exact recovery of d at the construction's own budget, and the grid
work (N/2)*M.

This control was listed in PREREG_E63 but not executed in the E63 run. It is run now and
labeled post-hoc; it does not change E63's pre-registered predictions. Its job is to say
whether the construction's fixed random data already contains d exactly under an O(N)
MAP, which would locate the wall in the estimator rather than the data.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEED = 20261203
NS = (8, 10, 12, 14)
TRIALS = 10


def run_map(n_mod, d, ks, rng):
    x = np.arange(1, n_mod // 2, dtype=np.float64)
    w = np.full(x.size, 1.0 / x.size)
    for k in ks:
        p = 0.5 * (1.0 + math.cos(2.0 * math.pi * int(k) * d / n_mod))
        b = 1.0 if rng.random() < p else -1.0
        w *= 0.5 * (1.0 + b * np.cos(2.0 * math.pi * int(k) * x / n_mod))
        w /= w.sum()
    return int(x[int(np.argmax(w))]), x.size * len(ks)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return max(0.0, center - half), min(1.0, center + half)


def main():
    print("=" * 92)
    print("E63b  THE CONSTRUCTION-BUDGET CONTROL (post-hoc, declared in PREREG_E63)")
    print("=" * 92)
    e63 = json.loads((HERE / "E63_adaptive.json").read_text())
    adaptive_work = {r["n"]: r["work_median"] for r in e63["rows"]}
    rows, checks = [], []
    print(f"\n{'n':>3}  {'M':>6}  {'exact':>15}  {'work (std, CI95)':>24}"
          f"  {'ACZ work':>9}  {'ratio':>7}")
    for n in NS:
        n_mod = 1 << n
        M = max(4 * math.ceil(math.sqrt(n_mod)), 48 * n)
        rng = np.random.default_rng(SEED + n)
        ok = 0
        works = []
        for _ in range(TRIALS):
            d = int(rng.integers(1, n_mod // 2))
            ks = rng.integers(1, n_mod // 2, size=M)
            m, work = run_map(n_mod, d, ks, rng)
            ok += int(m == d)
            works.append(work)
        work = int(statistics.median(works))
        work_sd = statistics.pstdev(works)
        work_ci = 1.96 * work_sd / math.sqrt(TRIALS)
        wlo, whi = wilson(ok, TRIALS)
        ratio = work / max(adaptive_work[n], 1)
        print(f"{n:>3}  {M:>6}  {ok:>3}/{TRIALS:<5} [{wlo:.2f},{whi:.2f}]"
              f"  {work:>10} std {work_sd:.0f} CI95 {work_ci:.0f}"
              f"  {adaptive_work[n]:>9}  {ratio:>7.1f}")
        rows.append({"n": n, "M": M, "trials": TRIALS, "exact": ok,
                     "success": ok / TRIALS, "wilson95": [wlo, whi],
                     "work": work, "work_std": work_sd, "work_ci95": work_ci,
                     "acz_work": adaptive_work[n], "ratio": ratio})
        checks.append((f"n={n}: the construction budget MAP recovers d",
                       ok == TRIALS))

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 92)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for name in failed:
            print(f"  - {name}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the construction's own sqrt-N samples contain d exactly under an O(N)")
        print("  MAP. the wall is the estimator/work, not the data.")
    print("=" * 92)
    out = {"post_hoc": True, "rows": rows,
           "checks": [{"name": name, "pass": bool(ok)} for name, ok in checks],
           "pass": not failed}
    (HERE / "E63b_construction.json").write_text(json.dumps(out, indent=2))
    print("wrote E63b_construction.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
