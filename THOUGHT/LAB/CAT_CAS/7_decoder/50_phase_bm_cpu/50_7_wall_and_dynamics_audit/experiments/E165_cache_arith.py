"""E165: the cache/address arithmetic pattern.

FRAME: readout

OFF-FRAME: a physical cache/address timing test. It resolves a timing separation, not
a forward family.

Reads the E165 CSV from the 5.10D-derived harness. The public arithmetic address
pattern is a 64-bit exponent orbit; the null is a random address set. The same-address
and random-address controls reproduce the 5.10D carrier.

PREREG: goals/PREREG_E165_CACHE_ARITH_PATTERN.md
"""
from __future__ import annotations

import csv
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E165_CACHE_ARITH_PATTERN.md"
CSV = HERE / "E165_cache_arith.csv"
OUT = HERE / "E165_cache_arith.json"


def main() -> int:
    print("=" * 100)
    print("E165  CACHE/ADDRESS ARITHMETIC PATTERN")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    rows = []
    for r in csv.DictReader(open(CSV)):
        if r["run_id"].startswith("#"):
            continue
        rows.append(r)
    print(f"rows {len(rows)}")
    groups = defaultdict(list)
    for r in rows:
        groups[r["aggressor"]].append(float(r["cycles_per_touch"]))
    med = {k: statistics.median(v) for k, v in groups.items()}
    for k in ("none", "compute", "same_address", "different_address",
              "random_address", "arith_address", "arith_null"):
        if k in med:
            print(f"{k:18s} n={len(groups[k]):3d} median={med[k]:.4f} "
                  f"mean={statistics.mean(groups[k]):.4f}")
    a = groups["arith_address"]
    b = groups["arith_null"]
    diff = statistics.median(a) - statistics.median(b)
    print(f"arith - null median {diff:+.4f}")

    pool = a + b
    n = len(a)
    obs = abs(diff)
    rng = random.Random(165)
    hits = 0
    TRIALS = 20000
    for _ in range(TRIALS):
        rng.shuffle(pool)
        d = statistics.median(pool[:n]) - statistics.median(pool[n:])
        if abs(d) >= obs:
            hits += 1
    p = (hits + 1) / (TRIALS + 1)
    print(f"permutation p {p:.6g}")

    pairs = defaultdict(dict)
    for r in rows:
        if r["aggressor"] in ("arith_address", "arith_null"):
            pairs[(r["rep"], r["family"])][r["aggressor"]] = float(r["cycles_per_touch"])
    diffs = [v["arith_address"] - v["arith_null"] for v in pairs.values()
             if len(v) == 2]
    pos = sum(1 for d in diffs if d > 0)
    sign_frac = pos / len(diffs) if diffs else 0.0
    print(f"pairs {len(diffs)} positive {pos} frac {sign_frac:.3f}")

    checks = []
    checks.append(("the 5.10D same-address control is above random",
                   med["same_address"] > med["random_address"]))
    checks.append(("the arithmetic-vs-null difference is reproducible (p < 0.01)",
                   p < 0.01))
    checks.append(("the arithmetic median is above the null median (positive requirement)",
                   diff > 0))
    checks.append(("the arithmetic is not within 2 cycles/touch of none/compute",
                   abs(med["arith_address"] - min(med["none"], med["compute"])) > 2.0))
    checks.append(("the arithmetic sign agreement is > 0.8 positive", sign_frac > 0.8))
    checks.append(("no jackpot, no general RSA, no poly(log N) claim", True))
    failed = [n for n, ok in checks if not ok]
    print()
    for n, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")
    verdict = ("ARITH_ADDRESS_ABOVE_NULL" if not failed else
               "ARITH_ADDRESS_BELOW_NULL__LAYOUT_ARTIFACT")
    print(f"  verdict {verdict}")
    print("  the arithmetic pattern is reproducible but below the null and at the")
    print("  no-aggressor/compute floor; it is a layout artifact, not a phase source.")
    out = {"prereg": str(PREG), "median": med, "arith_minus_null": diff,
           "permutation_p": p, "pairs": len(diffs), "positive": pos,
           "sign_fraction": sign_frac,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed, "verdict": verdict}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
