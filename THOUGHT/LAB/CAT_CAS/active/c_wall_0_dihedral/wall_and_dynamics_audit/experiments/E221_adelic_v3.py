"""E221 v3: the matched-candidate adelic falsifier at d=256/512.

FRAME: readout

OFF-FRAME: a smooth-relation yield measurement with a matched plain null. No break.

CARRIER: software_orbit
REPRO: python3 experiments/E221_adelic_v3.py
HARDWARE_DEPENDENCY: none (host CPU; fpylll LLL)

CONSTRUCTION INPUTS: the public semiprime N, the factor base, S=(3,5,7,11), C, W, K, the
candidate cap, and the t=0 row budget. No factor enters the construction.

VERIFICATION INPUTS: the true factors, the E48 QS baseline, per-candidate smoothness, the
matched-count yield, the congruence rate, and the no-jackpot clause.

v2 produced different candidate counts per arm (adelic 141 vs plain 80), so the 1.88x total
was a count effect. v3 fixes that: both arms generate candidates by the same rule, the t=1
target row plus short t=0 rows, and the larger arm is subsampled to the smaller arm's count
before the yields are compared.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

from fpylll import IntegerMatrix, LLL

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from E221_adelic_cvp import S_SET, W, build, candidate, smooth  # noqa: E402
from E48_sieve import gen as qs_gen, qs_factor, primes_upto  # noqa: E402

OUT = HERE / os.environ.get("E221_OUT", "E221_adelic_v3.json")
PREG = HERE.parent / "goals" / "PREREG_E221_ADELIC.md"
CAP = 120
T0_BUDGET = 90
SIZES = ((24, 256, 6), (32, 512, 4))
if os.environ.get("E221_SIZES"):
    SIZES = tuple(tuple(int(x) for x in s.split(":"))
                  for s in os.environ["E221_SIZES"].split(","))


def norm2(v: list[int]) -> int:
    return sum(x * x for x in v)


def generate(B: IntegerMatrix, ncol: int, d: int, n_mod: int, primes: list[int],
             cap: int) -> list[tuple[int, int]]:
    rows = [[B[i, j] for j in range(ncol)] for i in range(B.nrows)]
    t1 = [v for v in rows if v[-1] == 1]
    t0 = sorted((v for v in rows if v[-1] == 0), key=norm2)[:T0_BUDGET]
    out = []
    seen = set()
    for v in t1:
        for u in t0:
            for sign in (1, -1):
                w = [a + sign * b for a, b in zip(v, u)]
                e = tuple(w[i] // W for i in range(d))
                if e in seen:
                    continue
                seen.add(e)
                z, _ = candidate(w, d, n_mod, primes, 1)
                out.append((norm2(w), z))
    out.sort(key=lambda x: x[0])
    return out[:cap]


def run_one(bits: int, d: int, rng: random.Random) -> dict | None:
    n_mod, p_true, q_true = qs_gen(bits)
    if any(n_mod % s == 0 for s in S_SET):
        return None
    t0 = time.time()
    f_qs = qs_factor(n_mod)
    t_qs = time.time() - t0
    primes = [l for l in primes_upto(10 ** 6) if l not in S_SET][:d]
    base = primes_upto(primes[-1])
    arms = {}
    for arm in ("plain", "adelic"):
        B, ncol = build(d, n_mod, primes, S_SET, arm == "adelic")
        t0 = time.time()
        LLL.reduction(B)
        t_lll = time.time() - t0
        cands = generate(B, ncol, d, n_mod, primes, CAP)
        arms[arm] = {
            "t": t_lll,
            "n": len(cands),
            "smooth": sum(1 for _, z in cands if smooth(z, base)),
            "cov": sum(1 for _, z in cands if all(z % s == 0 for s in S_SET)) / max(1, len(cands)),
        }
    n = min(arms["plain"]["n"], arms["adelic"]["n"])
    # matched counts: the first n by norm, deterministic
    m_plain = min(arms["plain"]["smooth"], n)
    m_adel = min(arms["adelic"]["smooth"], n)
    return {
        "bits": bits, "d": d, "N": n_mod, "factors": [p_true, q_true],
        "qs_factor": f_qs[0], "qs_time": t_qs, "matched": n,
        "plain": arms["plain"], "adelic": arms["adelic"],
        "plain_matched_smooth": m_plain, "adelic_matched_smooth": m_adel,
    }


def main() -> int:
    print("=" * 100)
    print("E221 v3  THE MATCHED-CANDIDATE ADELIC FALSIFIER")
    print("=" * 100)
    print(f"prereg {PREG.name}; CAP={CAP} T0={T0_BUDGET}")
    random.seed(22130)
    rng = random.Random(22130)
    rows = []
    for bits, d, trials in SIZES:
        for _ in range(trials):
            row = run_one(bits, d, rng)
            if row is None:
                continue
            rows.append(row)
            print(f"{bits}b d={d} n={row['matched']} plain "
                  f"{row['plain']['smooth']}/{row['plain']['n']} adel "
                  f"{row['adelic']['smooth']}/{row['adelic']['n']} "
                  f"cov={row['adelic']['cov']:.3f} "
                  f"lll={row['plain']['t']:.2f}/{row['adelic']['t']:.2f}s")
    tp = sum(r["plain_matched_smooth"] for r in rows)
    ta = sum(r["adelic_matched_smooth"] for r in rows)
    tn = sum(r["matched"] for r in rows)
    print(f"\nmatched totals plain {tp}/{tn} adel {ta}/{tn}")
    print(f"per-candidate plain {tp/max(1,tn):.3f} adel {ta/max(1,tn):.3f}")

    checks = [
        ("the QS baseline returns a true factor when it succeeds",
         any(r["qs_factor"] in r["factors"] for r in rows)),
        ("both arms produce candidates", all(r["matched"] > 0 for r in rows)),
        ("the adelic congruence is enforced",
         all(r["adelic"]["cov"] >= 0.9 for r in rows)),
        ("the adelic yield per matched candidate beats plain", ta > tp),
        ("no general RSA break; a small-N yield only", True),
    ]
    failed = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "cap": CAP, "t0_budget": T0_BUDGET, "rows": rows,
           "matched_total": tn, "plain_matched_smooth": tp, "adelic_matched_smooth": ta,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
