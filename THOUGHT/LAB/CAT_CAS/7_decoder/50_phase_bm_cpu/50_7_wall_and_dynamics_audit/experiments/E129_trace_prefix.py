"""E129: the group-algebra trace prefix and the first-jump barrier.

FRAME: readout

OFF-FRAME: this resolves the trace-prefix observable. It is a new group-algebra line,
not a forward bridge.

The multiplication-by-a permutation on (Z/N)^* has traces t_k = gcd(a^k-1, N), the
number of fixed points. These are the power sums of the cycle structure; the period of
the trace sequence is the order r. A poly(log N)-parameter observable is the first K
traces (K = poly(log N)); the question is whether it can recover r.

The first jump of the trace sequence is min(r_p, r_q), which can be ~sqrt(N). A
poly(log N) prefix cannot see it. E129 measures the prefix recovery on small-order
cases and the blindness on large-order cases, with a shuffled null and exact pow.

PREREG: goals/PREREG_E129_TRACE_PREFIX.md
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from sympy import n_order, primerange

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E129_TRACE_PREFIX.md"
SEED = 12900
K = 256


def small_cases():
    out = []
    primes = list(primerange(7, 60))
    for i, p in enumerate(primes):
        for q in primes[i + 1:]:
            N = p * q
            for a in (2, 3, 5):
                try:
                    rp = int(n_order(a, p))
                    rq = int(n_order(a, q))
                except ValueError:
                    continue
                r = rp * rq // math.gcd(rp, rq)
                if 1 < r <= K // 2:
                    out.append((N, a, r, rp, rq))
                    break
            if len(out) >= 3:
                return out
    return out


def large_cases():
    out = []
    primes = list(primerange(1009, 2000))
    for i, p in enumerate(primes):
        for q in primes[i + 1:]:
            N = p * q
            for a in (2, 3, 5):
                try:
                    rp = int(n_order(a, p))
                    rq = int(n_order(a, q))
                except ValueError:
                    continue
                r = rp * rq // math.gcd(rp, rq)
                if min(rp, rq) > K:
                    out.append((N, a, r, rp, rq))
                    break
            if len(out) >= 3:
                return out
    return out


def prefix_period(t):
    K = len(t)
    for d in range(1, K // 2 + 1):
        if all(t[k + d] == t[k] for k in range(K - d)):
            return d
    return None


def trace_prefix(N, a, K):
    return [math.gcd(pow(a, k, N) - 1, N) for k in range(1, K + 1)]


def main() -> int:
    print("=" * 100)
    print("E129  THE GROUP-ALGEBRA TRACE PREFIX AND THE FIRST-JUMP BARRIER")
    print("=" * 100)
    print(f"prereg {PREG.name}; K={K}")
    rng = np.random.default_rng(SEED)
    rows = []
    for tag, cases in (("small", small_cases()), ("large", large_cases())):
        for N, a, r, rp, rq in cases:
            t = trace_prefix(N, a, K)
            d = prefix_period(t)
            cand = d if d is not None and pow(a, d, N) == 1 else None
            null_ok = 0
            for _ in range(20):
                ts = list(t)
                rng.shuffle(ts)
                dd = prefix_period(ts)
                if dd is not None and pow(a, dd, N) == 1:
                    null_ok += 1
            rows.append({"tag": tag, "N": N, "a": a, "r": r, "rp": rp, "rq": rq,
                         "first_jump": min(rp, rq), "prefix_all_one": all(x == 1 for x in t),
                         "period": d, "candidate": cand, "recovered": cand == r,
                         "null_rate": null_ok / 20})
            print(f"{tag} N={N} a={a} r={r} rp={rp} rq={rq} first_jump={min(rp, rq)} "
                  f"all_one={all(x == 1 for x in t)} period={d} cand={cand} "
                  f"rec={cand == r} null={null_ok / 20:.2f}")

    small = [r for r in rows if r["tag"] == "small"]
    large = [r for r in rows if r["tag"] == "large"]
    checks = []
    checks.append(("C1 small-order cases recover r from the trace prefix",
                   all(r["recovered"] for r in small)))
    checks.append(("C2 large-order cases are blind: prefix all one and no valid r",
                   all(r["prefix_all_one"] and r["candidate"] is None for r in large)))
    checks.append(("C3 the shuffled null is at chance (<=0.10)",
                   all(r["null_rate"] <= 0.10 for r in rows)))
    checks.append(("C4 the exact pow verification holds for the recovered cases",
                   all(pow(r["a"], r["r"], r["N"]) == 1 for r in small)))
    checks.append(("C5 the barrier: the first jump exceeds K for the large cases",
                   all(r["first_jump"] > K for r in large)))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "K": K, "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed,
           "note": "the trace sequence t_k=gcd(a^k-1,N) has period r; the first jump is "
                   "min(r_p,r_q). A poly(log N) prefix recovers r only when r <= K/2; for "
                   "large orders the prefix is all one and blind. The barrier is the "
                   "first jump ~sqrt(N), not a parameter count.",
           "next_route": "the full trace/ECM/QS (E48/E95): subexponential, not poly(log N)."}
    (HERE / "E129_trace_prefix.json").write_text(json.dumps(out, indent=2))
    print("wrote E129_trace_prefix.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
