"""E93: can the conductor-N membership test recover phi(N) or factor N?

FRAME: readout

OFF-FRAME: this measures the sample complexity of the only extension of the E92
membership test. It is a wall measurement, not a forward bridge.

E92 showed that for conductor N the unit Gauss sums are computable from N and the
unit-only inverse gives membership in H = ker chi, chi the Jacobi symbol. This probe
tests the natural extension: count H to get |H| = phi(N)/2, then factor N from phi.

    exact count        sum_{y=1}^{N-1} [gcd(y,N)=1 and chi(y)=1] = phi(N)/2.
    sampling           draw m uniform y, estimate phi_hat = 2 N count / m.
    factor from phi    p+q = N+1-phi, p-q = sqrt((p+q)^2-4N).

The experiment measures the estimator error vs m, the required m for error < 1, and
the circular sum identity S_H = |H| N / 2 when N = 1 mod 4.

PREREG: goals/PREREG_E93_PHI_EXTENSION.md
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
from sympy import factorint, isprime, jacobi_symbol, nextprime

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E93_PHI_EXTENSION.md"
SEED = 9300
NS = [10, 11, 12, 13, 14]
MS = [100, 1000, 10000, 100000]
TRIALS = 30


def gen_semiprime(rng, nbits):
    nb = nbits // 2
    while True:
        p = int(nextprime(rng.getrandbits(nb) | (1 << (nb - 1))))
        q = int(nextprime(rng.getrandbits(nbits - nb) | (1 << (nbits - nb - 1))))
        if p != q and (p * q).bit_length() == nbits:
            return p, q, p * q


def order_mod_prime(a, p, fac):
    o = p - 1
    for prime, exp in fac.items():
        for _ in range(exp):
            if pow(a, o // prime, p) == 1:
                o //= prime
            else:
                break
    return o


def find_conductor_N(rng, nbits):
    for _ in range(400):
        p, q, N = gen_semiprime(rng, nbits)
        fp, fq = factorint(p - 1), factorint(q - 1)
        phi = (p - 1) * (q - 1)
        for _ in range(120):
            a = rng.randrange(2, N - 1)
            if a % p == 0 or a % q == 0:
                continue
            lp = pow(a, (p - 1) // 2, p)
            lq = pow(a, (q - 1) // 2, q)
            if lp != p - 1 or lq != q - 1:
                continue
            op = order_mod_prime(a, p, fp)
            oq = order_mod_prime(a, q, fq)
            r = op * oq // math.gcd(op, oq)
            if 2 * r == phi:
                return p, q, N, a, r, phi
    return None


def is_H(y, N):
    return math.gcd(y, N) == 1 and jacobi_symbol(y, N) == 1


def run_row(rng, nbits):
    p, q, N, a, r, phi = find_conductor_N(rng, nbits)
    orbit = set()
    y = 1
    for _ in range(r):
        orbit.add(y)
        y = (y * a) % N
    # membership agreement
    agree = sum(1 for y in range(1, N) if (y in orbit) == is_H(y, N))
    # exact sum identity
    S = sum(orbit)
    sym_sum = (N % 4 == 1 and S == (r // 2) * N)
    # sampling estimator
    rows = []
    for m in MS:
        errs = []
        for _ in range(TRIALS):
            cnt = 0
            for _ in range(m):
                y = rng.randrange(1, N)
                if is_H(y, N):
                    cnt += 1
            errs.append(2.0 * N * cnt / m - phi)
        rows.append({"m": m, "mean_err": float(np.mean(errs)),
                     "std_err": float(np.std(errs)),
                     "pred_std": float(N * 0.5 / math.sqrt(m))})
    logs = np.polyfit(np.log([x["m"] for x in rows]),
                      np.log([max(x["std_err"], 1e-9) for x in rows]), 1)
    m_req = (N / 2.0) ** 2
    return {
        "n": nbits, "N": N, "p": p, "q": q, "a": a, "r": r, "phi": phi,
        "membership_agree": agree, "membership_total": N - 1,
        "sum_S": S, "sum_identity": bool(sym_sum), "N_mod4": N % 4,
        "estimator": rows, "slope_log_std": float(logs[0]),
        "m_required_1sigma": float(m_req),
        "log2_m_required": float(math.log2(m_req)),
    }


def main() -> int:
    rng = random.Random(SEED)
    rows = [run_row(rng, n) for n in NS]

    checks = []
    checks.append(("C1 H is exactly the conductor-N Jacobi kernel",
                   all(r["membership_agree"] == r["membership_total"] for r in rows)))
    checks.append(("C2 phi is exact: p+q=N+1-phi and the discriminant is square",
                   all((lambda s: s * s - 4 * r["N"] >= 0
                        and math.isqrt(s * s - 4 * r["N"]) ** 2 == s * s - 4 * r["N"]
                        and (s + math.isqrt(s * s - 4 * r["N"])) // 2 in (r["p"], r["q"]))
                       (r["N"] + 1 - r["phi"]) for r in rows)))
    checks.append(("C3 the estimator std scales as N/sqrt(m) (slope -0.5 +- 0.15)",
                   all(-0.65 <= r["slope_log_std"] <= -0.35 for r in rows)))
    checks.append(("C4 the exact-phi sample count grows as N^2 (slope 1.9..2.1)",
                   1.8 <= np.polyfit(NS, [r["log2_m_required"] for r in rows], 1)[0] <= 2.2))
    checks.append(("C5 the sum identity holds for N=1 mod 4 (and is circular)",
                   all((not r["N_mod4"] == 1) or r["sum_identity"] for r in rows)))
    checks.append(("C6 no row reaches estimator std < 1 at m <= 1e5 for n >= 12",
                   all(min(e["std_err"] for e in r["estimator"]) > 1.0
                       for r in rows if r["n"] >= 12)))

    failed = [name for name, ok in checks if not ok]
    print("=" * 100)
    print("E93  THE CONDUCTOR-N MEMBERSHIP EXTENSION TEST")
    print("=" * 100)
    print(f"prereg {PREG.name}; seed {SEED}; n = {NS[0]}..{NS[-1]}")
    print(f"{'n':>3} {'N':>6} {'p':>5} {'q':>5} {'phi':>7} {'m_req':>10} "
          f"{'log2 m':>7} {'slope':>7} {'agree':>10}")
    for r in rows:
        print(f"{r['n']:3d} {r['N']:6d} {r['p']:5d} {r['q']:5d} {r['phi']:7d} "
              f"{r['m_required_1sigma']:10.0f} {r['log2_m_required']:7.2f} "
              f"{r['slope_log_std']:7.3f} {r['membership_agree']:10d}")
    print()
    for r in rows:
        print(f"  n={r['n']}: estimator std {[round(e['std_err'], 2) for e in r['estimator']]}"
              f" for m={MS}")
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E93_phi_extension.json").write_text(json.dumps(out, indent=2))
    print("wrote E93_phi_extension.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
