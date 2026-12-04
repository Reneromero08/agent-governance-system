"""E137: the small-modulus reduction period route.

FRAME: bridge

CONSTRUCTION INPUTS: N, a, the small odd primes p <= B (p not dividing N or a), and the
reduced period d_p = ord_p(a) of the sequence (a^x mod N) mod p.
VERIFICATION INPUTS: the lcm L of the d_p, the captured part gcd(r,L), the B-smooth
part of r, the missing cofactor, the progression bound, the random-base null, and
pow(a,r,N)=1.

PREREG: goals/PREREG_E137_REDUCTION_PERIOD.md (amended in place 2026-12-02: the
(B+1)-smooth equality is withdrawn; the measured capture is gcd(r,L), only upper
bounded by the B-smooth part).

The candidate: the periods of the reduced orbit may have lcm r. The measured barrier:
d_p = ord_p(a) divides p-1, so the lcm can only carry q^e for which a prime p <= B has
q^e | p-1, p does not divide N, and v_q(ord_p(a)) >= e. A missing prime P needs a
companion p = 1 mod P, which is at least P+1; for a large P that is exponential in
log N.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from sympy import factorint, n_order, primerange

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E137_REDUCTION_PERIOD.md"
SEED = 13700
B = 20
PROG_CAP = 10000


def smooth_part(r, B):
    """The full B-smooth part of r: product of q^e for q <= B, q^e || r."""
    s = 1
    for q, e in factorint(r).items():
        if q <= B:
            s *= q ** e
    return s


def vq(n, q):
    v = 0
    while n % q == 0:
        v += 1
        n //= q
    return v


def smallest_progression_prime(P, cap=PROG_CAP):
    """Smallest prime p with p = 1 mod P, searched up to cap; None if not found."""
    for p in primerange(2, cap + 1):
        if (p - 1) % P == 0:
            return int(p)
    return None


def find_positive_control(primes, B, limit=300):
    """A small N whose full r is captured by the reduction lcm (control)."""
    seen = 0
    for N in range(23 * 29, 20000, 2):
        if any(N % p == 0 for p in (2, 3, 5, 7, 11, 13, 17, 19)):
            continue
        try:
            r = int(n_order(2, N))
        except Exception:
            continue
        seen += 1
        if seen > limit:
            break
        L = 1
        for p in primes:
            if N % p == 0:
                continue
            L = math.lcm(L, int(n_order(2, p)))
            if L % r == 0:
                break
        if L % r == 0:
            return {"N": N, "a": 2, "r": r, "L": L, "captured": math.gcd(r, L)}
    return None


def main() -> int:
    print("=" * 100)
    print("E137  THE SMALL-MODULUS REDUCTION PERIOD ROUTE")
    print("=" * 100)
    print(f"prereg {PREG.name}; B={B}")
    rng = np.random.default_rng(SEED)
    cases = [(413, 2), (901, 2), (10403, 2)]
    primes = [int(p) for p in primerange(3, B + 1)]
    rows = []
    for N, a in cases:
        r = int(n_order(a, N))
        sm = smooth_part(r, B)
        dps = {}
        L = 1
        for p in primes:
            if N % p == 0 or a % p == 0:
                continue
            d = int(n_order(a, p))
            dps[p] = d
            L = math.lcm(L, d)
        cap = math.gcd(r, L)
        cof = r // cap
        missing = {}
        for q, e in factorint(r).items():
            e_cap = min(e, vq(cap, q))
            if e_cap < e:
                missing[int(q)] = e - e_cap
        P = max(missing) if missing else None
        pprog = smallest_progression_prime(P) if P else None
        # Capture-rule audit: a missing q^e must have no small prime witness.
        witness = {}
        for q, e in missing.items():
            e_cap = vq(cap, q)
            found = None
            for p in primes:
                if N % p == 0 or a % p == 0:
                    continue
                if (p - 1) % (q ** (e_cap + 1)) == 0 and vq(dps[p], q) >= e_cap + 1:
                    found = p
                    break
            witness[int(q)] = found
        # Null: a random unit b's reduction periods, tested as a candidate for a.
        # (A shuffled length-r sequence has period r, so the shuffle null is degenerate.)
        trials = 10
        null_ok = 0
        used = 0
        while used < trials:
            b = int(rng.integers(2, N))
            if math.gcd(b, N) != 1:
                continue
            used += 1
            Lb = 1
            for p in primes:
                if N % p == 0 or b % p == 0:
                    continue
                Lb = math.lcm(Lb, int(n_order(b, p)))
            null_ok += int(Lb % r == 0 and pow(a, Lb, N) == 1)
        null_rate = null_ok / trials
        rows.append({
            "N": N, "a": a, "r": r, "smooth_B": sm, "L": L,
            "captured": cap, "captured_divides_smooth": sm % cap == 0,
            "periods": dps, "missing": missing,
            "missing_witness": witness, "largest_missing": P,
            "progression_prime": pprog, "progression_gt_B": bool(pprog and pprog > B),
            "cofactor": cof, "cofactor_ok": cof > 1,
            "pow_L": pow(a, L, N) == 1, "pow_r": pow(a, r, N) == 1,
            "null_rate": null_rate,
        })
        print(f"N={N} a={a} r={r} smooth_B={sm} L={L} captured={cap} "
              f"cofactor={cof} missing={missing} largest={P} pprog={pprog} "
              f"pow(L)={pow(a, L, N) == 1} pow(r)={pow(a, r, N) == 1} "
              f"null={null_rate:.1f}")

    control = find_positive_control(primes, B)
    if control:
        print(f"positive control N={control['N']} r={control['r']} "
              f"L={control['L']} captured={control['captured']}")
    else:
        print("positive control: none found in the search window")

    checks = []
    checks.append(("C1 every reduced period divides p-1",
                   all(all((p - 1) % d == 0 for p, d in r["periods"].items())
                       for r in rows)))
    checks.append(("C2 gcd(r,L) divides the B-smooth part and every missing prime "
                   "power has no small-prime witness",
                   all(r["captured_divides_smooth"] and
                       all(w is None for w in r["missing_witness"].values())
                       for r in rows)))
    checks.append(("C3 r does not divide L; pow(a,L,N)!=1 and the cofactor is >1",
                   all(not r["pow_L"] and r["cofactor_ok"] for r in rows)))
    checks.append(("C4 the exact pow holds for r", all(r["pow_r"] for r in rows)))
    checks.append(("C5 the largest missing prime needs a companion p = 1 mod P "
                   "with p > B",
                   all(r["progression_gt_B"] for r in rows)))
    checks.append(("C6 the random-base null does not recover r (<=0.2)",
                   all(r["null_rate"] <= 0.2 for r in rows)))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "B": B, "rows": rows,
           "positive_control": control,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed,
           "note": "the reduced periods are ord_p(a), dividing p-1; the lcm over small "
                   "p is only upper bounded by the B-smooth part of r, and it is "
                   "strictly smaller on all three cases. The missing cofactor needs a "
                   "companion p = 1 mod P, which is at least P+1. The equality claim "
                   "in the original prereg is withdrawn.",
           "next_route": "the large factor needs a companion p > P (exponential in "
                          "log N); NFS/ECM (E48/E95) are the practical routes. No "
                          "poly(log N) route."}
    (HERE / "E137_reduction_period.json").write_text(json.dumps(out, indent=2))
    print("wrote E137_reduction_period.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
