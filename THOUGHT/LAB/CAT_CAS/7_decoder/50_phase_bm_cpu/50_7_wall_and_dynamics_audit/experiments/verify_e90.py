"""Independent verifier for the E90 run.

Reads experiments/E90_run.txt, replays the arithmetic in Python, and checks:

  V1  N == factor * cofactor, both factors prime, both 1024 bits, N 2048 bits
  V2  r == (factor-1)*(cofactor-1)//2, r 2047 bits, r < N
  V3  pow(a, r, N) == 1
  V4  x == (c << 4096) // r  (the Kitaev bit convention, MSB-first)
  V5  the continued fraction of x/2^4096 returns r and pow(a, r, N) == 1
  V6  gcd(pow(a, r//2, N) - 1, N) is a nontrivial factor
  V7  control T=2048: the same CF does not return r
  V8  control orbit-MSB: CF of floor(2^4096 c/N)/2^4096 does not return r

FRAME: bridge. This is a replay of a recorded run, not a new experiment.

CONSTRUCTION INPUTS: the recorded run in E90_run.txt: N, a, r, c, x, factor, cofactor.

VERIFICATION INPUTS: the product, primality, r=(p-1)(q-1)/2, pow(a,r,N), x=floor(2^T c/r),
the continued-fraction recovery, the gcd factor, and the two controls.
"""
from __future__ import annotations

import json
from pathlib import Path

from sympy import isprime

HERE = Path(__file__).resolve().parent
RUN = HERE / "E90_run.txt"
T = 4096


def cf_order(a: int, n: int, x: int, t: int):
    num, den = x, 1 << t
    pp, qp = 0, 1
    pc, qc = 1, 0
    tested = 0
    while den:
        quot, rem = divmod(num, den)
        pp, pc = pc, quot * pc + pp
        qp, qc = qc, quot * qc + qp
        num, den = den, rem
        if qc <= 0:
            continue
        if qc >= n:
            break
        tested += 1
        if pow(a, qc, n) == 1:
            return qc, tested
        if 2 * qc < n and pow(a, 2 * qc, n) == 1:
            return 2 * qc, tested
    return None, tested


def parse(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        if line.startswith("N "):
            out["N"] = int(line[2:])
        elif line.startswith("a "):
            out["a"] = int(line[2:])
        elif line.startswith("r "):
            out["r"] = int(line[2:])
        elif line.startswith("c "):
            out["c"] = int(line[2:])
        elif line.startswith("x "):
            out["x"] = int(line[2:], 16)
        elif line.startswith("factor ") and line[7:].isdigit():
            out["factor"] = int(line[7:])
        elif line.startswith("cofactor ") and line[9:].isdigit():
            out["cofactor"] = int(line[9:])
    return out


def main() -> int:
    d = parse(RUN)
    n, a, r, c, x = d["N"], d["a"], d["r"], d["c"], d["x"]
    f, g = d["factor"], d["cofactor"]
    checks = []

    checks.append(("V1 product", f * g == n))
    checks.append(("V1 factors prime", bool(isprime(f) and isprime(g))))
    checks.append(("V1 bit sizes", (f.bit_length(), g.bit_length(), n.bit_length())
                   == (1024, 1024, 2048)))
    checks.append(("V2 r=(p-1)(q-1)/2", r == (f - 1) * (g - 1) // 2))
    checks.append(("V2 r bits and bound", r.bit_length() == 2047 and r < n))
    checks.append(("V3 pow(a,r,N)=1", pow(a, r, n) == 1))
    checks.append(("V4 x=floor(2^T c/r)", x == (c << T) // r))
    rec, tested = cf_order(a, n, x, T)
    checks.append(("V5 CF returns r", rec == r))
    checks.append(("V5 CF returns order", rec is not None and pow(a, rec, n) == 1))
    e = pow(a, r // 2, n)
    from math import gcd
    g1, g2 = gcd(e - 1, n), gcd(e + 1, n)
    checks.append(("V6 gcd factor", (1 < g1 < n) or (1 < g2 < n)))

    x2048 = (c << 2048) // r
    rec2048, tested2048 = cf_order(a, n, x2048, 2048)
    checks.append(("V7 T=2048 control fails", rec2048 != r))

    xN = (c << T) // n
    recN, testedN = cf_order(a, n, xN, T)
    checks.append(("V8 orbit-MSB control fails", recN != r))

    failed = [name for name, ok in checks if not ok]
    print("E90 independent replay")
    print(f"  N {n.bit_length()} bits; factors {f.bit_length()}/{g.bit_length()} bits")
    print(f"  r {r.bit_length()} bits; x {x.bit_length()} bits; c {c.bit_length()} bits")
    print(f"  CF tests {tested}; T=2048 control tests {tested2048}; "
          f"orbit-MSB control tests {testedN}")
    print(f"  gcd(a^(r/2)-1,N) {g1.bit_length()} bits; "
          f"gcd(a^(r/2)+1,N) {g2.bit_length()} bits")
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {
        "run": RUN.name,
        "N_bits": n.bit_length(),
        "factor_bits": [f.bit_length(), g.bit_length()],
        "r_bits": r.bit_length(),
        "T": T,
        "cf_tests": tested,
        "control_T2048_recovers_r": rec2048 == r,
        "control_orbit_msb_recovers_r": recN == r,
        "checks": [{"name": name, "pass": bool(ok)} for name, ok in checks],
        "pass": not failed,
    }
    (HERE / "E90_verify.json").write_text(json.dumps(out, indent=2))
    print("wrote E90_verify.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
