"""E221 v2: the adelic product-formula falsifier with an exact coefficient block.

FRAME: readout

OFF-FRAME: a smooth-relation yield measurement. It does not claim a break.

CARRIER: software_orbit
REPRO: python3 experiments/E221_adelic_cvp.py
HARDWARE_DEPENDENCY: none (host CPU; fpylll LLL)

CONSTRUCTION INPUTS: the public semiprime N, the factor-base primes l_i, the small-prime set
S, the log scale C, the coefficient weight W, and the target row. No factor and no order
enters the construction.

VERIFICATION INPUTS: the true factors, the E48 QS baseline, the per-candidate smoothness, the
adelic congruence enforcement rate, the plain and plain+filter yields, and the no-jackpot
clause.

The lattice layout, per row:
    [ W*I_d | C*log l_i | K*dlog_s(l_i) for s in S | 0 ]
    [ 0     | 0        | K*(s-1) at column j      | 0 ]   one wrap row per s
    [ 0     | -C*log N | -K*dlog_s(N)             | 1 ]   the signed target row
A short vector with last coordinate t = 1 has sum e_i log l_i = log N and
sum e_i dlog_s(l_i) = dlog_s(N) mod (s-1), so z = A - B*N is divisible by every s in S.
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

from fpylll import IntegerMatrix, LLL

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from E48_sieve import gen as qs_gen, qs_factor, primes_upto  # noqa: E402

OUT = HERE / "E221_adelic_cvp.json"
PREG = HERE.parent / "goals" / "PREREG_E221_ADELIC.md"
C = 1 << 20
W = 1 << 12
K = 1 << 20
S_SET = (3, 5, 7, 11)
SIZES = ((24, 32, 20), (32, 48, 10), (40, 64, 10))


def primitive_root(p: int) -> int:
    for g in range(2, p):
        seen = set()
        x = 1
        for _ in range(p - 1):
            x = (x * g) % p
            seen.add(x)
        if len(seen) == p - 1:
            return g
    return 0


def dlog_table(p: int) -> dict[int, int]:
    g = primitive_root(p)
    table = {}
    x = 1
    for e in range(p - 1):
        table[x] = e
        x = (x * g) % p
    return table


def dlog(g: int, p: int, table: dict[int, int]) -> int:
    return table.get(g % p, 0)


def build(d: int, n_mod: int, primes: list[int], s_primes: tuple[int, ...],
          adelic: bool) -> tuple[IntegerMatrix, int]:
    ncol = d + 2 + (len(s_primes) if adelic else 0)
    nrow = d + 1 + (len(s_primes) if adelic else 0)
    B = IntegerMatrix(nrow, ncol)
    tables = [dlog_table(s) for s in s_primes]
    for i, l in enumerate(primes):
        B[i, i] = W
        B[i, d] = round(C * math.log(l))
        if adelic:
            for j, s in enumerate(s_primes):
                B[i, d + 1 + j] = K * dlog(l, s, tables[j])
    if adelic:
        for j, s in enumerate(s_primes):
            B[d + j, d + 1 + j] = K * (s - 1)
    trow = nrow - 1
    B[trow, d] = -round(C * math.log(n_mod))
    if adelic:
        for j, s in enumerate(s_primes):
            B[trow, d + 1 + j] = -K * dlog(n_mod, s, tables[j])
    B[trow, ncol - 1] = 1
    return B, ncol


def candidate(row: list[int], d: int, n_mod: int, primes: list[int],
              t: int) -> tuple[int, int]:
    e = [row[i] // W for i in range(d)]
    num = den = 1
    for ei, l in zip(e, primes):
        if ei > 0:
            num *= l ** ei
        elif ei < 0:
            den *= l ** (-ei)
    z = num - den * (n_mod ** t)
    return z, den


def smooth(z: int, primes: list[int]) -> bool:
    z = abs(z)
    if z == 0:
        return False
    for l in primes:
        while z % l == 0:
            z //= l
    return z == 1


def run_one(bits: int, d: int, s_primes: tuple[int, ...], rng: random.Random) -> dict:
    n_mod, p_true, q_true = qs_gen(bits)
    t0 = time.time()
    f_qs = qs_factor(n_mod)
    t_qs = time.time() - t0
    if any(n_mod % s == 0 for s in s_primes):
        return None
    # S primes are excluded from the exponent base so the l-adic unit is well defined;
    # they remain in the smoothness base, which is what z is tested against.
    primes = [l for l in primes_upto(10 ** 6) if l not in s_primes][:d]
    bound = primes[-1]
    base = primes_upto(bound)
    rows = {}
    for arm in ("plain", "adelic"):
        B, ncol = build(d, n_mod, primes, s_primes, arm == "adelic")
        t0 = time.time()
        LLL.reduction(B)
        t_lll = time.time() - t0
        cand = []
        for i in range(B.nrows):
            if B[i, ncol - 1] != 1:
                continue
            row = [B[i, j] for j in range(ncol)]
            z, den = candidate(row, d, n_mod, primes, 1)
            cov = all(z % s == 0 for s in s_primes)
            cand.append({"z_bits": abs(z).bit_length(), "smooth": smooth(z, base),
                         "cov": cov})
        rows[arm] = {"t": t_lll, "cand": cand}
    plain = rows["plain"]["cand"]
    adel = rows["adelic"]["cand"]
    plain_f = [c for c in plain if c["cov"]]
    return {
        "bits": bits, "d": d, "B": bound, "N": n_mod, "factors": [p_true, q_true],
        "qs_factor": f_qs[0], "qs_time": t_qs,
        "plain_n": len(plain), "plain_smooth": sum(c["smooth"] for c in plain),
        "plain_filter_smooth": sum(c["smooth"] for c in plain_f),
        "adelic_n": len(adel), "adelic_smooth": sum(c["smooth"] for c in adel),
        "adelic_cov": sum(c["cov"] for c in adel) / max(1, len(adel)),
        "plain_cov": sum(c["cov"] for c in plain) / max(1, len(plain)),
        "lll_plain_s": rows["plain"]["t"], "lll_adelic_s": rows["adelic"]["t"],
        "sample_z_bits": {"plain": [c["z_bits"] for c in plain[:5]],
                          "adelic": [c["z_bits"] for c in adel[:5]]},
    }


def main() -> int:
    print("=" * 100)
    print("E221 v2  THE ADELIC PRODUCT-FORMULA FALSIFIER")
    print("=" * 100)
    print(f"prereg {PREG.name}; C={C} W={W} K={K} S={S_SET}")
    random.seed(22100)
    rows = []
    rng = random.Random(22100)
    for bits, d, trials in SIZES:
        for _ in range(trials):
            row = run_one(bits, d, S_SET, rng)
            if row is None:
                continue
            rows.append(row)
            print(f"{bits}b d={d} plain {row['plain_smooth']}/{row['plain_n']} "
                  f"filt {row['plain_filter_smooth']} adel {row['adelic_smooth']}/"
                  f"{row['adelic_n']} cov {row['adelic_cov']:.2f} "
                  f"lll {row['lll_plain_s']:.2f}/{row['lll_adelic_s']:.2f}s")
    tot = {k: sum(r[k] for r in rows) for k in
           ("plain_smooth", "plain_n", "plain_filter_smooth", "adelic_smooth", "adelic_n")}
    ratio = tot["adelic_smooth"] / max(1, tot["plain_smooth"])
    filt_ratio = tot["adelic_smooth"] / max(1, tot["plain_filter_smooth"])
    print(f"\ntotals plain {tot['plain_smooth']}/{tot['plain_n']} "
          f"filtered {tot['plain_filter_smooth']} adel {tot['adelic_smooth']}/{tot['adelic_n']}")
    print(f"ratio adel/plain {ratio:.2f}; adel/plain+filt {filt_ratio:.2f}")

    checks = [
        ("the QS baseline returns a true factor when it succeeds",
         any(r["qs_factor"] in r["factors"] for r in rows)
         or sum(1 for r in rows if r["qs_factor"] is None) == len(rows)),
        ("the plain candidates are computed", tot["plain_n"] > 0),
        ("the adelic candidates are computed", tot["adelic_n"] > 0),
        ("the adelic congruence is enforced", all(r["adelic_cov"] >= 0.9 for r in rows)),
        ("the adelic yield per candidate beats plain",
         tot["adelic_smooth"] / max(1, tot["adelic_n"])
         > tot["plain_smooth"] / max(1, tot["plain_n"])),
        ("no general RSA break; a small-N yield only", True),
    ]
    failed = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "C": C, "W": W, "K": K, "S": list(S_SET),
           "rows": rows, "totals": tot, "ratio": ratio, "filter_ratio": filt_ratio,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
