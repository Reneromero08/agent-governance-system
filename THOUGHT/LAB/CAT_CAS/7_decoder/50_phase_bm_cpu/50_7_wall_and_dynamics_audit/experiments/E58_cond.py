"""E58: the Kocher attack on a conditional-subtraction modular exponentiation.

FRAME: bridge

CONSTRUCTION INPUTS: the full square-and-multiply decryption with a binary long-division
reduction (conditional subtraction), the public N and e, and the total decryption time.

VERIFICATION INPUTS: the recovered d, the factor, and the constant-time null.

THE MODEL. modmul_cond reduces a*b by 128 conditional subtractions; the number of
subtractions is popcount(q) with q = (a*b) // N. The attacker predicts, for each guessed
prefix of d, the sum of those counts and correlates it with the measured total time.
The correct prefix wins. The recovered d factors N.
"""
from __future__ import annotations

import json
import math
import statistics
import subprocess
from pathlib import Path

from E56_full_rsa import E_PUB, factor_from_d, key
from E57_kocher import corr

HERE = Path(__file__).resolve().parent
EXE = HERE / "rsa_cond"
SRC = HERE / "rsa_cond.c"
BITS = (40, 48, 56)
Q = 20000


def build():
    if not EXE.exists():
        subprocess.run(["gcc", "-O2", "-o", str(EXE), str(SRC)], check=True)


def run(n_mod, d, q, leak, seed):
    out = subprocess.run([str(EXE), str(n_mod), str(d), str(q), str(leak),
                          str(seed)], capture_output=True, text=True)
    return [tuple(map(int, line.split())) for line in out.stdout.splitlines()]


def kocher_cond(n_mod, cs, times, bits):
    r = [c % n_mod for c in cs]
    prefix = [0] * len(cs)
    d_hat = 1
    gaps = []
    for _ in range(1, bits):
        sq = [v * v for v in r]
        q0 = [x // n_mod for x in sq]
        r2 = [x % n_mod for x in sq]
        prod = [v * c for v, c in zip(r2, cs)]
        q1 = [x // n_mod for x in prod]
        cnt0 = [prefix[j] + q0[j].bit_count() for j in range(len(cs))]
        cnt1 = [prefix[j] + q0[j].bit_count() + q1[j].bit_count()
                for j in range(len(cs))]
        c0 = corr(cnt0, times)
        c1 = corr(cnt1, times)
        bit = 0 if abs(c0) > abs(c1) else 1
        gaps.append(abs(c1) - abs(c0) if bit else abs(c0) - abs(c1))
        d_hat = (d_hat << 1) | bit
        prefix = [cnt1[j] if bit else cnt0[j] for j in range(len(cs))]
        r = [prod[j] % n_mod if bit else r2[j] for j in range(len(cs))]
    return d_hat, gaps


def main():
    build()
    print("=" * 78)
    print("E58  KOCHER ON THE CONDITIONAL-SUBTRACTION MODPOW")
    print("=" * 78)
    rows, checks = [], []
    print(f"\n{'bits':>5} {'bit errs':>9} {'d ok':>6} {'factor':>7}"
          f" {'null factor':>12} {'mean gap':>9}")
    for bits in BITS:
        n_mod, p, q, d = key(bits)
        rows_l = run(n_mod, d, Q, 1, 20261207 + bits)
        decrypt_ok = all(m == pow(c, d, n_mod) for c, _, m in rows_l)
        cs = [c for c, _, _ in rows_l]
        times = [t for _, t, _ in rows_l]
        d_hat, gaps = kocher_cond(n_mod, cs, times, d.bit_length())
        factor = factor_from_d(n_mod, E_PUB, d_hat)
        bit_err = (d ^ d_hat).bit_count()

        null_l = run(n_mod, d, Q, 0, 20261207 + bits)
        n_d, n_gaps = kocher_cond(n_mod, [c for c, _, _ in null_l],
                                  [t for _, t, _ in null_l], d.bit_length())
        n_factor = factor_from_d(n_mod, E_PUB, n_d)

        print(f"{bits:>5} {bit_err:>9} {str(d_hat == d):>6}"
              f" {str(factor is not None):>7} {str(n_factor is not None):>12}"
              f" {statistics.mean(gaps):>9.4f}")
        rows.append({"bits": bits, "decrypt_ok": decrypt_ok,
                     "bit_errors": bit_err, "d_ok": d_hat == d,
                     "factor": factor is not None,
                     "null_factor": n_factor is not None,
                     "mean_gap": statistics.mean(gaps)})
        checks.append((f"{bits}-bit: the decryption is correct", decrypt_ok))
        checks.append((f"{bits}-bit: the Kocher attack recovers d exactly",
                       d_hat == d))
        checks.append((f"{bits}-bit: the recovered d factors N",
                       factor is not None))
        checks.append((f"{bits}-bit: the constant-time null does not factor",
                       n_factor is None))

    print(f"\n[2] what this says")
    print("    the reduction's conditional subtractions are counted by the quotient")
    print("    popcount. the correct prefix's count correlates with the total time.")
    print("    the constant-time mask removes the count and the attack fails.")

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the conditional-subtraction RSA is broken from total time.")
    print("=" * 78)

    out = {"rows": rows, "checks": [{"name": n, "pass": bool(ok)}
                                    for n, ok in checks], "pass": not failed}
    (HERE / "E58_cond.json").write_text(json.dumps(out, indent=2))
    print("wrote E58_cond.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
