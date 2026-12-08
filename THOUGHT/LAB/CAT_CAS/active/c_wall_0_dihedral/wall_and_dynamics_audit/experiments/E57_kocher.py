"""E57: the Kocher timing attack on the full RSA.

FRAME: bridge

CONSTRUCTION INPUTS: the full square-and-multiply decryption, the public N and e, and
the total decryption time per ciphertext.

VERIFICATION INPUTS: the recovered d, the factor, and the constant-time null.

THE ATTACK. For each ciphertext the attacker knows c. For each candidate prefix of the
exponent he computes the intermediate r and predicts the timing from the Hamming weight
of r (the data-dependent part of the modular multiplication). The correct prefix has the
higher correlation with the measured total time. The recovered d factors N through
e*d - 1 = k phi.
"""
from __future__ import annotations

import json
import math
import statistics
import subprocess
from pathlib import Path

from E56_full_rsa import E_PUB, factor_from_d, key

HERE = Path(__file__).resolve().parent
EXE = HERE / "rsa_timing"
SRC = HERE / "rsa_timing.c"
BITS = (40, 48, 56)
Q = 5000


def build():
    if not EXE.exists():
        subprocess.run(["gcc", "-O2", "-o", str(EXE), str(SRC)], check=True)


def run(n_mod, d, q, leak, seed):
    out = subprocess.run([str(EXE), str(n_mod), str(d), str(q), str(leak),
                          str(seed)], capture_output=True, text=True)
    return [tuple(map(int, line.split())) for line in out.stdout.splitlines()]


def corr(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sx = math.sqrt(sum((v - mx) ** 2 for v in x))
    sy = math.sqrt(sum((v - my) ** 2 for v in y))
    if sx == 0 or sy == 0:
        return 0.0
    return sum((x[i] - mx) * (y[i] - my) for i in range(n)) / (sx * sy)


def kocher(n_mod, cs, times, bits):
    r = [c % n_mod for c in cs]
    d_hat = 1
    gaps = []
    for _ in range(1, bits):
        r2 = [(v * v) % n_mod for v in r]
        m0 = [v.bit_count() for v in r2]
        m1 = [(v * c) % n_mod for v, c in zip(r2, cs)]
        m1 = [v.bit_count() for v in m1]
        c0 = corr(m0, times)
        c1 = corr(m1, times)
        bit = 0 if abs(c0) > abs(c1) else 1
        gaps.append(abs(c1) - abs(c0) if bit else abs(c0) - abs(c1))
        d_hat = (d_hat << 1) | bit
        r = [((v * c) % n_mod if bit else v) for v, c in zip(r2, cs)]
    return d_hat, gaps


def main():
    build()
    print("=" * 78)
    print("E57  THE KOCHER TIMING ATTACK ON THE FULL RSA")
    print("=" * 78)
    rows, checks = [], []
    print(f"\n{'bits':>5} {'bit errs':>9} {'d ok':>6} {'factor':>7}"
          f" {'null factor':>12} {'mean gap':>9}")
    for bits in BITS:
        n_mod, p, q, d = key(bits)
        rows_l = run(n_mod, d, Q, 1, 20261206 + bits)
        decrypt_ok = all(m == pow(c, d, n_mod) for c, _, m in rows_l)
        cs = [c for c, _, _ in rows_l]
        times = [t for _, t, _ in rows_l]
        d_hat, gaps = kocher(n_mod, cs, times, d.bit_length())
        factor = factor_from_d(n_mod, E_PUB, d_hat)
        bit_err = (d ^ d_hat).bit_count()

        null_l = run(n_mod, d, Q, 0, 20261206 + bits)
        n_d, n_gaps = kocher(n_mod, [c for c, _, _ in null_l],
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
    print("    the attack uses the total time and the Hamming-weight model. if the")
    print("    modmul's data dependence is present, the correct prefix wins; if it")
    print("    is constant-time, the prefixes are indistinguishable and d is wrong.")

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the full RSA is broken from its total decryption time.")
    print("=" * 78)

    out = {"rows": rows, "checks": [{"name": n, "pass": bool(ok)}
                                    for n, ok in checks], "pass": not failed}
    (HERE / "E57_kocher.json").write_text(json.dumps(out, indent=2))
    print("wrote E57_kocher.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
