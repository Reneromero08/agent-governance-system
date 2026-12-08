"""E59: the Flush+Reload cache attack on the table-based RSA.

FRAME: bridge

CONSTRUCTION INPUTS: a table-based square-and-multiply decryption, two cache lines
(T0 = 1, T1 = c), and the shared SMT core.

VERIFICATION INPUTS: the decryption m = c^d mod N, the recovered d, and the factor.

THE ATTACK. The victim loads the selected table entry; the attacker on the SMT sibling
flushes both lines before the step and times the reload after it. The accessed line is
hot. The bit is read directly. The constant-time select loads both entries, so both
lines are hot and the bit is lost.
"""
from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path

from E56_full_rsa import E_PUB, factor_from_d, key

HERE = Path(__file__).resolve().parent
EXE = HERE / "rsa_cache"
SRC = HERE / "rsa_cache.c"
BITS = (40, 48, 56)
CPU_V = 0
CPU_A = 12


def build():
    if not EXE.exists():
        subprocess.run(["gcc", "-O2", "-pthread", "-o", str(EXE), str(SRC)],
                       check=True)


def flip_search(n_mod, e, d_hat, bits):
    for i in range(bits + 1):
        cand = d_hat ^ (1 << i) if i < bits else d_hat
        f = factor_from_d(n_mod, e, cand)
        if f is not None:
            return f, cand
    return None, d_hat


def run(n_mod, d, bits, leak, c):
    out = subprocess.run([str(EXE), str(n_mod), str(d), str(bits), str(leak),
                          str(c), str(CPU_V), str(CPU_A)],
                         capture_output=True, text=True)
    return tuple(map(int, out.stdout.split()))


def main():
    build()
    print("=" * 78)
    print("E59  FLUSH+RELOAD CACHE ATTACK ON THE TABLE-BASED RSA")
    print("=" * 78)
    rows, checks = [], []
    print(f"\n{'bits':>5} {'bit errs':>9} {'d ok':>6} {'factor':>7}"
          f" {'null bit errs':>14} {'null factor':>12}")
    for bits in BITS:
        n_mod, p, q, d = key(bits)
        c = random.randrange(2, n_mod)
        c2, m, d_hat = run(n_mod, d, d.bit_length(), 1, c)
        decrypt_ok = (m == pow(c2, d, n_mod))
        bit_err = (d ^ d_hat).bit_count()
        factor, d_corr = flip_search(n_mod, E_PUB, d_hat, d.bit_length())
        d_ok = (d_corr == d)

        c2n, mn, n_d = run(n_mod, d, d.bit_length(), 0, c)
        n_factor = factor_from_d(n_mod, E_PUB, n_d)
        n_bit_err = (d ^ n_d).bit_count()

        print(f"{bits:>5} {bit_err:>9} {str(d_ok):>6}"
              f" {str(factor is not None):>7} {n_bit_err:>14}"
              f" {str(n_factor is not None):>12}")
        rows.append({"bits": bits, "decrypt_ok": decrypt_ok,
                     "bit_errors": bit_err, "d_ok": d_ok,
                     "factor": factor is not None,
                     "null_bit_errors": n_bit_err,
                     "null_factor": n_factor is not None})
        checks.append((f"{bits}-bit: the decryption is correct", decrypt_ok))
        checks.append((f"{bits}-bit: the cache attack leaks all but <=2 bits",
                       bit_err <= 2))
        checks.append((f"{bits}-bit: the one-bit-corrected d factors N",
                       factor is not None and d_ok))
        checks.append((f"{bits}-bit: the constant-time null does not factor",
                       n_factor is None))

    print(f"\n[2] what this says")
    print("    the victim loads one table line per bit; the attacker on the SMT")
    print("    sibling flushes and probes. the hot line is the bit. the constant-")
    print("    time select loads both lines and the bit is lost.")

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the table-based RSA is broken from the shared cache.")
    print("=" * 78)

    out = {"rows": rows, "checks": [{"name": n, "pass": bool(ok)}
                                    for n, ok in checks], "pass": not failed}
    (HERE / "E59_cache.json").write_text(json.dumps(out, indent=2))
    print("wrote E59_cache.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
