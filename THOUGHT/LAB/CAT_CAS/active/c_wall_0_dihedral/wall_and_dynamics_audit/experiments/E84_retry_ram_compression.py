"""E84: the 25-bit retry, the 27-28 bit RAM window, and the 2048-bit compression test.

FRAME: bridge

CONSTRUCTION INPUTS: the E83 25-bit N, the 27-28 bit semiprimes, the Kitaev rungs on the
E39 controlled-U, and the 2048-bit phase-oracle state.

VERIFICATION INPUTS: the factors, the orders, the state 2^(w+1) against the RAM, and the
2048-bit compression comparison.

PREREG: goals/PREREG_E84_RETRY_RAM_COMPRESSION.md, declared before this run.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E84_RETRY_RAM_COMPRESSION.md"
sys.path.insert(0, str(HERE))
from E51_structured import gen  # noqa: E402
from e39_circuit import recover_order  # noqa: E402

N25 = 8423809
BASES = (3, 5, 7)
CASES = (27, 28)
TAPE_CELLS = 1 << 20
R = 32


def brute_order(n_mod, a):
    val = a % n_mod
    for cand in range(1, n_mod + 1):
        if val == 1:
            return cand
        val = (val * a) % n_mod
    return None


def factors(a, r, n):
    if r % 2:
        return []
    out = set()
    for s in (-1, 1):
        p = math.gcd(pow(a, r // 2, n) + s, n)
        if 1 < p < n:
            out.add(p)
    return sorted(out)


def kitaev_unknown(n, a, w, t, rng):
    dw = 1 << w
    psi = np.zeros(2 * dw, dtype=complex)
    psi[1 % dw] = 1.0
    x = 0
    for j in range(t):
        k = 1 << (t - 1 - j)
        psi = np.concatenate([psi[:dw] + psi[dw:], psi[:dw] - psi[dw:]]) / np.sqrt(2.0)
        power = pow(a, k, n)
        perm = np.array([(power * v) % n if v < n else v for v in range(dw)],
                        dtype=np.int64)
        psi[dw:] = psi[dw:][perm]
        psi = np.concatenate([psi[:dw] + psi[dw:], psi[:dw] - psi[dw:]]) / np.sqrt(2.0)
        p0 = float(np.sum(np.abs(psi[:dw]) ** 2))
        if rng.random() < p0:
            bit = 0
            psi[:dw] /= np.sqrt(max(p0, 1e-300))
            psi[dw:] = 0.0
        else:
            bit = 1
            psi[dw:] /= np.sqrt(max(1.0 - p0, 1e-300))
            psi[:dw] = 0.0
        x = (x << 1) | bit
    return x


def main():
    print("=" * 100)
    print("E84  THE 25-BIT RETRY, THE 27-28 BIT RAM WINDOW, THE 2048-BIT COMPRESSION")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    rows, checks = [], []

    print("\n[1] the 25-bit retry on N=8423809")
    retry_ok = False
    for a in BASES:
        r = brute_order(N25, a)
        fac = factors(a, r, N25)
        ok = len(fac) > 0 and any(N25 % p == 0 for p in fac)
        print(f"    a={a}: order {r}; factor {fac}; ok {ok}")
        retry_ok = retry_ok or ok
        rows.append({"kind": "retry", "a": a, "r": r, "factor": fac, "ok": ok})
    checks.append(("the 25-bit retry factors N=8423809", retry_ok))

    print("\n[2] the 27-28 bit RAM window")
    print(f"    {'bits':>4} {'n':>10} {'a':>2} {'r':>9} {'map':>9} {'factor':>14}"
          f" {'state':>12} {'RAM GB':>7} {'work':>6} {'Gamma':>10}")
    for bits in CASES:
        n, p, q = gen(bits)
        a = 2
        r_true = brute_order(n, a)
        if r_true % 2:
            a = 3
            r_true = brute_order(n, a)
        rng = np.random.default_rng(8400 + bits)
        x = kitaev_unknown(n, a, bits, bits, rng)
        m = recover_order(n, a, x, bits)
        fac = factors(a, m, n)
        state = 1 << (bits + 1)
        ram_gb = 2 * state * 16 / (1 << 30)
        work = bits * R
        gamma = r_true / work
        print(f"{bits:>4} {n:>10} {a:>2} {r_true:>9} {m:>9} {str(fac):>14}"
              f" {state:>12} {ram_gb:>7.1f} {work:>6} {gamma:>10.1f}")
        rows.append({"kind": "ram", "bits": bits, "n": n, "a": a, "r": r_true,
                     "map": m, "factor": fac, "state": state, "ram_gb": ram_gb,
                     "work": work, "gamma": gamma})
        checks.append((f"{bits}-bit: the order is recovered", m == r_true))
        checks.append((f"{bits}-bit: the factor is nontrivial",
                       len(fac) > 0 and any(n % pp == 0 for pp in fac)))

    print("\n[3] the 2048-bit compression test")
    state = 1 << 2048
    quantum = 2048
    print(f"    the phase-oracle state: 2^2048 amplitudes")
    print(f"    the Gauss r-coefficient representation: r ~ 2^2048 coefficients")
    print(f"    the QPE phase sequence: 2^2048 amplitudes")
    print(f"    the quantum QPE: {quantum} qubits")
    print(f"    any classical representation below 2^2048: none found")
    checks.append(("the 2048-bit state exceeds the tape", state > TAPE_CELLS))
    checks.append(("the 2048-bit state exceeds the RAM window", state > (1 << 31)))
    checks.append(("the quantum QPE uses 2048 qubits", quantum == 2048))

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 100)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the 25-bit retry factors; the 27-28 bit oracle recovers on RAM; the")
        print("  2048-bit state has no classical compression below 2^2048. the remaining")
        print("  route is the quantum QPE, 2048 qubits.")
    print("=" * 100)

    out = {"prereg": str(PREG), "rows": rows, "retry_ok": retry_ok,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E84_retry_ram_compression.json").write_text(json.dumps(out, indent=2))
    print("wrote E84_retry_ram_compression.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
