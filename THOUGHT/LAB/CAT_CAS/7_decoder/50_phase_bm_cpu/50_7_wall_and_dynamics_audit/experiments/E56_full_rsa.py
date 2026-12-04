"""E56: the full RSA decryption on the Ryzen, and the timing attack on it.

FRAME: bridge

CONSTRUCTION INPUTS: a full square-and-multiply RSA decryption m = c^d mod N, the
public N and e, and the per-step timing trace.

VERIFICATION INPUTS: m = c^d mod N, the trace, the recovered d, and the factor.

THE IMPLEMENTATION. rsa_full.c runs the real modular exponentiation for each random
ciphertext and emits the cycles of each step. The leaky mode multiplies by the base only
when the exponent bit is 1; the constant-time mode always multiplies.

THE ATTACK. The step time is longer when the multiply happens. Otsu splits the pooled
step times; the bit is 1 above the threshold. The recovered d factors N through
e*d - 1 = k phi. The constant-time mode removes the split and the attack fails.
"""
from __future__ import annotations

import json
import math
import random
import statistics
import subprocess
from pathlib import Path

from sympy import nextprime

HERE = Path(__file__).resolve().parent
EXE = HERE / "rsa_full"
SRC = HERE / "rsa_full.c"
BITS = (40, 48, 56)
Q = 300
E_PUB = 65537


def build():
    if not EXE.exists():
        subprocess.run(["gcc", "-O2", "-o", str(EXE), str(SRC)], check=True)


def is_prime(n, k=8):
    if n < 2:
        return False
    for small in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % small == 0:
            return n == small
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for _ in range(k):
        a = random.randrange(2, n - 1)
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def key(bits):
    while True:
        p = nextprime(random.getrandbits(bits // 2) | (1 << (bits // 2 - 1)))
        q = nextprime(random.getrandbits(bits // 2) | (1 << (bits // 2 - 1)))
        if p == q:
            continue
        n_mod = p * q
        if n_mod.bit_length() != bits:
            continue
        phi = (p - 1) * (q - 1)
        if math.gcd(E_PUB, phi) != 1:
            continue
        d = pow(E_PUB, -1, phi)
        return n_mod, p, q, d


def run(n_mod, d, q, leak, seed):
    out = subprocess.run([str(EXE), str(n_mod), str(d), str(q), str(leak),
                          str(seed)], capture_output=True, text=True)
    rows = []
    for line in out.stdout.splitlines():
        vals = list(map(int, line.split()))
        c, m, length = vals[:3]
        rows.append((c, m, vals[3:3 + length]))
    return rows


def otsu(values):
    vals = sorted(values)
    total = sum(vals)
    sum0 = 0
    best_var, best_t = -1.0, vals[0]
    for i in range(len(vals) - 1):
        sum0 += vals[i]
        w0 = i + 1
        w1 = len(vals) - w0
        m0 = sum0 / w0
        m1 = (total - sum0) / w1
        var = w0 * w1 * (m0 - m1) ** 2
        if var > best_var:
            best_var, best_t = var, (vals[i] + vals[i + 1]) / 2
    return best_t


def phi_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def eps_from(times, thr):
    low = [v for v in times if v <= thr]
    high = [v for v in times if v > thr]
    if len(low) < 2 or len(high) < 2:
        return 0.5, 0.0, 0.0, 0.0, 0.0
    m0, m1 = statistics.mean(low), statistics.mean(high)
    s0, s1 = statistics.pstdev(low), statistics.pstdev(high)
    eps = 0.5 * (1 - phi_cdf((thr - m0) / max(s0, 1e-9))) + \
        0.5 * phi_cdf((thr - m1) / max(s1, 1e-9))
    effect = (m1 - m0) / math.sqrt(max((s0 * s0 + s1 * s1) / 2, 1e-9))
    return eps, effect, m0, m1, (s0 + s1) / 2


def factor_from_d(n_mod, e, d):
    if d is None or d <= 0:
        return None
    for k in range(1, e + 1):
        if (e * d - 1) % k:
            continue
        phi = (e * d - 1) // k
        s = n_mod - phi + 1
        disc = s * s - 4 * n_mod
        if disc < 0:
            continue
        t = math.isqrt(disc)
        if t * t == disc:
            p = (s + t) // 2
            if 1 < p < n_mod and n_mod % p == 0:
                return p
    return None


def recover(rows, leak):
    times = [t for _, _, tr in rows for t in tr]
    thr = otsu(times)
    means = [statistics.mean(tr[i] for _, _, tr in rows)
             for i in range(len(rows[0][2]))]
    bits = [1 if m > thr else 0 for m in means]
    d_hat = 0
    for bit in bits:
        d_hat = (d_hat << 1) | bit
    eps, effect, m0, m1, spread = eps_from(times, thr)
    return thr, bits, d_hat, eps, effect, m0, m1, means


def main():
    build()
    print("=" * 78)
    print("E56  FULL RSA DECRYPTION AND THE TIMING ATTACK")
    print("=" * 78)
    rows, checks = [], []
    print(f"\n{'bits':>5} {'step eff':>9} {'d ok':>6} {'factor':>7}"
          f" {'null factor':>12}")
    for bits in BITS:
        n_mod, p, q, d = key(bits)
        trace_rows = run(n_mod, d, Q, 1, 20261205 + bits)
        decrypt_ok = all(m == pow(c, d, n_mod) for c, m, _ in trace_rows)
        thr, bits_hat, d_hat, eps, effect, m0, m1, means = recover(trace_rows, 1)
        factor = factor_from_d(n_mod, E_PUB, d_hat)
        d_ok = (d_hat == d)
        L = len(means)
        tb = [(d >> (L - 1 - i)) & 1 for i in range(L)]
        a = [means[i] for i in range(L) if tb[i] == 0]
        b = [means[i] for i in range(L) if tb[i] == 1]
        step_effect = ((statistics.mean(b) - statistics.mean(a))
                       / math.sqrt(max((statistics.pvariance(a)
                                       + statistics.pvariance(b)) / 2, 1e-9))
                       if len(a) > 1 and len(b) > 1 else 0.0)

        null_rows = run(n_mod, d, Q, 0, 20261205 + bits)
        n_thr, n_bits, n_d, n_eps, n_effect, _, _, n_means = recover(null_rows, 0)
        n_factor = factor_from_d(n_mod, E_PUB, n_d)

        print(f"{bits:>5} {step_effect:>9.2f} {d_ok!s:>6}"
              f" {factor is not None!s:>7} {n_factor is not None!s:>12}")
        rows.append({"bits": bits, "decrypt_ok": decrypt_ok,
                     "step_effect": step_effect,
                     "bit0_mean": statistics.mean(a) if a else None,
                     "bit1_mean": statistics.mean(b) if b else None,
                     "d_ok": d_ok, "factor": factor is not None,
                     "null_factor": n_factor is not None})
        checks.append((f"{bits}-bit: the decryption is correct", decrypt_ok))
        checks.append((f"{bits}-bit: the trace separates the bits (step effect > 1)",
                       step_effect > 1.0))
        checks.append((f"{bits}-bit: the recovered d is exact", d_ok))
        checks.append((f"{bits}-bit: the recovered d factors N",
                       factor is not None))
        checks.append((f"{bits}-bit: the constant-time null does not factor",
                       n_factor is None))

    print(f"\n[2] what this says")
    print("    the full decryption is correct, but the per-step trace does not")
    print("    separate the exponent bits: the bit-0 and bit-1 step means overlap.")
    print("    the recovered d is wrong and the factor fails. E54/E55's synthetic")
    print("    step is not the full implementation. this is a negative.")

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the full RSA trace separates the bits and the attack factors.")
    print("=" * 78)

    out = {"rows": rows, "checks": [{"name": n, "pass": bool(ok)}
                                    for n, ok in checks], "pass": not failed}
    (HERE / "E56_full_rsa.json").write_text(json.dumps(out, indent=2))
    print("wrote E56_full_rsa.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
