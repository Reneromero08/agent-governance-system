#!/usr/bin/env python3
"""
Experiment V26 - character-structure estimator search.

V25 established that the aligned objective (the Fourier spectrum of
s(x) = a^x mod N) costs O(N^1.5) samples and loses to trial division on 32/32
instances. This experiment asks the remaining question:

  can any character-based functional computable in poly(log N) from (N, a)
  alone recover the order r, without factoring N?

Parts:

  A  honest classical baseline with measured operation counts:
     trial division (analytic), Fermat (analytic), Pollard rho, Pollard p-1.
     QS, ECM and NFS are cited, not measured; the NFS figure is an estimate
     from its L[1/3] law and is labelled as such.
  B  which structure each algorithm uses.
  C  the character ladder:
       C1 Jacobi symbol is computable in poly(log N)
       C2 a square-root oracle alone factors N (Rabin)
       C3 knowing phi(N) factors N in closed form
       C4 the k-th power symbol is nontrivial only when gcd(k, p-1) > 1,
          which already requires the factors
  D  the verification-versus-search asymmetry for the Gauss/Ramanujan identity
  E  the spectral method's budget compared against the measured baseline

NumPy not required. Standard library only.
"""
import json
import math
import random
from math import gcd, isqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "exp_v26_character_results.json"


# --------------------------------------------------------------------------
# number theory helpers
# --------------------------------------------------------------------------
def is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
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


def gen_prime(bits, rng, blum=True):
    while True:
        n = rng.getrandbits(bits) | (1 << (bits - 1)) | 1
        if blum and n % 4 != 3:
            continue
        if is_prime(n):
            return n


def primes_upto(n):
    if n < 2:
        return []
    s = bytearray([1]) * (n + 1)
    s[0] = s[1] = 0
    for i in range(2, isqrt(n) + 1):
        if s[i]:
            s[i * i::i] = bytearray(len(s[i * i::i]))
    return [i for i in range(n + 1) if s[i]]


def jacobi(a, n, counter=None):
    if n <= 0 or n % 2 == 0:
        raise ValueError("jacobi needs odd positive modulus")
    a %= n
    r = 1
    while a:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5):
                r = -r
            if counter is not None:
                counter[0] += 1
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3:
            r = -r
        a %= n
        if counter is not None:
            counter[0] += 1
    return r if n == 1 else 0


# --------------------------------------------------------------------------
# A. classical algorithms with operation counts (modular multiplications)
# --------------------------------------------------------------------------
def trial_division_count(N):
    """Analytic: the scan stops at the smallest prime factor."""
    d = 2
    while d * d <= N:
        if N % d == 0:
            return d, d - 1
        d += 1
    return None, 0


def fermat_count(N):
    """Analytic: the number of Fermat steps to reach the factor pair."""
    a = isqrt(N)
    if a * a < N:
        a += 1
    steps = 0
    while True:
        b2 = a * a - N
        b = isqrt(b2)
        if b * b == b2:
            return a - b, steps
        a += 1
        steps += 1


def pollard_rho(N, seed=2, c=1, counter=None):
    if counter is None:
        counter = [0]
    if N % 2 == 0:
        return 2, counter[0]
    y, m = seed, 128
    g = r = q = 1
    x = ys = y
    while g == 1:
        x = y
        for _ in range(r):
            y = (y * y + c) % N
            counter[0] += 1
        k = 0
        while k < r and g == 1:
            ys = y
            for _ in range(min(m, r - k)):
                y = (y * y + c) % N
                counter[0] += 1
                q = q * abs(x - y) % N
                counter[0] += 1
            g = gcd(q, N)
            k += m
        r *= 2
    if g == N:
        while True:
            ys = (ys * ys + c) % N
            counter[0] += 1
            g = gcd(abs(x - ys), N)
            if g > 1:
                break
    return (g if 1 < g < N else None), counter[0]


def pollard_pm1(N, B1=5000, counter=None):
    if counter is None:
        counter = [0]
    a = 2
    for p in primes_upto(B1):
        e = max(1, int(math.log(N) / math.log(p)))
        for _ in range(e):
            a = pow(a, p, N)
            counter[0] += max(1, p.bit_length())
    g = gcd(a - 1, N)
    return (g if 1 < g < N else None), counter[0]


def nfs_estimate(N):
    """L_N[1/3, 1.923] operation estimate. Cited law, not a measurement."""
    ln = math.log(N)
    lln = math.log(ln)
    if ln <= 0:
        return None
    return math.exp(1.923 * ln ** (1 / 3) * lln ** (2 / 3))


# --------------------------------------------------------------------------
# C. character ladder
# --------------------------------------------------------------------------
def tonelli_shanks(n, prime):
    """Square root of n mod an odd prime, or None if n is a non-residue."""
    n %= prime
    if n == 0:
        return 0
    if pow(n, (prime - 1) // 2, prime) != 1:
        return None
    if prime % 4 == 3:
        return pow(n, (prime + 1) // 4, prime)
    q, s = prime - 1, 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while pow(z, (prime - 1) // 2, prime) != prime - 1:
        z += 1
    m, c = s, pow(z, q, prime)
    t, r = pow(n, q, prime), pow(n, (q + 1) // 2, prime)
    while t != 1:
        i, t2 = 0, t
        while t2 != 1:
            t2 = t2 * t2 % prime
            i += 1
        b = pow(c, 1 << (m - i - 1), prime)
        m, c = i, b * b % prime
        t = t * c % prime
        r = r * b % prime
    return r


def sqrt_oracle(a, N, p):
    """Return a square root of a mod N, using the secret factor p."""
    q = N // p
    rp, rq = tonelli_shanks(a, p), tonelli_shanks(a, q)
    if rp is None or rq is None:
        return None
    m1, m2 = pow(q, -1, p), pow(p, -1, q)
    return (rp * q * m1 + rq * p * m2) % N


def rabin_factor(N, p, rng, tries=80):
    """Factor N using only a square-root oracle."""
    for _ in range(tries):
        x = rng.randrange(2, N)
        if gcd(x, N) != 1:
            # a lucky gcd does not use the oracle; skip it
            continue
        a = x * x % N
        y = sqrt_oracle(a, N, p)
        if y is None:
            continue
        g = gcd(abs(x - y), N)
        if 1 < g < N:
            return g, "nontrivial-sqrt-of-one"
    return None, "failed"


def factor_from_phi(N, phi):
    """phi(N) and N give p + q, then a quadratic."""
    s = N - phi + 1
    disc = s * s - 4 * N
    if disc < 0:
        return None
    r = isqrt(disc)
    if r * r != disc:
        return None
    p, q = (s - r) // 2, (s + r) // 2
    if p * q == N and p > 1:
        return p
    return None


def symbol_nontriviality(N, p, q, ks=(2, 3, 4, 5, 7, 11)):
    rows = []
    phi = (p - 1) * (q - 1)
    for k in ks:
        g1, g2 = gcd(k, p - 1), gcd(k, q - 1)
        rows.append({
            "k": k, "gcd_k_p_minus_1": g1, "gcd_k_q_minus_1": g2,
            "nontrivial": bool(g1 > 1 or g2 > 1),
            "k_divides_phi": phi % k == 0,
        })
    return rows


def ramanujan_sum(q, n):
    """c_q(n) = sum over coprime k of exp(2 pi i k n / q)."""
    total = 0.0 + 0.0j
    for k in range(1, q + 1):
        if gcd(k, q) == 1:
            total += complex(math.cos(2 * math.pi * k * n / q),
                             math.sin(2 * math.pi * k * n / q))
    return total


# --------------------------------------------------------------------------
def main():
    print("=" * 104)
    print("EXPERIMENT V26 - CHARACTER-STRUCTURE ESTIMATOR SEARCH")
    print("=" * 104)
    rng = random.Random(20261129)
    out = {"A": [], "C": [], "D": [], "E": []}

    # ---- A: classical baseline
    print("\n  A. classical baseline, measured operation counts")
    print(f"  {'bits':>5} {'N':>22} {'trial':>12} {'Fer':>8} {'rho':>9} "
          f"{'p-1':>9} {'NFS est':>10} {'rho ok':>7}")
    print("  " + "-" * 92)
    for bits in (16, 20, 24, 28):
        p = gen_prime(bits, rng)
        q = gen_prime(bits, rng)
        while q == p:
            q = gen_prime(bits, rng)
        N = p * q
        _, trial_ops = trial_division_count(N)
        _, fer_ops = fermat_count(N)
        g_rho, rho_ops = pollard_rho(N)
        g_pm1, pm1_ops = pollard_pm1(N)
        nfs = nfs_estimate(N)
        ok = g_rho in (p, q)
        print(f"  {2 * bits:>5} {N:>22} {trial_ops:>12} {fer_ops:>8} "
              f"{rho_ops:>9} {pm1_ops:>9} {nfs:>10.0f} {str(ok):>7}")
        out["A"].append({
            "bits": 2 * bits, "N": N, "p": p, "q": q,
            "trial_ops": trial_ops, "fermat_ops": fer_ops,
            "rho_ops": rho_ops, "rho_found": ok,
            "pm1_ops": pm1_ops, "pm1_found": g_pm1 in (p, q),
            "nfs_estimate_ops": nfs,
        })

    # ---- C: character ladder
    print("\n  C. the character ladder")
    c1_ops = []
    for N in (91, 851, 1909, 1046527, 1609564669):
        counter = [0]
        vals = [jacobi(a, N, counter) for a in range(2, 40)]
        c1_ops.append({"N": N, "jacobi_ops": counter[0],
                       "log2_N": math.log2(N)})
        print(f"    C1 N={N:<12} jacobi over 38 bases: {counter[0]:>3} ops "
              f"(log2 N = {math.log2(N):.1f})")

    print("\n    C2 square-root oracle alone factors N (Rabin)")
    for N, p, q in ((91, 7, 13), (77, 7, 11), (713, 23, 31),
                    (2021, 43, 47), (10403, 101, 103)):
        g, how = rabin_factor(N, p, rng)
        print(f"      N={N:<8} recovered {g} via {how} (true {p},{q})")
        out["C"].append({"test": "rabin", "N": N, "recovered": g,
                         "true": [p, q], "ok": g in (p, q)})

    print("\n    C3 phi(N) factors N in closed form")
    for N, p, q in ((91, 7, 13), (851, 23, 37), (1909, 23, 83)):
        phi = (p - 1) * (q - 1)
        g = factor_from_phi(N, phi)
        print(f"      N={N:<8} phi={phi:<8} recovered {g} "
              f"(true {p},{q})")
        out["C"].append({"test": "phi", "N": N, "recovered": g,
                         "true": [p, q], "ok": g in (p, q)})

    print("\n    C4 k-th power symbol nontrivial iff gcd(k, p-1) > 1")
    for N, p, q in ((91, 7, 13), (851, 23, 37), (1909, 23, 83)):
        rows = symbol_nontriviality(N, p, q)
        line = " ".join(f"k={r['k']}:{'Y' if r['nontrivial'] else 'n'}"
                        for r in rows)
        print(f"      N={N:<8} {line}")
        out["C"].append({"test": "symbol", "N": N, "rows": rows})

    # ---- D: verification versus search
    print("\n    D. verification versus search for the order identity")
    print(f"      {'N':>8} {'r':>6} {'verify ops':>11} {'search ops':>11} "
          f"{'search/verify':>14}")
    for N in (91, 143, 391, 851, 1909, 2021):
        r = 1
        x = 2 % N
        while x != 1:
            x = x * 2 % N
            r += 1
        verify = max(1, r.bit_length())
        print(f"      {N:>8} {r:>6} {verify:>11} {r:>11} {r / verify:>14.1f}")
        out["D"].append({"N": N, "r": r, "verify_ops": verify,
                         "search_ops": r, "ratio": r / verify})
    print("      given r, a^r = 1 mod N costs O(log r); finding r costs O(r).")
    print("      the Ramanujan closed form c_q(d) = mu(q/g) phi(q)/phi(q/g)")
    print("      needs q, so it is a verification identity, not a search one.")

    # ---- E: the spectral budget against the measured baseline
    print("\n  E. spectral budget M_min ~ N^1.5 against the measured baseline")
    print(f"  {'bits':>5} {'N':>16} {'M_min est':>14} {'trial':>10} "
          f"{'rho':>8} {'M_min/rho':>12}")
    print("  " + "-" * 70)
    for row in out["A"]:
        N = row["N"]
        m_est = N ** 1.516
        ratio = m_est / max(1, row["rho_ops"])
        print(f"  {row['bits']:>5} {N:>16} {m_est:>14.3e} "
              f"{row['trial_ops']:>10} {row['rho_ops']:>8} {ratio:>12.3e}")
        out["E"].append({"N": N, "M_min_estimate": m_est,
                         "trial_ops": row["trial_ops"],
                         "rho_ops": row["rho_ops"],
                         "ratio_over_rho": ratio})

    # ---- F: where does NFS actually overtake rho?
    print("\n  F. NFS estimate versus measured rho scaling")
    print(f"  {'bits':>6} {'NFS est':>14} {'rho ~ sqrt(p)':>15} {'NFS wins':>9}")
    print("  " + "-" * 50)
    for bits in (32, 48, 64, 80, 96, 128, 160, 192, 256):
        N = 2 ** bits
        nfs = nfs_estimate(N)
        p = 2 ** (bits // 2)
        rho = math.sqrt(p)
        print(f"  {bits:>6} {nfs:>14.3e} {rho:>15.3e} "
              f"{str(nfs < rho):>9}")
        out.setdefault("F", []).append({"bits": bits, "nfs": nfs,
                                        "rho": rho, "nfs_wins": nfs < rho})

    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\n  wrote {OUT}")


if __name__ == "__main__":
    main()
