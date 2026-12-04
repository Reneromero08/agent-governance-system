#!/usr/bin/env python3
"""
Experiment J — the section generator: a delay-line self-homodyne.

The previous pass showed the public bundle is trivial: the gauge-invariant
trace, the Kerr output, and the entanglement spectrum are even. The remaining
question is whether a public process can produce a section (a choice of cycle)
that is correlated with d.

A delay-line self-homodyne is the simplest candidate. It splits the signal,
delays one arm by Delta steps, and measures the phase of the interference term

    E_k^* E_{k+Delta}.

For a coherent state E_k = exp(2*pi*i*k*d/N), the phase is 2*pi*Delta*d/N,
independent of k. The delay Delta is a public choice, not a d-dependent
reference. For the real public state E_k = cos(2*pi*k*d/N), the interference
term is real, so its phase is 0 or pi, and the pattern is even under
d -> N-d. For a diagonal mixture, the interference term averages to zero.

The catch is phase precision. To resolve d among N phases, the homodyne
needs phase precision ~ 1/N. With mu photons, the shot-noise phase error is
1/sqrt(mu), so the photon cost is ~ N^2. This is worse than the grating's
O(sqrt(N)) samples.

NumPy only.
"""
import json
import math
from pathlib import Path

import numpy as np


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
    for _ in range(12):
        a = np.random.randint(2, min(n - 1, 1_000_000))
        x = pow(int(a), d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def factor_small(n):
    f = {}
    d = 2
    while d * d <= n:
        while n % d == 0:
            f[d] = f.get(d, 0) + 1
            n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        f[n] = f.get(n, 0) + 1
    return f


def order(a, p):
    o = p - 1
    for q, e in factor_small(p - 1).items():
        for _ in range(e):
            if o % q == 0 and pow(a, o // q, p) == 1:
                o //= q
            else:
                break
    return o


def pure_state(N, d, Delta):
    k = np.arange(N)
    E = np.exp(2j * math.pi * k * d / N)
    return E * np.conj(np.roll(E, -Delta))


def real_state(N, d, Delta):
    k = np.arange(N)
    E = np.cos(2 * math.pi * k * d / N)
    return E * np.roll(E, -Delta)


def phase_of_interference(z):
    """The phase of the interference term, averaged over k."""
    return float(np.angle(np.mean(z)))


def success_probability(N, mu, Delta=1, n_sigma=1.0):
    """Probability that a Gaussian phase estimate with std 1/sqrt(mu)
    lands within pi/(N*Delta) of the true phase."""
    sigma = 1.0 / math.sqrt(mu)
    arg = (math.pi / (N * Delta)) / (sigma * math.sqrt(2.0))
    return math.erf(arg)


def main():
    print("=" * 104)
    print("EXPERIMENT J — DELAY-LINE SELF-HOMODYNE / SECTION GENERATOR")
    print("=" * 104)
    out = []
    for N, p, a in ((15, 3, 2), (21, 3, 2), (35, 5, 2)):
        rp = order(a, p)
        d = ((pow(a, rp, N) - 1) // p) % N
        if d == 0:
            d = 2
        Delta = 1
        z_pure_d = pure_state(N, d, Delta)
        z_pure_nd = pure_state(N, N - d, Delta)
        z_real_d = real_state(N, d, Delta)
        z_real_nd = real_state(N, N - d, Delta)

        ph_pure_d = phase_of_interference(z_pure_d)
        ph_pure_nd = phase_of_interference(z_pure_nd)
        ph_real_d = phase_of_interference(z_real_d)
        ph_real_nd = phase_of_interference(z_real_nd)

        print(f"\nN={N}, a={a}, d={d}, N-d={N-d}, Delta={Delta}")
        print(f"  pure state: phase(d)={ph_pure_d:+.6f}, "
              f"phase(N-d)={ph_pure_nd:+.6f}, "
              f"sum={ph_pure_d+ph_pure_nd:+.2e}")
        print(f"  real state: phase(d)={ph_real_d:+.6f}, "
              f"phase(N-d)={ph_real_nd:+.6f}, "
              f"diff={ph_real_d-ph_real_nd:+.2e}")
        print(f"  expected pure phase: {2*math.pi*Delta*d/N:+.6f}")

        # phase-estimation cost
        print(f"\n  phase precision cost (Delta={Delta}):")
        print(f"  {'mu':>10} {'mu/N^2':>9} {'sigma':>10} "
              f"{'P(correct)':>11}")
        print("  " + "-" * 44)
        rows = []
        for mu in (N, N * N // 4, N * N, 4 * N * N, 16 * N * N):
            sigma = 1.0 / math.sqrt(mu)
            prob = success_probability(N, mu, Delta)
            print(f"  {mu:>10} {mu/(N*N):>9.3f} {sigma:>10.5f} "
                  f"{prob:>11.5f}")
            rows.append({"mu": mu, "mu_over_N2": mu / (N * N),
                         "sigma": sigma, "prob": prob})

        # probability at mu=N (one photon per mode)
        p_one = success_probability(N, N, Delta)
        print(f"  P(correct) at mu=N (one photon per mode) = {p_one:.5f}")
        print(f"  P(correct) at mu=N^2 = "
              f"{success_probability(N, N*N, Delta):.5f}")

        out.append({
            "N": N, "d": d, "Delta": Delta,
            "phase_pure_d": ph_pure_d, "phase_pure_nd": ph_pure_nd,
            "phase_sum": ph_pure_d + ph_pure_nd,
            "phase_real_d": ph_real_d, "phase_real_nd": ph_real_nd,
            "phase_real_diff": ph_real_d - ph_real_nd,
            "cost_rows": rows,
            "prob_at_mu_N": p_one,
            "prob_at_mu_N2": success_probability(N, N * N, Delta),
        })

    with open(Path(__file__).with_name("exp_j_selfhomodyne_results.json"), "w") as f:
        json.dump(out, f, indent=1)

    print("\n" + "=" * 104)
    print("J VERDICT")
    print("=" * 104)
    print("  - the pure coherent state's interference phase is 2*pi*Delta*d/N,")
    print("    and it flips sign for N-d. A delay-line self-homodyne can read")
    print("    the orientation from the sign, with the delay as a public choice.")
    print("  - the real public state's interference term is real, so its phase")
    print("    is 0 or pi and the pattern is even under d -> N-d. The diagonal")
    print("    mixture has no interference at all.")
    print("  - the catch is phase precision: resolving d among N phases needs")
    print("    sigma ~ 1/N, hence mu ~ N^2 photons. At mu=N (one photon per")
    print("    mode) the success probability is near chance for large N.")
    print("  - the section generator exists, but it is not free: it requires")
    print("    coherence (the hidden quadrature) and O(N^2) phase precision.")
    print("    The current .holo public data is not coherent, so the generator")
    print("    has nothing to amplify.")


if __name__ == "__main__":
    main()
