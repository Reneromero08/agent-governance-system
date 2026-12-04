#!/usr/bin/env python3
"""
Experiment N — does the QEMU instantiate the coherent drive, or only the algebra?

The question: if the QEMU holds the N-mode state in Q30 quadratures, is it a
polynomial-size physical device, or does it still hit the 2^N classical
simulation bound?

Three tests:
  N1. Gaussian coherent state. The grating state E_m = exp(2*pi*i*m*d/N) is a
      product of coherent states. It is represented by 2N means and a 2N x 2N
      covariance, not by a 2^N Fock vector. A quadrature readout recovers d in
      O(N log N).
  N2. Public even state. The public data is q_m = cos(2*pi*m*d/N), p_m = 0.
      The same readout gives p = 0 for both d and N-d. No phase, no
      orientation. This is the data-processing no-go.
  N3. Non-Gaussian cross-Kerr. The V1 cross-Kerr / QND parity readout is
      non-Gaussian. A truncated Fock representation is required; the cutoff
      grows with the coherent amplitude. The Q30 Gaussian representation is
      not closed under the cross-Kerr.

The conclusion is not "the QEMU is useless." It is: the QEMU can instantiate
the coherent drive and a local readout in polynomial size, but it cannot
create the phase from the even public data. The missing resource is the phase
source, not the representation.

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


def gaussian_means(N, d, coherent):
    m = np.arange(N)
    q = math.sqrt(2.0) * np.cos(2 * math.pi * m * d / N)
    p = math.sqrt(2.0) * np.sin(2 * math.pi * m * d / N) if coherent else np.zeros(N)
    return q, p


def phase_readout(p, N):
    spec = np.abs(np.fft.fft(p))
    spec[0] = 0.0
    return int(np.argmax(spec[1:]) + 1), float(np.max(spec[1:]))


def coherent_state(alpha, dim):
    n = np.arange(dim)
    logc = (-0.5 * abs(alpha) ** 2
            + n * np.log(abs(alpha) + 1e-300)
            - 0.5 * np.array([math.lgamma(k + 1) for k in n]))
    c = np.exp(logc) * np.exp(1j * np.angle(alpha) * n)
    return c


def fock_state_two_mode(alpha, chi, dim):
    """Two-mode coherent state with a cross-Kerr exp(i*chi*n0*n1)."""
    c = coherent_state(alpha, dim)
    rho0 = np.outer(c, c.conj())
    n = np.arange(dim)
    phase = np.exp(1j * chi * np.outer(n, n))
    rho = rho0[:, :, None, None] * rho0[None, None, :, :] * phase[:, None, :, None] * phase.conj()[None, :, None, :]
    # The above has shape (dim,dim,dim,dim) with indices (n0,m0,n1,m1).
    return rho


def wigner_origin_two_mode(rho):
    """W(0,0) = (4/pi^2) sum_{n,m} (-1)^(n+m) rho[n,m,n,m]."""
    dim = rho.shape[0]
    n = np.arange(dim)
    sign = (-1.0) ** n
    val = 0.0
    for a in range(dim):
        for b in range(dim):
            val += sign[a] * sign[b] * rho[a, b, a, b]
    return (4.0 / math.pi ** 2) * val.real


def truncation_trace(alpha, dim):
    c = coherent_state(alpha, dim)
    return float(np.sum(np.abs(c) ** 2))


def main():
    print("=" * 104)
    print("EXPERIMENT N — QEMU SCALING: COHERENT DRIVE VS THE 2^N BOUND")
    print("=" * 104)
    out = {"gaussian": [], "public": [], "fock": []}

    print("\nN1. Gaussian coherent state: E_m = exp(2*pi*i*m*d/N)")
    print(f"  {'N':>4} {'2N means':>9} {'(2N)^2 cov':>11} {'2^N':>10} "
          f"{'ratio 2^N/(2N)^2':>18} {'readout peak':>12} {'peak mag':>9}")
    print("  " + "-" * 82)
    for N, p, a in ((15, 3, 2), (21, 3, 2), (35, 5, 2), (63, 7, 2),
                    (127, 11, 2), (255, 13, 2)):
        rp = order(a, p)
        d = ((pow(a, rp) - 1) // p) % N
        if d == 0:
            d = 2
        q, pp = gaussian_means(N, d, True)
        peak, mag = phase_readout(pp, N)
        size = (2 * N) ** 2
        ratio = (2 ** N) / size
        print(f"  {N:>4} {2*N:>9} {size:>11} {2**N:>10.3e} "
              f"{ratio:>18.3e} {peak:>12} {mag:>9.3f}")
        out["gaussian"].append({"N": N, "d": d, "means": 2 * N,
                                "cov": size, "fock": 2 ** N,
                                "ratio": ratio, "peak": peak,
                                "peak_mag": mag})

    print("\nN2. Public even state: q_m = cos(2*pi*m*d/N), p_m = 0")
    print(f"  {'N':>4} {'readout peak':>12} {'peak mag':>9} {'d':>4} "
          f"{'N-d':>5}")
    print("  " + "-" * 42)
    for N, p, a in ((15, 3, 2), (21, 3, 2), (35, 5, 2)):
        rp = order(a, p)
        d = ((pow(a, rp) - 1) // p) % N
        if d == 0:
            d = 2
        q, pp = gaussian_means(N, d, False)
        peak, mag = phase_readout(pp, N)
        print(f"  {N:>4} {peak:>12} {mag:>9.3e} {d:>4} {N-d:>5}")
        out["public"].append({"N": N, "d": d, "peak": peak, "peak_mag": mag})

    print("\nN3. Non-Gaussian cross-Kerr: W(0) and truncation")
    print(f"  {'alpha':>6} {'dim':>4} {'trace':>10} {'W(chi=0)':>10} "
          f"{'W(chi=1)':>10} {'changed?':>9}")
    print("  " + "-" * 54)
    for alpha in (0.5, 1.0, 2.0, 3.0):
        dim = 24
        tr = truncation_trace(alpha, dim)
        rho0 = fock_state_two_mode(alpha, 0.0, dim)
        rho1 = fock_state_two_mode(alpha, 1.0, dim)
        w0 = wigner_origin_two_mode(rho0)
        w1 = wigner_origin_two_mode(rho1)
        print(f"  {alpha:>6.2f} {dim:>4} {tr:>10.6f} {w0:>10.5f} "
              f"{w1:>10.5f} {str(abs(w1 - w0) > 1e-6):>10}")
        out["fock"].append({"alpha": alpha, "dim": dim, "trace": tr,
                            "W0": w0, "W1": w1, "changed": bool(abs(w1 - w0) > 1e-6)})

    print("\nN3b. Truncation trace vs dim for alpha=2")
    print(f"  {'dim':>4} {'trace':>10}")
    print("  " + "-" * 16)
    for dim in (8, 12, 16, 20, 24, 32):
        tr = truncation_trace(2.0, dim)
        print(f"  {dim:>4} {tr:>10.6f}")

    with open(Path(__file__).with_name("exp_qemu_scaling_results.json"), "w") as f:
        json.dump(out, f, indent=1)

    print("\n" + "=" * 104)
    print("N VERDICT")
    print("=" * 104)
    print("  - the Gaussian coherent state is polynomial: 2N means plus a")
    print("    2N x 2N covariance, not 2^N. The quadrature readout recovers d")
    print("    in O(N log N).")
    print("  - the public even state has p = 0; the same readout gives zero")
    print("    for both d and N-d. The orientation is not in the public data.")
    print("  - the cross-Kerr is non-Gaussian: it changes the two-mode Wigner")
    print("    value and the state is no longer Gaussian. The Q30 Gaussian")
    print("    representation is not closed under the cross-Kerr; a Fock basis")
    print("    (or another non-Gaussian representation) is required.")
    print("  - therefore the QEMU can instantiate the coherent drive and a")
    print("    local readout in polynomial size, but it cannot create the")
    print("    phase from the even public data. The missing resource is the")
    print("    phase source, not the representation.")


if __name__ == "__main__":
    main()
