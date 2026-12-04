#!/usr/bin/env python3
"""
Experiment H — nonlinear self-interference (Kerr / chi^(2)).

Question: can a nonlinear medium break the even symmetry that linear readouts
preserve? The public data is the real part c_k; the hidden odd component is
s_k. A Kerr medium has a phase shift proportional to intensity |E|^2, which is
even under s -> -s. A chi^(2) medium has a phase shift proportional to the
field quadrature; with a pump phase it can be odd, but the pump phase is an
external reference.

Models:
  H1. Kerr MZI: I_k = |E_k|^2 (1 + cos(phi0 + chi*|E_k|^2)).
  H2. chi^(2) MZI: I_k = |E_k|^2 (1 + cos(phi0 + chi*Re(e^{-i*phi_p} E_k))).
  H3. Nonlinear autocorrelation: C2(tau) = sum |E_k|^2 |E_{k+tau}|^2.
  H4. Phase-sensitive cross-correlation:
        Ccross(tau) = sum E_k E_{k+tau}^* |E_k|^2.

The public real field and the complex lift are both tested. The complex lift
is the smuggle control: it contains s_k, so an odd readout can see it. The
question is whether the nonlinearity itself creates the odd readout from the
public real field. It does not.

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


def orbit(a, N, x0=1):
    seq = []
    x = x0
    while x not in seq:
        seq.append(x)
        x = (a * x) % N
    return seq


def kerr_output(E, phi0, chi):
    I = np.abs(E) ** 2
    return I * (1 + np.cos(phi0 + chi * I))


def chi2_output(E, phi_p, phi0, chi):
    I = np.abs(E) ** 2
    phase = chi * np.real(np.exp(-1j * phi_p) * E)
    return I * (1 + np.cos(phi0 + phase))


def nonlinear_autocorr(E, tau):
    I = np.abs(E) ** 2
    return float(np.sum(I * np.roll(I, -tau)))


def cross_corr(E, tau):
    I = np.abs(E) ** 2
    return complex(np.sum(E * np.conj(np.roll(E, -tau)) * I))


def main():
    print("=" * 104)
    print("EXPERIMENT H — NONLINEAR SELF-INTERFERENCE")
    print("=" * 104)
    out = []
    for N, p, a in ((15, 3, 2), (21, 3, 2)):
        rp = order(a, p)
        d = ((pow(a, rp, N) - 1) // p) % N
        if d == 0:
            d = 2
        cyc = orbit(a, N, 1)
        print(f"\nN={N}, a={a}, d={d}, N-d={N-d}, cycle length {len(cyc)}")
        # states on the cycle
        c = np.array([math.cos(2 * math.pi * x * d / N) for x in cyc])
        s = np.array([math.sin(2 * math.pi * x * d / N) for x in cyc])
        c_nd = np.array([math.cos(2 * math.pi * x * (N - d) / N) for x in cyc])
        s_nd = np.array([math.sin(2 * math.pi * x * (N - d) / N) for x in cyc])

        print(f"  max|c(d)-c(N-d)| = {np.max(np.abs(c-c_nd)):.2e}")
        print(f"  max|s(d)+s(N-d)| = {np.max(np.abs(s+s_nd)):.2e}")

        E_pub = c.astype(complex)
        E_pub_nd = c_nd.astype(complex)
        E_cplx = c + 1j * s
        E_cplx_nd = c_nd + 1j * s_nd

        # H1: Kerr
        phi0 = 0.3
        chi = 1.7
        I1 = kerr_output(E_pub, phi0, chi)
        I2 = kerr_output(E_pub_nd, phi0, chi)
        J1 = kerr_output(E_cplx, phi0, chi)
        J2 = kerr_output(E_cplx_nd, phi0, chi)
        h1_public = float(np.max(np.abs(I1 - I2)))
        h1_complex = float(np.max(np.abs(J1 - J2)))
        print(f"\n  H1 Kerr MZI (phi0={phi0}, chi={chi}):")
        print(f"    public real: max|I(d)-I(N-d)| = {h1_public:.3e}")
        print(f"    complex lift: max|I(d)-I(N-d)| = {h1_complex:.3e}")

        # H2: chi2 with pump phase
        print(f"\n  H2 chi^(2) MZI (phi0={phi0}, chi={chi}):")
        print(f"  {'phi_p':>8} {'max|I(d)-I(N-d)| public':>26} "
              f"{'complex':>12}")
        print("  " + "-" * 50)
        h2 = []
        for phi_p in (0.0, math.pi / 4, math.pi / 2):
            I1 = chi2_output(E_pub, phi_p, phi0, chi)
            I2 = chi2_output(E_pub_nd, phi_p, phi0, chi)
            J1 = chi2_output(E_cplx, phi_p, phi0, chi)
            J2 = chi2_output(E_cplx_nd, phi_p, phi0, chi)
            print(f"  {phi_p:>8.4f} {np.max(np.abs(I1-I2)):>26.3e} "
                  f"{np.max(np.abs(J1-J2)):>12.3e}")
            h2.append({"phi_p": phi_p,
                       "public_diff": float(np.max(np.abs(I1 - I2))),
                       "complex_diff": float(np.max(np.abs(J1 - J2)))})

        # H3: nonlinear autocorrelation
        print(f"\n  H3 nonlinear autocorrelation:")
        print(f"  {'tau':>4} {'C2(d)':>12} {'C2(N-d)':>12} {'diff':>10} "
              f"{'C2_cplx diff':>13}")
        print("  " + "-" * 56)
        h3 = []
        for tau in range(1, len(cyc)):
            a1 = nonlinear_autocorr(E_pub, tau)
            a2 = nonlinear_autocorr(E_pub_nd, tau)
            b1 = nonlinear_autocorr(E_cplx, tau)
            b2 = nonlinear_autocorr(E_cplx_nd, tau)
            print(f"  {tau:>4} {a1:>12.6f} {a2:>12.6f} {a1-a2:>10.2e} "
                  f"{b1-b2:>13.2e}")
            h3.append({"tau": tau, "C2_d": a1, "C2_nd": a2,
                       "diff": a1 - a2, "cplx_diff": b1 - b2})

        # H4: phase-sensitive cross-correlation
        print(f"\n  H4 phase-sensitive cross-correlation:")
        print(f"  {'tau':>4} {'Re diff':>10} {'Im diff':>10} "
              f"{'|C| diff':>10}")
        print("  " + "-" * 38)
        h4 = []
        for tau in range(1, len(cyc)):
            z1 = cross_corr(E_cplx, tau)
            z2 = cross_corr(E_cplx_nd, tau)
            print(f"  {tau:>4} {z1.real-z2.real:>10.2e} "
                  f"{z1.imag-z2.imag:>10.2e} "
                  f"{abs(z1)-abs(z2):>10.2e}")
            h4.append({"tau": tau,
                       "re_diff": float(z1.real - z2.real),
                       "im_diff": float(z1.imag - z2.imag),
                       "abs_diff": float(abs(z1) - abs(z2))})

        out.append({"N": N, "d": d, "a": a,
                    "public_c_diff": float(np.max(np.abs(c - c_nd))),
                    "odd_sum": float(np.max(np.abs(s + s_nd))),
                    "H1": {"public_diff": h1_public,
                           "complex_diff": h1_complex},
                    "H2": h2, "H3": h3, "H4": h4})

    with open(Path(__file__).with_name("exp_h_kerr_results.json"), "w") as f:
        json.dump(out, f, indent=1)

    print("\n" + "=" * 104)
    print("H VERDICT")
    print("=" * 104)
    print("  - the Kerr phase is a function of |E|^2, which is even under")
    print("    s -> -s. The output is identical for d and N-d to machine")
    print("    precision, for both the public real field and the complex lift.")
    print("  - the chi^(2) output with pump phase 0 is also even (it reads the")
    print("    real quadrature c). With pump phase pi/2 it reads the imaginary")
    print("    quadrature s and distinguishes d from N-d, but the pump phase")
    print("    is the external reference.")
    print("  - the nonlinear autocorrelation is even; the phase-sensitive")
    print("    cross-correlation has an even real part and an odd imaginary")
    print("    part. The odd part requires a phase reference to measure.")
    print("  - nonlinearity does not create the odd quadrature. It can only")
    print("    mix the quadratures that are already present.")


if __name__ == "__main__":
    main()
