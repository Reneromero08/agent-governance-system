#!/usr/bin/env python3
"""
Experiment K/L/M — three physical substrate models for the off-diagonal phase.

K. Cavity QED: a ring of N coupled resonators.
   - normal modes are Fourier modes; the target E_m = exp(2*pi*i*m*d/N) is a
     traveling-wave mode.
   - the public even drive c_m = cos(2*pi*m*d/N) is a standing wave: it excites
     the degenerate pair (d, N-d) equally, so the cavity field is real and the
     conjugate quadrature is zero.
   - coherence time to resolve adjacent modes: T2 > 1/Delta_omega ~ N/(4*pi*J).

L. Optical delay line with a phase-conjugate mirror (PCM).
   - PCM: E -> E*. Interference with a phase phi:
     I = |E + exp(i*phi) E*|^2.
   - phi=0 reads c^2 - s^2 (even); phi=pi/2 reads 4*c*s (odd).
   - the pi/2 phase shift (or the PCM pump phase) is the reference.

M. Spin ensemble / Hahn echo.
   - N spins with a frequency gradient; the grating is stored as a spin-wave
     coherence M_k = exp(2*pi*i*k*d/N).
   - the Hahn echo refocuses the gradient: S_echo = sum_k M_k, which is zero
     for a phase ramp. The gradient echo (no pi pulse) gives the Fourier
     transform and peaks at d; the gradient and detector phase are the
     reference.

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


def ring_modes(N, J=1.0):
    H = np.zeros((N, N))
    for m in range(N):
        H[m, (m + 1) % N] = J
        H[(m + 1) % N, m] = J
    w, V = np.linalg.eigh(H)
    return w, V


def cavity_qed(N, d):
    w, V = ring_modes(N)
    m = np.arange(N)
    target = np.exp(2j * math.pi * m * d / N) / math.sqrt(N)
    mirror = np.exp(2j * math.pi * m * (N - d) / N) / math.sqrt(N)
    public = np.cos(2 * math.pi * m * d / N)
    public = public / np.linalg.norm(public)
    ov_t = abs(np.vdot(target, public)) ** 2
    ov_m = abs(np.vdot(mirror, public)) ** 2
    # mode spacing near d (sorted frequencies)
    ws = np.sort(w)
    # the ring spectrum is degenerate; use the distinct positive spacings
    diffs = np.diff(ws)
    diffs = diffs[diffs > 1e-9]
    spacing = float(np.min(diffs)) if len(diffs) else float("nan")
    # public drive field and its imaginary quadrature
    field = np.zeros(N, dtype=complex)
    for k in range(N):
        field += np.vdot(V[:, k], public) * V[:, k]
    imag_ratio = float(np.linalg.norm(field.imag) /
                       max(np.linalg.norm(field.real), 1e-30))
    return {
        "N": N, "d": d,
        "overlap_target": float(ov_t),
        "overlap_mirror": float(ov_m),
        "mode_spacing": spacing,
        "T2_required": float(1.0 / spacing) if spacing > 0 else float("inf"),
        "T2_over_N2": float((1.0 / spacing) / (N * N)) if spacing > 0 else float("inf"),
        "imag_ratio": imag_ratio,
    }


def pcm_delay(N, d):
    m = np.arange(N)
    c = np.cos(2 * math.pi * m * d / N)
    s = np.sin(2 * math.pi * m * d / N)
    out = {}
    for label, E in (("real", c.astype(complex)), ("complex", c + 1j * s)):
        for phi in (0.0, math.pi / 2):
            I = np.abs(E + np.exp(1j * phi) * np.conj(E)) ** 2
            out[f"{label}_phi_{phi:.3f}"] = float(np.mean(I))
    # d vs N-d for the complex input at phi=0 and pi/2
    c2 = np.cos(2 * math.pi * m * (N - d) / N)
    s2 = np.sin(2 * math.pi * m * (N - d) / N)
    E2 = c2 + 1j * s2
    diff = {}
    for phi in (0.0, math.pi / 2):
        I1 = np.abs((c + 1j * s) + np.exp(1j * phi) * np.conj(c + 1j * s)) ** 2
        I2 = np.abs(E2 + np.exp(1j * phi) * np.conj(E2)) ** 2
        diff[f"phi_{phi:.3f}"] = float(np.max(np.abs(I1 - I2)))
    return out, diff


def spin_echo(N, d, n_t=256):
    m = np.arange(N)
    omega = 2 * math.pi * m / N
    M = np.exp(2j * math.pi * m * d / N)
    M_real = np.cos(2 * math.pi * m * d / N)
    t = np.linspace(0, 2 * math.pi, n_t, endpoint=False)
    fid = np.array([np.sum(M * np.exp(1j * omega * tt)) for tt in t])
    fid_real = np.array([np.sum(M_real * np.exp(1j * omega * tt)) for tt in t])
    # Hahn echo: refocus the static omega; the echo is the sum of M
    echo = complex(np.sum(M))
    echo_real = complex(np.sum(M_real))
    # gradient echo peak (Fourier transform)
    spec = np.abs(np.fft.fft(M))
    spec_real = np.abs(np.fft.fft(M_real))
    peak = int(np.argmax(spec[1:]) + 1)
    peak_real = int(np.argmax(spec_real[1:]) + 1)
    return {
        "N": N, "d": d,
        "echo_complex": [echo.real, echo.imag],
        "echo_real": [echo_real.real, echo_real.imag],
        "fid_peak": peak,
        "fid_peak_real": peak_real,
        "fid_max": float(np.max(np.abs(fid))),
        "fid_real_max": float(np.max(np.abs(fid_real))),
    }


def main():
    print("=" * 104)
    print("EXPERIMENT K/L/M — PHYSICAL SUBSTRATE MODELS")
    print("=" * 104)
    out = {}
    print("\nK. CAVITY QED")
    print(f"  {'N':>3} {'d':>3} {'|<d|public>|^2':>15} {'|<N-d|public>|^2':>18} "
          f"{'mode spacing':>13} {'T2_req':>9} {'T2/N^2':>9} {'Im/Re':>9}")
    print("  " + "-" * 92)
    cav = []
    for N, p, a in ((15, 3, 2), (21, 3, 2), (35, 5, 2)):
        rp = order(a, p)
        d = ((pow(a, rp, N) - 1) // p) % N
        if d == 0:
            d = 2
        r = cavity_qed(N, d)
        cav.append(r)
        print(f"  {N:>3} {d:>3} {r['overlap_target']:>15.6f} "
              f"{r['overlap_mirror']:>18.6f} {r['mode_spacing']:>13.6f} "
              f"{r['T2_required']:>9.3f} {r['T2_over_N2']:>9.5f} "
              f"{r['imag_ratio']:>9.3e}")
    out["cavity_qed"] = cav

    print("\nL. OPTICAL DELAY LINE / PHASE-CONJUGATE MIRROR")
    print(f"  {'N':>3} {'mean I (real,0)':>16} {'mean I (real,pi/2)':>19} "
          f"{'mean I (cplx,0)':>16} {'mean I (cplx,pi/2)':>19}")
    print("  " + "-" * 80)
    pcm = []
    for N, p, a in ((15, 3, 2), (21, 3, 2), (35, 5, 2)):
        rp = order(a, p)
        d = ((pow(a, rp, N) - 1) // p) % N
        if d == 0:
            d = 2
        means, diff = pcm_delay(N, d)
        pcm.append({"N": N, "d": d, "means": means, "diff": diff})
        print(f"  {N:>3} {means['real_phi_0.000']:>16.6f} "
              f"{means['real_phi_1.571']:>19.6f} "
              f"{means['complex_phi_0.000']:>16.6f} "
              f"{means['complex_phi_1.571']:>19.6f}")
        print(f"      d vs N-d max|I diff|: phi=0 {diff['phi_0.000']:.3e}, "
              f"phi=pi/2 {diff['phi_1.571']:.3e}")
    out["pcm"] = pcm

    print("\nM. SPIN ENSEMBLE / HAHN ECHO")
    print(f"  {'N':>3} {'d':>3} {'|echo complex|':>15} {'|echo real|':>12} "
          f"{'FID peak':>9} {'FID peak real':>14}")
    print("  " + "-" * 60)
    spin = []
    for N, p, a in ((15, 3, 2), (21, 3, 2), (35, 5, 2)):
        rp = order(a, p)
        d = ((pow(a, rp, N) - 1) // p) % N
        if d == 0:
            d = 2
        r = spin_echo(N, d)
        spin.append(r)
        print(f"  {N:>3} {d:>3} {abs(complex(*r['echo_complex'])):>15.3e} "
              f"{abs(complex(*r['echo_real'])):>12.3e} {r['fid_peak']:>9} "
              f"{r['fid_peak_real']:>14}")
    out["spin_echo"] = spin

    with open(Path(__file__).with_name("exp_substrates_results.json"), "w") as f:
        json.dump(out, f, indent=1)

    print("\n" + "=" * 104)
    print("K/L/M VERDICT")
    print("=" * 104)
    print("  - cavity QED preserves the phase. The worst-case mode spacing is at")
    print("    the band edge, where T2_req ~ N^2 (measured T2/N^2 ~ 0.025). The")
    print("    public even drive excites the")
    print("    degenerate pair (d, N-d) equally: |<d|public>|^2 = |<N-d|public>|^2")
    print("    = 0.5, and the cavity field's Im/Re ratio is 0. The cavity")
    print("    stores the phase if it is there; it does not create it.")
    print("  - the PCM conjugates the field: phi=0 reads c^2-s^2 (even), phi=pi/2")
    print("    reads 4*c*s (odd). The pi/2 phase shift (or the PCM pump phase) is")
    print("    the reference. The PCM alone does not break the symmetry.")
    print("  - the spin ensemble stores the spin-wave coherence, but the Hahn")
    print("    echo refocuses the gradient and returns sum_k M_k, which is zero")
    print("    for a phase ramp. The gradient echo reads the mode, but the")
    print("    gradient and detector phase are the reference.")
    print("  - none of the three creates the off-diagonal phase from the even")
    print("    public data. The cavity QED is the best storage substrate; the")
    print("    preparation is still the bottleneck.")


if __name__ == "__main__":
    main()
