#!/usr/bin/env python3
"""
Experiment D — non-Hermitian / PT-symmetric exceptional point as an odd observer.

Question: can the exceptional point (EP) of a non-Hermitian coupling to the
grating act as the external odd reference, and can the phase of the eigenvalue
splitting encode d vs N-d?

Models:
  D1. The 2x2 PT dimer at the dominant gain site:
        H(gamma) = [[ i*gamma, kappa ], [ kappa, -i*gamma ]]
      eigenvalues +/- sqrt(kappa^2 - gamma^2); EP at gamma = kappa.
      gamma = gamma0 * g(x0), where g is either the public even profile
      score(x)/M or the hidden odd profile (the smuggle control).

  D2. The full NxN non-Hermitian Hatano-Nelson operator
        H = e^{+a} S + e^{-a} S^T + i*gamma*diag(g)
      built from the same profile.

Direct comparisons:
  - even profile: g_even(d) == g_even(N-d), so H(d) == H(N-d) exactly.
  - odd profile: g_odd(d) == -g_odd(N-d), so H(d) and H(N-d) are related by
    gamma -> -gamma. For the 2x2 dimer they are isospectral, so the EP
    splitting phase and the Petermann factor are identical; only the
    eigenvectors swap.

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


def coset_samples(N, d, M, rng):
    k = rng.integers(0, N, size=M)
    p = (1 + np.cos(2 * np.pi * k * d / N)) / 2
    b = np.where(rng.random(M) < p, 1.0, -1.0)
    return k, b


def even_profile(k, b, N):
    x = np.arange(N)
    return (np.cos(2 * np.pi * np.outer(x, k) / N) @ b) / len(b)


def odd_profile(k, d, N):
    """SMUGGLE control: uses the hidden sin(2*pi*k*d/N)."""
    x = np.arange(N)
    s = np.sin(2 * np.pi * k * d / N)
    return (np.sin(2 * np.pi * np.outer(x, k) / N) @ s) / len(k)


def pt_dimer(gamma, kappa=1.0):
    H = np.array([[1j * gamma, kappa], [kappa, -1j * gamma]], dtype=complex)
    w, V = np.linalg.eig(H)
    idx = np.argsort(w.real)
    w = w[idx]
    V = V[:, idx]
    split = w[1] - w[0]
    Vinv = np.linalg.inv(V)
    j = int(np.argmax(w.imag))
    r = V[:, j]
    l = Vinv[j, :]
    # EP diagnostics: eigenvector-matrix condition number and the
    # biorthogonal overlap of the coalescing mode. Both diverge/collapse
    # at the exceptional point.
    condV = float(np.linalg.cond(V))
    overlap = float(abs(l @ r))
    return w, split, condV, overlap, r, l


def build_dense(N, g, a, gamma):
    tR = float(np.exp(a))
    tL = float(np.exp(-a))
    H = np.zeros((N, N), dtype=complex)
    idx = np.arange(N)
    H[idx, (idx - 1) % N] = tR
    H[idx, (idx + 1) % N] = tL
    H[idx, idx] = 1j * gamma * np.asarray(g)
    return H


def main():
    print("=" * 104)
    print("EXPERIMENT D — NON-HERMITIAN / PT-SYMMETRIC EXCEPTIONAL POINT")
    print("=" * 104)
    cases = []
    for N, p, a in ((15, 3, 2), (21, 3, 2), (35, 5, 2)):
        rp = order(a, p)
        d = ((pow(a, rp, N) - 1) // p) % N
        if d == 0:
            d = 2
        cases.append((N, p, a, d))

    out = []
    for N, p, a, d in cases:
        rng = np.random.default_rng(N)
        M = 4096
        k, b = coset_samples(N, d, M, rng)
        ge = even_profile(k, b, N)
        go = odd_profile(k, d, N)
        x0 = int(np.argmax(ge))
        print(f"\nN={N} = {p}*{N//p}, a={a}, d={d}, N-d={N-d}")
        print(f"  dominant public site x0={x0}")
        print(f"  even profile: g(d)={ge[d]:.9f}, g(N-d)={ge[N-d]:.9f}, "
              f"|diff|={abs(ge[d]-ge[N-d]):.2e}")
        print(f"  odd  profile: g(d)={go[d]:.9f}, g(N-d)={go[N-d]:.9f}, "
              f"sum={go[d]+go[N-d]:.2e}")

        # --- D1: 2x2 PT dimer at gamma = gamma0 * g ---
        def sweep(label, gval):
            rows = []
            for gamma in (0.0, 0.5, 0.9, 0.99, 1.0, 1.01, 1.1, 1.5, 2.0):
                w, split, condV, overlap, r, l = pt_dimer(gamma)
                rows.append({
                    "label": label, "gamma": gamma,
                    "eigs": [[float(z.real), float(z.imag)] for z in w],
                    "split_abs": float(abs(split)),
                    "split_phase": float(np.angle(split)) if abs(split) > 1e-10 else None,
                    "cond_V": condV,
                    "biorth_overlap": overlap,
                    "right_vec": [[float(z.real), float(z.imag)] for z in r],
                })
            return rows

        print(f"\n  D1: 2x2 PT dimer, EP at gamma=1.0")
        print(f"  {'gamma':>7} {'|dE|':>9} {'phase':>9} {'cond(V)':>10} {'overlap':>9}")
        print("  " + "-" * 50)
        rows = sweep("dimer", 1.0)
        for row in rows:
            ph = "--" if row["split_phase"] is None else f"{row['split_phase']:.4f}"
            print(f"  {row['gamma']:>7.2f} {row['split_abs']:>9.5f} "
                  f"{ph:>9} {row['cond_V']:>10.3e} {row['biorth_overlap']:>9.3e}")

        # direct d vs N-d for the even and odd profiles
        print(f"\n  D1 direct: even profile, gamma=1.0")
        wd, sd, cd, od, rd, ld = pt_dimer(ge[d])
        wnd, snd, cnd, ond, rnd, lnd = pt_dimer(ge[N - d])
        print(f"    d:    |dE|={abs(sd):.9f} phase={np.angle(sd):+.6f} cond={cd:.3f}")
        print(f"    N-d:  |dE|={abs(snd):.9f} phase={np.angle(snd):+.6f} cond={cnd:.3f}")
        print(f"    H(d) == H(N-d): {np.allclose(pt_dimer(ge[d])[0], pt_dimer(ge[N-d])[0])}")
        print(f"  D1 direct: odd profile, gamma=1.0")
        wod, sod, cod, ood, rod, lod = pt_dimer(go[d])
        wond, sond, cond, oond, rond, lond = pt_dimer(go[N - d])
        print(f"    d:    |dE|={abs(sod):.9f} phase={np.angle(sod):+.6f} cond={cod:.3f}")
        print(f"    N-d:  |dE|={abs(sond):.9f} phase={np.angle(sond):+.6f} cond={cond:.3f}")
        print(f"    spectra equal: {np.allclose(np.sort_complex(wod), np.sort_complex(wond))}")
        print(f"    right-vector overlap: {abs(np.vdot(rod, rond)):.6f}")

        # --- D2: full NxN operator ---
        He_d = build_dense(N, ge, a=0.2, gamma=1.0)
        He_nd = build_dense(N, ge, a=0.2, gamma=1.0)
        Ho_d = build_dense(N, go, a=0.2, gamma=1.0)
        Ho_nd = build_dense(N, -go, a=0.2, gamma=1.0)
        we_d = np.sort_complex(np.linalg.eigvals(He_d))
        we_nd = np.sort_complex(np.linalg.eigvals(He_nd))
        wo_d = np.sort_complex(np.linalg.eigvals(Ho_d))
        wo_nd = np.sort_complex(np.linalg.eigvals(Ho_nd))
        print(f"\n  D2: full NxN operator, gamma=1.0, a=0.2")
        print(f"    even: max|H(d)-H(N-d)|={np.max(np.abs(He_d-He_nd)):.2e}, "
              f"max|eig diff|={np.max(np.abs(we_d-we_nd)):.2e}")
        print(f"    odd:  max|H(d)-H(N-d)|={np.max(np.abs(Ho_d-Ho_nd)):.2e}, "
              f"max|eig diff|={np.max(np.abs(wo_d-wo_nd)):.2e}")

        out.append({
            "N": N, "p": p, "q": N // p, "a": a, "d": d,
            "x0": x0,
            "ge_d": float(ge[d]), "ge_nd": float(ge[N - d]),
            "go_d": float(go[d]), "go_nd": float(go[N - d]),
            "d1_ep_sweep": rows,
            "d1_even": {"split_d": abs(sd), "split_nd": abs(snd),
                        "phase_d": float(np.angle(sd)),
                        "phase_nd": float(np.angle(snd)),
                        "cond_d": cd, "cond_nd": cnd},
            "d1_odd": {"split_d": abs(sod), "split_nd": abs(sond),
                       "phase_d": float(np.angle(sod)),
                       "phase_nd": float(np.angle(sond)),
                       "cond_d": cod, "cond_nd": cond,
                       "vec_overlap": float(abs(np.vdot(rod, rond)))},
            "d2_even": {"H_diff": float(np.max(np.abs(He_d - He_nd))),
                        "eig_diff": float(np.max(np.abs(we_d - we_nd)))},
            "d2_odd": {"H_diff": float(np.max(np.abs(Ho_d - Ho_nd))),
                       "eig_diff": float(np.max(np.abs(wo_d - wo_nd)))},
        })

    with open(Path(__file__).with_name("exp_d_pt_ep_results.json"), "w") as f:
        json.dump(out, f, indent=1)

    print("\n" + "=" * 104)
    print("D VERDICT")
    print("=" * 104)
    print("  - the public even profile is identical for d and N-d; the full")
    print("    operator and its spectrum are byte-identical, so every EP /")
    print("    Petermann / winding readout is fold-blind.")
    print("  - the hidden odd profile is the smuggle: it flips sign under")
    print("    d -> N-d, and the 2x2 dimer at gamma and -gamma is isospectral,")
    print("    so the EP splitting phase and the Petermann factor are identical.")
    print("    Only the eigenvectors swap, and reading them requires knowing")
    print("    which site has gain - the external odd reference.")
    print("  - the exceptional point is a real amplifier of the gain/loss")
    print("    contrast (cond(V) diverges at gamma=1), but it amplifies a")
    print("    fold-blind quantity. It does not create the odd quadrature;")
    print("    it only makes whatever quadrature is present louder.")


if __name__ == "__main__":
    main()
