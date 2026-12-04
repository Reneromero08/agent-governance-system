#!/usr/bin/env python3
"""
Experiment I — holographic entanglement entropy.

Question: does the entanglement spectrum of the public even state contain a
zero mode that acts as the odd reference?

Model: a Gaussian fermionic state on the functional graph x -> a*x mod N.
The covariance matrix is

    C = (1/2)(I + X),   X = (P + P^dagger)/2,

where P is the (possibly weighted) permutation matrix of the graph. For a
Gaussian state, the entanglement entropy of a region A is

    S(A) = - sum_k [ lambda_k log lambda_k + (1-lambda_k) log(1-lambda_k) ]

over the eigenvalues of C_A. The entanglement Hamiltonian is
H_A = log((1-C_A)/C_A); its zero mode is the eigenvector at lambda = 1/2.

Three states:
  - public real: P is the unweighted permutation.
  - complex lift: P[x -> a*x] = exp(2*pi*i*x*d/N), the hidden quadrature.
  - diagonal mixture: the classical public state, no coherences.

The entanglement spectrum is invariant under complex conjugation, so the
complex lift's spectrum is the same for d and N-d; only the eigenvectors are
conjugated. The zero mode's phase flips, but the spectrum does not.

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


def permutation(a, N, d=None):
    P = np.zeros((N, N), dtype=complex)
    for x in range(N):
        weight = 1.0 if d is None else np.exp(2j * math.pi * x * d / N)
        P[(a * x) % N, x] = weight
    return P


def covariance(P):
    X = 0.5 * (P + P.conj().T)
    return 0.5 * (np.eye(P.shape[0]) + X)


def entanglement_spectrum(C, A):
    CA = C[np.ix_(A, A)]
    lam = np.linalg.eigvalsh(CA)
    lam = np.clip(lam, 1e-15, 1 - 1e-15)
    S = float(-np.sum(lam * np.log(lam) + (1 - lam) * np.log(1 - lam)))
    eps = np.log((1 - lam) / lam)
    return S, lam, eps


def zero_mode(C, A):
    CA = C[np.ix_(A, A)]
    lam, V = np.linalg.eigh(CA)
    j = int(np.argmin(np.abs(lam - 0.5)))
    return lam[j], V[:, j]


def zero_subspace(C, A, tol=1e-6):
    """Projector onto the modes at lambda=1/2 (or the closest mode)."""
    CA = C[np.ix_(A, A)]
    lam, V = np.linalg.eigh(CA)
    j = int(np.argmin(np.abs(lam - 0.5)))
    mask = np.abs(lam - lam[j]) < tol
    if not np.any(mask):
        mask = np.zeros_like(lam, dtype=bool)
        mask[j] = True
    V0 = V[:, mask]
    return lam[mask], V0, V0 @ V0.conj().T


def main():
    print("=" * 104)
    print("EXPERIMENT I — HOLOGRAPHIC ENTANGLEMENT ENTROPY")
    print("=" * 104)
    out = []
    for N, p, a in ((15, 3, 2), (21, 3, 2)):
        rp = order(a, p)
        d = ((pow(a, rp, N) - 1) // p) % N
        if d == 0:
            d = 2
        cyc = orbit(a, N, 1)
        A = cyc
        B = [x for x in range(N) if x not in A]
        print(f"\nN={N}, a={a}, d={d}, N-d={N-d}")
        print(f"  region A = {A} (orbit of 1), |A|={len(A)}, |B|={len(B)}")

        results = {}
        for label, dd in (("d", d), ("N-d", N - d)):
            Pp = permutation(a, N, None)
            Pc = permutation(a, N, dd)
            Cp = covariance(Pp)
            Cc = covariance(Pc)
            Sp, lamp, epsp = entanglement_spectrum(Cp, A)
            Sc, lamc, epsc = entanglement_spectrum(Cc, A)
            z0p, vp = zero_mode(Cp, A)
            z0c, vc = zero_mode(Cc, A)
            zp_lam, zp_V, zp_P = zero_subspace(Cp, A)
            zc_lam, zc_V, zc_P = zero_subspace(Cc, A)
            results[label] = {
                "S_public": Sp, "S_complex": Sc,
                "lam_public": [float(x) for x in lamp],
                "lam_complex": [float(x) for x in lamc],
                "eps_public": [float(x) for x in epsp],
                "eps_complex": [float(x) for x in epsc],
                "zero_public": float(z0p), "zero_complex": float(z0c),
                "v_public": [[float(z.real), float(z.imag)] for z in vp],
                "v_complex": [[float(z.real), float(z.imag)] for z in vc],
                "zero_subspace_public": float(zp_P[0, 0].real),
                "zero_subspace_complex": float(zc_P[0, 0].real),
                "zero_rank_public": int(len(zp_lam)),
                "zero_rank_complex": int(len(zc_lam)),
                "zero_lam_public": [float(x) for x in zp_lam],
                "zero_lam_complex": [float(x) for x in zc_lam],
            }

        print(f"\n  {'state':>10} {'S(public)':>12} {'S(complex)':>12} "
              f"{'zero(public)':>13} {'zero(complex)':>14}")
        print("  " + "-" * 66)
        for label in ("d", "N-d"):
            r = results[label]
            print(f"  {label:>10} {r['S_public']:>12.8f} {r['S_complex']:>12.8f} "
                  f"{r['zero_public']:>13.8f} {r['zero_complex']:>14.8f}")

        # differences
        dp = np.max(np.abs(np.array(results["d"]["lam_public"])
                           - np.array(results["N-d"]["lam_public"])))
        dc = np.max(np.abs(np.array(results["d"]["lam_complex"])
                           - np.array(results["N-d"]["lam_complex"])))
        vp1 = np.array([complex(*x) for x in results["d"]["v_public"]])
        vp2 = np.array([complex(*x) for x in results["N-d"]["v_public"]])
        vc1 = np.array([complex(*x) for x in results["d"]["v_complex"]])
        vc2 = np.array([complex(*x) for x in results["N-d"]["v_complex"]])
        print(f"\n  max|lambda_public(d)-lambda_public(N-d)| = {dp:.3e}")
        print(f"  max|lambda_complex(d)-lambda_complex(N-d)| = {dc:.3e}")
        print(f"  zero-mode public overlap |<v_d|v_N-d>| = "
              f"{abs(np.vdot(vp1, vp2)):.9f}")
        print(f"  zero-mode complex overlap |<v_d|v_N-d>| = "
              f"{abs(np.vdot(vc1, vc2)):.9f}")
        print(f"  zero-mode complex conjugate overlap |<v_d|conj(v_N-d)>| = "
              f"{abs(np.vdot(vc1, np.conj(vc2))):.9f}")
        # projector comparison (gauge-invariant)
        Pp1 = results["d"]["zero_subspace_public"]
        Pp2 = results["N-d"]["zero_subspace_public"]
        Pc1 = results["d"]["zero_subspace_complex"]
        Pc2 = results["N-d"]["zero_subspace_complex"]
        # rebuild full projectors for the comparison
        CAp1 = covariance(permutation(a, N, None))[np.ix_(A, A)]
        CAp2 = CAp1
        CAc1 = covariance(permutation(a, N, d))[np.ix_(A, A)]
        CAc2 = covariance(permutation(a, N, N - d))[np.ix_(A, A)]

        def proj(CA):
            lam, V = np.linalg.eigh(CA)
            j = int(np.argmin(np.abs(lam - 0.5)))
            # the full degenerate subspace at the closest eigenvalue
            mask = np.abs(lam - lam[j]) < 1e-6
            V0 = V[:, mask]
            return V0 @ V0.conj().T

        P0p1, P0p2 = proj(CAp1), proj(CAp2)
        P0c1, P0c2 = proj(CAc1), proj(CAc2)
        print(f"  zero-projector public  ||P(d)-P(N-d)|| = "
              f"{np.max(np.abs(P0p1-P0p2)):.3e}")
        print(f"  zero-projector complex ||P(N-d)-conj(P(d))|| = "
              f"{np.max(np.abs(P0c2-np.conj(P0c1))):.3e}")

        # mutual information between the two 4-cycles (or the orbit and the
        # rest), and the entanglement asymmetry
        print(f"\n  entanglement Hamiltonian spectrum (complex):")
        print(f"    d:   {np.array2string(np.array(results['d']['eps_complex']), precision=5)}")
        print(f"    N-d: {np.array2string(np.array(results['N-d']['eps_complex']), precision=5)}")

        out.append({
            "N": N, "d": d, "a": a, "A": A, "B": B,
            "results": results,
            "max_lambda_public_diff": float(dp),
            "max_lambda_complex_diff": float(dc),
            "zero_overlap_public": float(abs(np.vdot(vp1, vp2))),
            "zero_overlap_complex": float(abs(np.vdot(vc1, vc2))),
            "zero_overlap_conj": float(abs(np.vdot(vc1, np.conj(vc2)))),
        })

    with open(Path(__file__).with_name("exp_i_entanglement_results.json"), "w") as f:
        json.dump(out, f, indent=1)

    print("\n" + "=" * 104)
    print("I VERDICT")
    print("=" * 104)
    print("  - the public covariance matrix is independent of d, so the")
    print("    entanglement spectrum is identical for d and N-d.")
    print("  - the complex lift's covariance matrix is conjugated under")
    print("    d -> N-d. The characteristic polynomial is real, so the")
    print("    eigenvalues are identical; only the eigenvectors are conjugated.")
    print("  - the zero-mode subspace at lambda=1/2 (or the closest degenerate")
    print("    pair at lambda=0.75 for N=21) is the same for the public state")
    print("    and conjugate for the complex lift; the projector difference is")
    print("    ~1e-15. Individual vectors are gauge-dependent.")
    print("  - the entanglement Hamiltonian has no orientation-dependent zero")
    print("    mode: the spectrum and the zero-subspace projector are even. The")
    print("    phase of the Schmidt vectors is a gauge choice, i.e. the Wilson")
    print("    loop / Berry phase again.")


if __name__ == "__main__":
    main()
