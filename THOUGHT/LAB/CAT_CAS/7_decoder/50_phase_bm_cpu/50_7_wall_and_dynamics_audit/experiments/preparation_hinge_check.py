"""Sanity check for the preparation-hinge trichotomy.

FRAME: calibration

The lemma: if a preparation commutes with the reflection R and the public distribution is
R-invariant, the prepared state is R-invariant, so every fold-odd observable has zero
expectation. This script checks that on the state space for N = 5, 7, 9, with random
R-commuting unitaries and random R-invariant distributions. It also shows that dropping
the commutation lets the orientation observable become nonzero.

This is a check of the algebra, not a proof of the trichotomy.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NS = (5, 7, 9)
TRIALS = 20
TOL = 1e-10


def reflection(n):
    r = np.zeros((n, n))
    for m in range(n):
        r[(n - m) % n, m] = 1.0
    return r


def orientation(n, k=1, kp=None):
    """A fold-odd observable: R A R = -A, which requires kp = n - k."""
    if kp is None:
        kp = n - k
    a = np.zeros((n, n), dtype=complex)
    a[k, kp] = 1j
    a[kp, k] = -1j
    return a


def random_hermitian(n, rng):
    m = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return (m + m.conj().T) / 2.0


def expm_hermitian(h):
    w, v = np.linalg.eigh(h)
    return (v * np.exp(1j * w)) @ v.conj().T


def main():
    rng = np.random.default_rng(20261201)
    rows = []
    for n in NS:
        r = reflection(n)
        a = orientation(n)
        worst_inv = 0.0
        worst_ori = 0.0
        for _ in range(TRIALS):
            # a random R-commuting unitary
            h = random_hermitian(n, rng)
            h = (h + r @ h @ r) / 2.0
            u = expm_hermitian(h)
            # a random R-invariant distribution over basis states
            p = rng.random(n)
            # R maps m to (n - m) mod n. Index reversal is not the same map.
            p = np.array([(p[m] + p[(n - m) % n]) / 2.0 for m in range(n)])
            p = p / p.sum()
            rho = np.zeros((n, n), dtype=complex)
            for x in range(n):
                e = np.zeros(n, dtype=complex)
                e[x] = 1.0
                psi = u @ e
                rho += p[x] * np.outer(psi, psi.conj())
            inv = np.linalg.norm(r @ rho @ r - rho)
            ori = abs(np.trace(a @ rho))
            worst_inv = max(worst_inv, inv)
            worst_ori = max(worst_ori, ori)
        # dropping commutation: a generic unitary can orient the state
        generic_ori = 0.0
        for _ in range(TRIALS):
            h = random_hermitian(n, rng)
            u = expm_hermitian(h)
            e = np.zeros(n, dtype=complex)
            e[0] = 1.0
            psi = u @ e
            rho = np.outer(psi, psi.conj())
            generic_ori = max(generic_ori, abs(np.trace(a @ rho)))
        rows.append({"n": n, "trials": TRIALS,
                     "max_invariance_error": worst_inv,
                     "max_orientation_fold_even": worst_ori,
                     "orientation_generic": generic_ori})
        print(f"N={n}: fold-even invariance error {worst_inv:.2e}, "
              f"max |<A>| {worst_ori:.2e}, generic |<A>| {generic_ori:.3f}")

    ok = all(r["max_invariance_error"] < TOL and r["max_orientation_fold_even"] < TOL
             and r["orientation_generic"] > 1e-3 for r in rows)
    print(f"\n{'PASS' if ok else 'FAIL'}: fold-even preparations kill the orientation "
          f"observable; generic preparations need not")
    (HERE / "PREPARATION_HINGE_check.json").write_text(
        json.dumps({"rows": rows, "pass": ok}, indent=2))
    print("wrote PREPARATION_HINGE_check.json")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
