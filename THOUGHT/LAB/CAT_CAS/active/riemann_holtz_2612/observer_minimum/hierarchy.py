"""How many modes can an observer safely ignore?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B hierarchy.py --verify
"""
import argparse
import json
from itertools import combinations
from math import comb, factorial, sqrt
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import expm_multiply

from propagation_model import basis, check
from orientation_model import full, marginal

TIMES = np.linspace(0, 2*np.pi, 9)
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def swap(z, w, i, j):
    return np.searchsorted(w, w ^ ((z[:, i] != z[:, j])*((1 << i) | (1 << j))))


def exchange(n, m):
    """J^2/2 and each S_a.J, assembled using pair permutations in Jz=0."""
    w, z = basis(n, n//2)
    lam = [1/(a+1) if a < m else 0 for a in range(n)]
    row, col, val = [], [], []
    for a, b in combinations(range(n), 2):
        row.append(swap(z, w, a, b))
        col.append(np.arange(len(w)))
        val.append(np.full(len(w), (1+lam[a]+lam[b])/2))
    h = coo_matrix((np.concatenate(val), (np.concatenate(row), np.concatenate(col))),
                   shape=(len(w), len(w))).tocsr()
    return h + ((4-n)*(n+2*sum(lam))/8)*eye(len(w), format="csr")


def project(h0, r, v):
    # The singlet projector vanishes at the other r Casimir eigenvalues.
    for spin in range(r, 0, -1):
        v = v - (2/(spin*(spin+1)))*(h0 @ v)
    check(h0 @ v, 0)
    return v


def direction(m, k, h0):
    """Excite the first k marked dimers and both endpoints, keeping all m couplings."""
    r = m+2
    n = 2*r
    w, z = basis(n, r)
    low = np.arange(1 << r)
    paired = low + ((low ^ ((1 << r)-1)) << r)
    weights = np.array([(-1)**int(x).bit_count() for x in low])/sqrt(1 << r)
    s = np.zeros(len(w))
    s[np.searchsorted(w, paired)] = weights
    # Only retain the balanced part of P S before the scalar projection.
    phase = (1-2*((low >> m) & 1))*(1-2*((low >> (m+1)) & 1))
    ps = np.zeros(1 << n, complex)
    flips = ((1 << k)-1) | ((k%2) << m)
    ps[paired ^ flips] = weights*phase*(1j if k%2 else 1)
    v = project(h0, r, ps[w])
    eta = np.linalg.norm(v)
    check(eta**2, 1/(2*(k+2)) if k%2 else (1/(k+1)+1/(k+3))/4)
    v /= eta
    for a in range(r):
        idx = swap(z, w, a, r+a)
        check(s[idx], -s)
        check(v[idx], v if a < k or a >= m else -v)
    return s, v, eta


def witnesses(m, h0):
    r = m+2
    w, _ = basis(2*r, r)
    s, v, eta = direction(m, m, h0)
    rng = np.random.default_rng(91300+m)
    raw = rng.integers(-10, 11, size=(2, len(w)))
    fresh = project(h0, r, raw[0]+1j*raw[1])
    states = np.stack([(s+v)/sqrt(2), (s-v)/sqrt(2), fresh/np.linalg.norm(fresh)])
    check(np.linalg.norm(states, axis=1), 1)
    check(h0 @ states.T, 0)
    return states, s, v, eta


def direct(h, states, zi, zj):
    """Both messages, Born probabilities and a local read. No reduced model."""
    check(h @ states.T, 0)
    encoded = np.hstack([states.T*(1+1j*b*zi[:, None])/sqrt(2) for b in (1, -1)])
    evolved = expm_multiply(-1j*h, encoded, start=0, stop=TIMES[-1], num=len(TIMES))
    probs = np.abs(evolved)**2
    check(probs.sum(axis=1), 1)
    a, b = np.split(zj @ probs, 2, axis=1)
    check(a[0]-b[0], 0)
    return (a-b)/2


def vector_matrix(m):
    """Vector index outside the m marked spins, site 0 least significant."""
    d = 1 << m
    b = np.eye(3*d, dtype=complex)
    for axis, pauli in enumerate(PAULI):
        gen = np.zeros((3, 3), complex)
        j, k = (axis+1)%3, (axis+2)%3
        gen[j, k], gen[k, j] = 1j, -1j
        for a in range(m):
            op = np.kron(np.eye(1 << (m-1-a)), np.kron(pauli, np.eye(1 << a)))
            b += np.kron(gen, op)/(2*(a+1))
    check(b, b.conj().T)
    return b


def predict(m, rho):
    e, u = np.linalg.eigh(vector_matrix(m))
    d = 1 << m
    out = []
    for t in TIMES:
        blocks = ((u*np.exp(-1j*t*e)) @ u.conj().T).reshape(3, d, 3, d)
        op = sum(np.kron(np.kron(PAULI[2], p), blocks[2, :, g, :])
                 for g, p in enumerate(PAULI))
        out.append(-np.einsum('ijk,kj->i', rho, op).imag)
    return np.array(out)


def derivative(m, h, s, v, eta, zi, zj):
    pair = np.stack([s, v]).T
    y = zi[:, None]*pair
    dual = (zj[:, None]*pair[:, ::-1]).conj()
    for p in range(m+2):
        gap = -((-1j)**p * np.sum(dual*y)).imag
        if p <= m:
            assert abs(gap) < 1e-7, (m, p, gap)
            y = h @ y
    half = [1/(2*a) for a in range(1, m+1)]
    coeff = (-1)**((m+1)//2)*factorial(m)*np.prod(half)*(m+1+sum(half))/3
    exact = 2*coeff/eta
    assert abs(gap-exact) < 1e-7, (m, gap, exact)
    return float(exact)


def panel(m):
    r = m+2
    n = 2*r
    _, z = basis(n, r)
    h0, h = exchange(n, 0), exchange(n, m)
    states, s, v, eta = witnesses(m, h0)
    f = full(n, states)
    count = 0
    if m <= 3:
        for k in range(1, r):
            for sites in combinations(range(n), k):
                plus, minus = marginal(f[:2], n, sites)
                check(plus, minus)
                count += 1
    rho = marginal(f, n, list(reversed(range(r))))
    zi, zj = z[:, m], z[:, m+1]
    lead = derivative(m, h, s, v, eta, zi, zj)
    predicted = predict(m, rho)
    actual = direct(h, states, zi, zj)
    check(actual, predicted)
    if m:
        drop = direct(exchange(n, m-1), states[:2], zi, zj)
        check(drop[:, 0], drop[:, 1])
    gap = abs(actual[:, 0]-actual[:, 1])
    mag = abs(abs(actual[:, 0])-abs(actual[:, 1]))
    assert gap.max() > 1e-8
    return dict(m=m, n=n, order=r, checked_marginals=count, derivative_gap=round(lead, 11),
                peak_signed_gap=round(float(gap.max()), 11),
                peak_magnitude_gap=round(float(mag.max()), 11),
                dropped_gap_below_1e_minus_9=True if m else None,
                plus_minus_fresh=[[round(float(x), 10) if abs(x)>5e-11 else 0.0
                                   for x in row] for row in actual])


def curve_ranks(n):
    """Dimension of the single-route signed curve modulo the known trace."""
    _, z = basis(n, n//2)
    vals, vecs = np.linalg.eigh(exchange(n, 0).toarray())
    s = vecs[:, abs(vals) < 1e-9]
    trip = vecs[:, abs(vals-1) < 1e-9]
    d = s.shape[1]
    assert d == comb(n, n//2)-comb(n, n//2-1)
    assert trip.shape[1] == comb(n, n//2-1)-comb(n, n//2-2)
    result = []
    for m in range(n-1):
        h = exchange(n, m)
        energies, modes = np.linalg.eigh(trip.T @ (h @ trip))
        u = trip @ modes
        check(h @ u, u*energies)
        left = (z[:, -1, None]*s).T @ u
        right = u.T @ (z[:, -2, None]*s)
        groups = []
        for k in np.argsort(abs(energies)):
            freq = abs(energies[k])
            if not groups or freq-groups[-1][0] > 1e-9:
                groups.append((freq, []))
            groups[-1][1].append(k)
        rows = []
        for freq, indices in groups:
            a = left[:, indices] @ right[indices]
            rows.append((a-a.T)/2)
            if freq > 1e-9:
                a = (left[:, indices]*np.sign(energies[indices])) @ right[indices]
                rows.append((a+a.T)/2 - np.eye(d)*np.trace(a)/d)
        # Symmetric and skew matrices have zero real Frobenius overlap.
        singular = np.linalg.svd(np.array(rows).reshape(len(rows), -1), compute_uv=False)
        ranks = [int(sum(singular > threshold)) for threshold in (1e-8, 1e-10)]
        assert max(ranks) <= min(d*d-1, 2*len(groups)-1)
        result.append(dict(m=m, frequencies=len(groups), ranks=ranks))
    return dict(n=n, singlets=d, spin_one_jz_zero=trip.shape[1], curves=result)


def main():
    assert __debug__
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    fixed = [curve_ranks(n) for n in (4, 6, 8, 10)]
    for d in fixed:
        print(d['n'], [p['ranks'] for p in d['curves']], flush=True)
    tests = []
    for m in range(7):
        row = panel(m)
        print(m, row['peak_signed_gap'], row['peak_magnitude_gap'], flush=True)
        tests.append(row)
    data = dict(times_in_pi_over_four=list(range(9)), witnesses=tests, fixed=fixed,
                rank_cutoffs=[1e-8, 1e-10], response_tolerance=1e-9,
                derivative_tolerance=1e-7, fresh_seed_base=91300)
    path = Path(__file__).with_suffix('.json')
    if args.verify:
        assert json.loads(path.read_text()) == data
        print('Ledger reproduced')
    else:
        path.write_text(json.dumps(data, indent=2)+'\n')


if __name__ == '__main__':
    main()
