"""Approximate recovery with a single use of a bandwidth-limited record.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B bounded_records.py --verify
"""
import json
from math import sqrt
from pathlib import Path
import sys
import numpy as np

Q = 16
SLACK = 1e-10
TOL = 1e-9
CASES = ((8, 81591), (12, 81592), (16, 81593))
assert __debug__


def close(x, y):
    assert np.max(np.abs(np.asarray(x)-y)) < TOL


def adj(x):
    return x.conj().swapaxes(-1, -2)


def haar(rng):
    z = rng.normal(size=(Q, Q))+1j*rng.normal(size=(Q, Q))
    u, r = np.linalg.qr(z)
    return u*(r.diagonal()/abs(r.diagonal()))


def law(n, seed):
    rng = np.random.default_rng(seed)
    signs = np.ones((1, 1))
    for _ in range(4):
        signs = np.kron(signs, [[1, 1], [1, -1]])
    left, right = haar(rng), haar(rng)
    labels = rng.permutation(n)
    u = (left * signs[labels, None, :]) @ right
    close(adj(u) @ u, np.eye(Q))
    close(u.reshape(n, -1).conj() @ u.reshape(n, -1).T/Q, np.eye(n))
    return u, left, right, labels.tolist()


def certificate(n):
    b = n-2
    p = b/n-SLACK
    e = n*SLACK
    amax = (b-(n-1)*p)/(1-e)
    low, high = 1/amax-1, 1/p-1
    gap = sqrt((n-4)/(n*(n-1)))/2
    radius = sqrt(e/p)+1/sqrt(1-e)-1
    spread = (low**2*gap-(high**2-low**2))/2-4*radius
    assert spread > .0005
    return round(spread, 12)


def frame(n, two_bases):
    # Two row vectors with orthonormal rows and equal column norms.
    z = np.eye(2)
    x = np.array([[1, 1], [1, -1]])/sqrt(2)
    h = np.hstack([z]*(n//4)+[x if two_bases else z]*(n//4))*sqrt(2/n)
    close(h @ h.T, np.eye(2))
    f = np.linalg.qr(h.T, mode='complete')[0][:, 2:].T
    close(f.T @ f+h.T @ h, np.eye(n))
    v = f.T/sqrt(1-2/n)
    return v[:, :, None]*v[:, None, :], f


def metric(states):
    n = len(states)
    close(states, adj(states))
    close(np.trace(states, axis1=1, axis2=2), 1)
    assert np.min(np.linalg.eigvalsh(states)) > -TOL
    d = abs(np.linalg.eigvalsh(states[:, None]-states)).sum(-1)/2
    close(d, d.T)
    close(d.diagonal(), 0)
    assert np.max(d[:, None, :]-d[:, :, None]-d[None, :, :]) < TOL
    return d


def summarize(d):
    bins, counts = np.unique(d[np.triu_indices(len(d), 1)].round(12), return_counts=True)
    return [[float(x), int(y)] for x, y in zip(bins, counts)]


def scores(u, states, f, expectation):
    # Kraus operator j applies U_j^dagger and contracts the record with f_j.
    n, b = len(u), len(f)
    k = np.einsum('jxy,aj->jxya', adj(u), f.conj()).reshape(n, Q, Q*b)
    close((adj(k) @ k).sum(0), np.eye(Q*b))
    bell = np.eye(Q).ravel()/Q**.5
    # Classical pure-input average via second moments, independent of
    # the Bell projection. Populations and all off-diagonal coherences.
    for i, (error, rho) in enumerate(zip(u, states)):
        # Project joint Kraus outputs on Bell before summing over
        # the record matrix. Avoid building a dense (Q*Q*b)^2 array.
        vec = error.T/sqrt(Q)
        close(np.kron(vec.T @ vec.conj(), rho), np.kron(np.eye(Q)/Q, rho))
        test = np.einsum('jrxa,rx->ja', k.reshape(n, Q, Q, b), vec)/sqrt(Q)
        fe = np.sum((test @ rho)*test.conj())
        probs = np.diag(adj(f) @ rho @ f).real
        close(probs.sum(), 1)
        close(probs[i], expectation)
        ops = (adj(u) @ error)*np.sqrt(np.maximum(probs, 0))[:, None, None]
        close((adj(ops) @ ops).sum(0), np.eye(Q))
        out = ops.transpose(0, 2, 1).reshape(n, -1)/sqrt(Q)
        close(np.linalg.norm(out @ bell)**2, fe)
        close(fe, expectation)
        assert fe.real >= expectation-SLACK
        diag = np.diagonal(ops, axis1=1, axis2=2)
        basis = (abs(diag)**2).sum()/Q
        off = (abs(ops)**2).sum()-(abs(diag)**2).sum()
        phases = ((abs(diag.sum(axis=1))**2).sum()+off)/Q**2
        close((basis+Q*phases)/(Q+1), (Q*expectation+1)/(Q+1))


def run(n, seed):
    bound = certificate(n)
    u, left, right, labels = law(n, seed)
    b = n-2
    top = b/n
    trials = {}
    for name in ['one_basis', 'two_bases', 'reassigned']:
        states, f = frame(n, name == 'two_bases')
        if name == 'reassigned':
            ix = np.arange(n)
            ix[[1, 2]] = ix[[2, 1]]
            states, f = states[ix], f[:, ix]
        scores(u, states, f, top)
        d = metric(states)
        assert np.ptp(d[np.triu_indices(n, 1)]) >= bound
        trials[name] = dict(bins=summarize(d), distances=d.round(12).tolist())
    assert trials['one_basis']['bins'] != trials['two_bases']['bins']
    assert trials['one_basis']['distances'][0][2] < trials['reassigned']['distances'][0][2]
    # An uninformative record, and the relaxed cap at the same subunit fidelity.
    fixed = np.ones((n, 1, 1))
    scores(u, fixed, np.ones((1, n))/sqrt(n), 1/n)
    noisy = np.full((n, n), (1-top)/(n-1))
    np.fill_diagonal(noisy, top)
    free = np.array([np.diag(row) for row in noisy])
    scores(u, free, np.eye(n), top)
    flat = metric(free)
    close(flat, (1-np.eye(n))*(top-(1-top)/(n-1)))
    # Dephase in the common input basis, then undo the shared rotations.
    # Random reversal of basis labels matches the original subunit target.
    basis = adj(right)
    read = adj(left)
    for error in u:
        transition = abs(read @ error @ basis)**2
        close(transition, np.eye(Q))
        recovered = top*transition+(1-top)*transition[::-1]
        close(recovered.diagonal(), top)
    # A hidden permutation cannot be counted as free decoder information.
    # Average over ordered distinct pairs for a shared uniform assignment.
    keyed = np.asarray(trials['one_basis']['distances']).sum()/(n*(n-1))
    return dict(n=n, seed=seed, labels=labels, capacity=b, fidelity=round(top, 12),
                threshold=round(top-SLACK, 12), lower_bound=bound, trials=trials,
                fixed=round(1/n, 12), relaxed=summarize(flat),
                dephased=summarize(metric(fixed)), classical_score=round(top, 12),
                matched_separable=round((Q*top+1)/(Q+1), 12), keyed_distance=round(keyed, 12))


if __name__ == '__main__':
    path = Path(__file__).with_suffix('.json')
    results = []
    for size, seed in CASES:
        row = run(size, seed)
        print(size, row['fidelity'], row['lower_bound'], row['trials']['two_bases']['bins'],
              row['relaxed'], flush=True)
        results.append(row)
    data = json.dumps(results, indent=2)+'\n'
    if sys.argv[1:] == ['--record']:
        with path.open('x') as handle:
            handle.write(data)
    elif sys.argv[1:] == ['--verify']:
        assert path.read_text() == data
    else:
        raise SystemExit('Use --verify')
