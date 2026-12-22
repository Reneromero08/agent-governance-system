"""One undivided generator, a dark space and its boundary channels.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B common_law.py --verify
"""
from itertools import product, combinations
from fractions import Fraction
import sys
import json
import numpy as np
from disturbance import (adj, rotation, check, law, support, matrices, diagnose,
                         dissipate, frame, vec, EPS, BASE)

assert __debug__ and EPS == 1.e-8
SEEDS = (75231, 75232)
ELEMENTS = list(product(range(3), repeat=3))
ZERO, ONE = (0, 0, 0), (1, 0, 0)


def scale(a, x):
    return tuple(a*i % 3 for i in x)


def mul(x, y):
    c = np.convolve(x, y)
    # t^3 = t + 1, t^4 = t^2 + t
    return tuple(int(a % 3) for a in (c[0]+c[3], c[1]+c[3]+c[4], c[2]+c[4]))


def trace(x):
    y = mul(mul(x, x), x)
    z = mul(mul(y, y), y)
    a, b, c = (i % 3 for i in np.add(np.add(x, y), z))
    assert b == c == 0
    return int(a)


def weyl(a, b):
    w = np.zeros((27, 27), complex)
    for j, x in enumerate(ELEMENTS):
        y = tuple((i+k) % 3 for i, k in zip(a, x))
        w[ELEMENTS.index(y), j] = np.exp(2j*np.pi*trace(mul(b, x))/3)
    return w


def ingredients():
    directions = [x for x in ELEMENTS if x < scale(2, x)]
    labels = {(scale(a, u), scale(b, u)) for u in directions if trace(mul(u, u)) == 1
              for a, b in product(range(3), repeat=2) if a or b}
    steps = np.stack([weyl(a, b) for a, b in sorted(labels)])/np.sqrt(len(labels))
    filters = {}
    for r in directions:
        s = weyl(r, ZERO) + weyl(ZERO, r)
        filters[r] = np.eye(27)-(s+adj(s))/4
    assert [r for r in directions if mul(mul(r, r), r) == r] == [ONE]
    return steps, filters


def generate(steps, f, seed):
    u = rotation(np.random.default_rng(seed), len(f), False)
    return law(steps @ f, u, seed)[0]


def fixed(g):
    spec = np.linalg.eigvals(g)
    nonzero = spec[np.abs(spec) > EPS]
    assert max(nonzero.real) < -EPS
    return len(spec)-len(nonzero)


def baseline(g):
    row, _ = diagnose(g)
    row['stationary'] = fixed(g)
    check(g @ vec(np.eye(27)), 0)
    return row


def cols(m):
    return m.reshape(len(m), -1).T


def complete(jumps, p, q, inv):
    # p and q are isometries into the null and active subspaces.
    r, k, m = len(jumps), p.shape[1], q.shape[1]
    # Write each normalized operator in order (active, dark).
    # Its active column (a,c) is known, the column (b,x) is missing.
    a = adj(q) @ jumps @ inv @ q
    c = adj(p) @ jumps @ inv @ q
    left = np.linalg.pinv(cols(a), rcond=EPS)
    check(left @ cols(a), np.eye(r))
    dual = left @ cols(adj(a))
    check(cols(a) @ dual, cols(adj(a)))
    b = adj((cols(c) @ dual).T.reshape(r, k, m))
    # The active-active commutator fixes all structure constants.
    i, j = np.triu_indices(r, 1)
    bracket = a[i] @ a[j]+b[i] @ c[j]-a[j] @ a[i]-b[j] @ c[i]
    coeff = left @ cols(bracket)
    check(cols(a) @ coeff, cols(bracket))
    rhs = (cols(b) @ coeff).T.reshape(len(i), m, k)-a[i] @ b[j]+a[j] @ b[i]
    # b_i x_j - b_j x_i = rhs_ij, solved for all columns together.
    lhs = np.zeros((len(i), m, r, k), complex)
    for t, (s, h) in enumerate(zip(i, j)):
        lhs[t, :, h] = b[s]
        lhs[t, :, s] = -b[h]
    mat = lhs.reshape(-1, r*k)
    ans, _, rank, _ = np.linalg.lstsq(mat, rhs.reshape(-1, k), rcond=EPS)
    assert rank == r*k
    check(mat @ ans, rhs.reshape(-1, k))
    x = ans.reshape(r, k, k)
    full = q @ a @ adj(q)+p @ c @ adj(q)+q @ b @ adj(p)+p @ x @ adj(p)
    check(cols(full) @ dual, cols(adj(full)))
    check(cols(full) @ coeff, cols(full[i] @ full[j]-full[j] @ full[i]))
    check(np.trace(full, axis1=1, axis2=2), 0)
    check((adj(full) @ full).sum(0), np.eye(k+m))
    return full, int(rank), bool(np.linalg.norm(x) < EPS)


def discover(g):
    raw, _ = diagnose(g)
    cov, v, w = support(g)
    check(dissipate(cov), g)
    j = matrices(v*np.sqrt(w))
    lamb, basis = np.linalg.eigh((adj(j) @ j).sum(0))
    assert min(lamb) > -EPS
    p = basis[:, lamb < EPS]
    q = basis[:, lamb >= EPS]
    f = (q*np.sqrt(lamb[lamb >= EPS])) @ adj(q)
    inv = (q/np.sqrt(lamb[lamb >= EPS])) @ adj(q)
    check(j @ p, 0)
    ops, rank, zero = complete(j, p, q, inv)
    check(ops @ f, j)
    normalized, blocks = diagnose(dissipate(cols(ops) @ adj(cols(ops))))
    check(dissipate(cols(ops @ f) @ adj(cols(ops @ f))), g)
    logical = np.kron(p, p.conj())
    check(g @ logical, 0)
    check(fixed(g), logical.shape[1])
    # Certify gain of dark population and exponential depletion outside.
    proj = p @ adj(p)
    gain = (adj(g) @ vec(proj)).reshape(proj.shape)
    check(gain, f @ f/8)
    row = dict(raw=raw, stationary=logical.shape[1], record=p.shape[1],
               completion_rank=rank, zero_compression=zero, normalized=normalized,
               depletion_bound=round(float(min(lamb[lamb >= EPS])/8), 10))
    return row, p, blocks


def fraction(x):
    y = Fraction(float(x)).limit_denominator(100000)
    check(float(y), x)
    return str(y)


def loss(g, p, blocks):
    # Only now choose arbitrary coordinate gauges for the discovered parts.
    q = p.shape[1]
    basis = frame(blocks, False)
    code = (adj(basis) @ p).T.reshape((q,)*4)
    logical = np.kron(p, p.conj())
    # Spectral projection at zero, in logical output coordinates.
    a = g + logical @ adj(logical)
    limit = adj(np.linalg.solve(adj(a), logical))
    check(limit @ g, 0)
    check(limit @ logical, np.eye(q*q))
    results = []
    for lost in range(3):
        slices = np.moveaxis(code, lost+1, 1).reshape(q, q, q*q)
        decoder = np.sqrt(q)*slices.conj().reshape(q*q, q*q)
        check(decoder @ adj(decoder), np.eye(q*q))
        auto = np.zeros((q*q, q*q), complex)
        coherent, dephased = [], []
        for i, j in product(range(q), repeat=2):
            unit = np.outer(np.eye(q)[i], np.eye(q)[j])
            check(slices[i] @ adj(slices[j]), (i == j)*np.eye(q)/q)
            pair = slices[i].T @ slices[j].conj()
            target = np.kron(unit, np.eye(q)/q)
            check(decoder @ pair @ adj(decoder), target)
            # Same pair probabilities without any coherence.
            diag = np.diag(np.diag(pair))
            check(np.diag(diag), np.diag(pair))
            for branch, rho in [(coherent, pair), (dephased, diag)]:
                out = decoder @ rho @ adj(decoder)
                branch.append(np.trace(out.reshape((q,)*4), axis1=1, axis2=3))
            # Replace the erased site by I/q, send no location flag.
            x = np.kron(np.eye(q)/q, pair).reshape((q,)*6)
            x = np.moveaxis(x, [0, 3], [lost, lost+3]).reshape(q**3, q**3)
            auto[:, q*i+j] = (limit @ vec(basis @ x @ adj(basis))).ravel()
        check(np.array(coherent).reshape(q*q, q*q), np.eye(q*q))
        # Partial transpose on the reference of the decoded Choi state.
        transposed = np.array(dephased).reshape((q,)*4).transpose(1, 2, 0, 3)
        assert np.linalg.eigvalsh(transposed.reshape(q*q, q*q)).min() > -EPS
        check(adj(vec(np.eye(q))) @ auto, adj(vec(np.eye(q))))
        fidelity = np.trace(auto)/q**2
        check(fidelity.imag, 0)
        t = (q*q*fidelity.real-1)/(q*q-1)
        u = vec(np.eye(q))
        check(auto, t*np.eye(q*q)+(1-t)*u @ adj(u)/q)
        results.append(dict(single='I/3', pair_units=q*q, dephased='PPT',
                            unflagged_entanglement_fidelity=fraction(fidelity.real),
                            retained_contrast=fraction(t)))
    assert results[0] == results[1] == results[2]
    return results


def sweep(seed, steps, filters):
    baseline_row = baseline(generate(steps, np.eye(27), seed))
    rows = []
    for r, f in [(ONE, filters[ONE])]+[(r, f) for r, f in filters.items() if r != ONE]+[
            (None, sum(filters.values())/len(filters))]:
        g = generate(steps, f, seed)
        record = dict(direction='mean' if r is None else ''.join(map(str, r)),
                      norm=None if r is None else trace(mul(r, r)))
        count = fixed(g)
        if count > 1:
            row, p, factors = discover(g)
            row['loss'] = loss(g, p, factors)
            record.update(row)
        else:
            record.update(stationary=count)
            eig = np.linalg.eigvals(g)
            assert max(eig.real) < EPS and count == 1
        rows.append(record)
        print(seed, record['direction'], count, record.get('loss', [None])[0], flush=True)
    return dict(constant=baseline_row, cases=rows)


def main():
    steps, filters = ingredients()
    rows = [sweep(seed, steps, filters) for seed in SEEDS]
    assert rows[0] == rows[1]
    report = json.dumps(dict(seeds=SEEDS, **rows[0]), indent=2)+'\n'
    path = BASE/'common_law.json'
    if sys.argv[1:] == ['--record']:
        with path.open('x') as f:
            f.write(report)
    elif sys.argv[1:] == ['--verify']:
        assert report == path.read_text()
    else:
        raise SystemExit('Use --verify')
    print('All 30 generator presentations agree in pairs.')


if __name__ == '__main__':
    main()
