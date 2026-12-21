"""Three finite observer tests with no supplied spatial structure.

FRAME: calibration
CARRIER: software_orbit
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B foundations.py --verify
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

from itertools import combinations, permutations
import json
from pathlib import Path
import sys
import numpy as np

BASE = Path(__file__).parent
TOL = 1.e-8
FAMILIES = [('real', 2), ('complex', 2), ('complex', 3)]
SEEDS = [282201, 282202]


def check(x, y):
    err = float(np.max(np.abs(np.asarray(x)-y)))
    assert err < TOL, err
    return err


def rotate(rng, d, field):
    a = rng.normal(size=(d, d))
    if field == 'complex':
        a = a+1j*rng.normal(size=(d, d))
    return np.linalg.qr(a)[0]


def sources():
    # These are global spectra and basis changes. No product operators.
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for field, size in FAMILIES:
            for count in [3, 4, 5]:
                d = size**count
                # Use the SAME exact energies in both rotated presentations.
                levels = np.random.default_rng(70000+d).choice(10**9, size=d, replace=False)
                for tag, energy in [('ladder', np.arange(d, dtype=float)),
                                    ('irregular', np.sort(levels)/1.e6),
                                    ('projector', np.eye(1, d)[0])]:
                    u = rotate(rng, d, field)
                    h = (u*energy) @ u.conj().T
                    context = rotate(rng, d, field)
                    yield seed, tag, h, context


def consistency(rho, u):
    # Four disjoint blocks. Two crossing binary partitions and an
    # explicit separate coarse-graining of their common refinement.
    groups = np.arange(len(rho)) % 4
    def proj(*blocks):
        v = u[:, np.isin(groups, blocks)]
        return v @ v.conj().T
    a, b, c = proj(0, 1), proj(0, 2), proj(0)
    diag = np.diag(u.conj().T @ rho @ u).real
    joint = np.bincount(groups, weights=diag)
    born = lambda x: np.trace(rho @ x).real
    assert joint.min() >= -TOL
    return max(check(joint.sum(), 1.), check(born(a), joint[0]+joint[1]),
               check(born(b), joint[0]+joint[2]), check(a@b, c), check(b@a, c),
               check(a@a, a), check(b@b, b), check(born(c), joint[0]),
               check(a@c, c), check(c@a, c))


def elementary(d):
    q = next(k for k in range(2, d+1) if d % k == 0)
    n = 0
    while d % q == 0:
        d //= q
        n += 1
    return (q, n) if d == 1 and n >= 2 else None


def infer(h):
    # The only input to the search. The basis inside a degenerate
    # eigenspace is never used to nominate a subsystem.
    w, u = np.linalg.eigh(h)
    d = len(w)
    assert check((u*w) @ u.conj().T, h) < TOL
    if np.count_nonzero(abs(w-w[0]) > TOL) == 1:
        return 'rank-one up to offset', None
    gaps = np.diff(w)
    if gaps.min() <= TOL:
        return 'unresolved degeneracy', None
    diffs = w[:, None]-w
    g = np.sort(diffs[np.tril_indices(d, -1)])
    multiplicity = int((np.searchsorted(g, g+2*TOL, side='right')-np.arange(len(g))).max())
    if multiplicity**2 < d:
        return 'additive split excluded by gaps', None
    candidate = elementary(d)
    if not candidate or np.max(abs(w-np.linspace(w[0], w[-1], d))) >= TOL:
        return 'unresolved', None
    q, n = candidate
    # Discover the repeated equally spaced blocks in sorted energy order.
    # A convention, not an identification theorem.
    return 'additive candidate', (q, n, u, w)


def factors(h, fit):
    q, n, u, w = fit
    d = len(w)
    labels = np.arange(d)
    digits = (labels[:, None]//(q**np.arange(n))) % q
    energies = w[0]+(w[-1]-w[0])/(d-1)*(digits @ (q**np.arange(n)))
    err = check((u*energies) @ u.conj().T, h)
    # A one-symbol projector and cyclic shift generate all matrix units.
    gens = []
    for i in range(n):
        dest = labels+(((digits[:, i]+1) % q)-digits[:, i])*q**i
        shift = u[:, dest] @ u.conj().T
        projector = (u*(digits[:, i] == 0)) @ u.conj().T
        err = max(err, check(projector@projector, projector),
                  check(shift.conj().T@shift, np.eye(d)))
        for pair in gens:
            for a in pair:
                for b in [shift, projector]:
                    err = max(err, check(a@b, b@a))
        gens.append((shift, projector))
    # A transformation in the stabilizer changes the concrete factors.
    r = np.eye(d)-2*np.outer(u[:, 0], u[:, 0].conj())
    err = max(err, check(r@h, h@r))
    changed = r @ gens[0][0] @ r
    other = gens[1][0]
    comm = float(np.linalg.norm(changed@other-other@changed))
    assert comm > 1
    # A second identification of the same levels. No geometry is inferred.
    alt = labels+((digits[:, 0]+digits[:, 1]) % q)-digits[:, 0]
    assert len(set(alt)) == d
    mixed = float(w[alt[0]]-w[alt[1]]-w[alt[q*(q-1)]]
                  +w[alt[q*(q-1)+1]])
    check(mixed, -q)
    return dict(q=q, n=n, generator_checks=4*n*(n-1)//2,
                reflected_commutator=round(comm, 9), mixed_difference=round(mixed, 9)), err


def round_one():
    observations = []
    winners = []
    worst = 0.
    for seed, kind, h, context in sources():
        d = len(h)
        status, fit = infer(h)
        rho = h+(1-np.linalg.eigvalsh(h)[0])*np.eye(d)
        rho /= np.trace(rho)
        worst = max(worst, consistency(rho, context))
        row = dict(seed=seed, field='complex' if np.iscomplexobj(h) else 'real',
                   D=d, spectrum=kind, status=status)
        if fit:
            cert, err = factors(h, fit)
            row.update(cert)
            winners.append((row, fit))
            worst = max(worst, err)
        observations.append(row)
    assert worst < TOL and len(observations) == 54
    return observations, winners


def main():
    assert __debug__
    records, candidates = round_one()
    from collections import Counter
    print('Round 1', Counter(r['status'] for r in records))
    result = dict(conservation=records)
    if '--first' not in sys.argv:
        result['conditional'] = [conditional(row, fit) for row, fit in candidates]
        result['dimensions'] = dimensions(result['conditional'])
    else:
        return
    path = BASE/'foundations.json'
    encoded = json.dumps(result, indent=1)+'\n'
    if '--verify' in sys.argv:
        assert path.read_text() == encoded
        print('All three records reproduced')
    else:
        path.write_text(encoded)


def reduce_state(rho, q, n, keep):
    keep = list(keep)
    rest = [j for j in range(n) if j not in keep]
    axes = keep+rest
    k, l = q**len(keep), q**len(rest)
    v = rho.reshape((q,)*(2*n)).transpose(axes+[a+n for a in axes])
    return np.trace(v.reshape(k, l, k, l), axis1=1, axis2=3)


def samples(q, n):
    d = q**n
    phi = np.zeros(d)
    phi[np.arange(q)*((d-1)//(q-1))] = 1/np.sqrt(q)
    joint = (np.outer(phi, phi)+np.eye(d)/d)/2
    return phi, joint, np.diag(np.diag(joint))


def response(rho, q, n, i, j):
    # i,j use tensor-axis order, most significant digit first. Reserve
    # the last column for no pulse. Separate fresh preparation per input.
    keep = [k for k in range(n) if k not in (i, j)]
    env = reduce_state(rho, q, n, keep).diagonal().real
    indices = np.arange(q**n).reshape((q,)*n).transpose([i,j]+keep).reshape(q,q,-1)
    mean_x = np.ones((2, q**n+1))
    for symbol in [0, 1]:
        for bit in [0, 1]:
            mean_x[symbol, indices[symbol, bit]] -= 2*env
    return abs(mean_x[0]-mean_x[1])/2


def conditional(row, fit):
    q, n, u, w = fit
    d = q**n
    phi, ent, sep = samples(q, n)
    # Embed into the discovered candidate, then pull back for reductions.
    states = []
    for s in (ent, sep):
        global_state = u@s@u.conj().T
        recovered = u.conj().T@global_state@u
        check(recovered, s)
        states.append(recovered)
    a, b = states
    fidelity = [float((phi@s@phi).real) for s in states]
    assert fidelity[0] > 1/q and fidelity[1] <= 1/q
    matched = 0
    for k in range(1, n):
        for group in combinations(range(n), k):
            check(reduce_state(a, q, n, group), reduce_state(b, q, n, group))
            matched += 1
    dist = []
    for s in states:
        square = np.zeros((n, n))
        for i, j in combinations(range(n), 2):
            probs = reduce_state(s, q, n, [i,j]).diagonal().real.reshape(q,q)
            check(probs.sum(axis=0), np.ones(q)/q)
            square[i,j] = square[j,i] = 1-np.trace(probs)
        dist.append(square)
    check(dist[0], dist[1])
    pairs = list(permutations(range(n), 2))
    answers = [np.stack([response(s, q, n, i, j) for i, j in pairs]) for s in states]
    check(answers[0], answers[1])
    check(answers[0][:,-1], 0.)
    spread = np.ptp(answers[0], axis=0)
    check(dist[0], (1-np.eye(n))*dist[0][0,1])
    record = dict(field=row['field'], D=d, seed=row['seed'], q=q, n=n,
                  matched=matched, fidelity=np.round(fidelity, 10).tolist(),
                  mismatch=[np.round(x, 10).tolist() for x in dist],
                  tests=len(pairs)*(d+1), unequal_pulses=int(sum(spread > TOL)),
                  max_spread=round(float(max(spread)), 10),
                  pulses=np.round(answers[0], 10).tolist())
    print('Round 2', row['field'], d, matched, record['unequal_pulses'],
          record['max_spread'])
    return record


def dimensions(records):
    summary = []
    for row in records:
        q, n = row['q'], row['n']
        affine = (q*(q+1)//2 if row['field']=='real' else q*q)-1
        center = np.eye(n)-np.ones((n,n))/n
        ranks = []
        for square in row['mismatch']:
            gram = -.5*center@np.array(square)@center
            vals = np.linalg.eigvalsh(gram)
            assert vals.min() > -TOL
            ranks.append(int(sum(vals > TOL)))
        summary.append(dict(field=row['field'], q=q, n=n, seed=row['seed'],
                            single=affine, ranks=ranks))
        print('Round 3', row['field'], q, n, affine, ranks)
    return summary


if __name__ == '__main__':
    main()
