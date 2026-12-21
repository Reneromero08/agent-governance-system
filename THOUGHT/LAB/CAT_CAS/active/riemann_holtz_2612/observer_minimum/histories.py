"""All finite histories in a single reversible quantum space.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B histories.py --verify
"""
from emergence import rotation, periodic, BASE, dag
from itertools import product, combinations
import json
import sys
import numpy as np

EPS = 1.e-8
assert __debug__


def near(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=EPS)


def inputs():
    for real, d in [(True, 8), (False, 8), (False, 27)]:
        rng = np.random.default_rng(39000+d)
        for name, step, ray in [('generic', rotation(rng, d, real), np.eye(d)[0]),
                                ('clock', *periodic(d, real))]:
            for seed in [39041, 39042]:
                r = rotation(np.random.default_rng(seed), d, real)
                x = r@ray
                yield name, seed, r@step@dag(r), np.outer(x, x.conj())


def pack(batch):
    # Real Hilbert-Schmidt coordinates of self-adjoint effects.
    d = batch.shape[-1]
    i, j = np.triu_indices(d, 1)
    cross = batch[:, i, j]*np.sqrt(2)
    parts = [np.diagonal(batch, axis1=1, axis2=2).real, cross.real]
    if np.iscomplexobj(batch):
        parts.append(cross.imag)
    return np.column_stack(parts)


def unpack(rows, d, dtype):
    out = np.zeros((len(rows), d, d), dtype=dtype)
    i, j = np.triu_indices(d, 1)
    out[:, range(d), range(d)] = rows[:, :d]
    a = rows[:, d:d+len(i)]/np.sqrt(2)
    if np.iscomplexobj(out):
        a = a+1j*rows[:, d+len(i):]/np.sqrt(2)
    out[:, i, j] = a
    out[:, j, i] = a.conj()
    return out


def waiting(u, p):
    # Group equal eigenphase ratios. For distinct frequencies the powers
    # form a Vandermonde system, so this spans the unbounded waiting orbit.
    w, v = np.linalg.eig(u)
    near(dag(v)@v, np.eye(len(u)))
    z = dag(v)@p@v
    ratios = w.conj()[:, None]*w[None, :]
    used = np.zeros(z.shape, bool)
    basis = [np.eye(len(u), dtype=u.dtype)]
    for i, j in np.ndindex(z.shape):
        if used[i, j]:
            continue
        mask = abs(ratios-ratios[i,j]) < EPS
        used |= mask | mask.T
        x = v@(mask*z)@dag(v)
        for a in [(x+dag(x))/2, (x-dag(x))/(2j)]:
            if np.isrealobj(u):
                near(a.imag, 0)
                a = a.real
            basis.append(a)
    return pack(np.stack(basis))


def effects(u, p):
    d = len(u)
    eye = np.eye(d, dtype=u.dtype)
    near(dag(u)@u, eye)
    near(p@p, p)
    near(np.trace(p), 1)
    near(p, dag(p))
    steps = [u, p, eye-p]
    new = waiting(u, p)
    n = new.shape[1]
    basis = np.empty((0, n))
    sizes = []
    while len(basis) < n:
        for _ in range(2):
            new -= (new@basis.T)@basis
        _, values, vh = np.linalg.svd(new, full_matrices=False)
        block = vh[values > EPS]
        if not len(block):
            break
        basis = np.vstack([basis, block])
        sizes.append(len(basis))
        if len(basis) == n:
            break
        batch = unpack(block, d, u.dtype)
        new = np.vstack([pack(dag(k)@batch@k) for k in steps])
    near(basis@basis.T, np.eye(len(basis)))
    batch = unpack(basis, d, u.dtype)
    for k in steps:
        y = pack(dag(k)@batch@k)
        near(y, (y@basis.T)@basis)
    return dict(no_output=1, wait_then_return=sizes[0], closure=sizes,
                all_measurements=n, invisible=n-len(basis)), basis


def clock_slots(u, p, basis):
    d = len(u)
    _, v = np.linalg.eigh(p)
    orbit = [v[:, -1]]
    for _ in range(d-1):
        orbit.append(u@orbit[-1])
    v = np.column_stack(orbit)
    near(dag(v)@v, np.eye(d))
    near(u@v, np.roll(v, -1, axis=1))
    transformed = dag(v)@unpack(basis, d, u.dtype)@v
    near(pack(transformed)[:, d:], 0)
    assert len(basis) == d
    # Two orthogonal states with opposite signs and identical diagonals.
    a, b = (v[:,0]+v[:,1])/np.sqrt(2), (v[:,0]-v[:,1])/np.sqrt(2)
    near(np.vdot(a,b), 0)
    gap = np.outer(a,a.conj())-np.outer(b,b.conj())
    near(basis@pack(gap[None])[0], 0)
    return v


def cyclic_word(q):
    words = []
    for n in (1,3):
        for w in product(range(q), repeat=n):
            if all(w < w[i:]+w[:i] for i in range(1,n)):
                words.append(w)
    return tuple(c for w in sorted(words) for c in w)


def windows(w, n):
    return [tuple(w[(i+j)%len(w)] for j in range(n)) for i in range(len(w))]


def qualifies(w, q):
    d = q**3
    return (len(w) == d and len(set(windows(w, d))) == d and
            all(windows(w, 2).count(x) == q for x in product(range(q), repeat=2)) and
            len(set(windows(w, 3))) < d)


def rivals(w):
    d = len(w)
    for i,j in combinations(range(d+1), 2):
        if w[i%d] == w[j%d]:
            yield ['reverse', i, j], w[:i+1]+w[i+1:j][::-1]+w[j:]
    for i,j,k in combinations(range(d+1), 3):
        if w[i%d] == w[j%d] == w[k%d] and w[i%d] not in w[i+1:j]+w[j+1:k]:
            yield ['exchange', i, j, k], w[:i]+w[j:k]+w[i:j]+w[k:]


def role(w, q, orbit):
    d = len(w)
    assert d == q**3 and len(set(windows(w,d))) == d
    a = np.roll(w,-1)
    b = np.array(w)
    assert all(sum((a == x)&(b == y)) == q for x,y in product(range(q), repeat=2))
    # In slot coordinates all constraints are diagonal operator identities.
    # A at t is B at t+1 on the whole space.
    shift = np.roll(np.eye(d), 1, axis=0)
    for letter in range(q):
        near(shift.T@np.diag((b == letter).astype(int))@shift, np.diag((a == letter).astype(int)))
    # Least prefix length that identifies the current position.
    memory = next(n for n in range(1,d+1) if len(set(windows(w,n))) == d)
    assert orbit.shape == (d,d)
    # At a fixed A, positive future response to varying B, possibly delayed.
    delays = []
    for t in range(1,d):
        nxt = np.roll(a,-t)
        if any(len({tuple(np.bincount(nxt[(a==x)&(b==y)], minlength=q))
                    for y in range(q)}) > 1 for x in range(q)):
            delays.append(t)
    assert delays
    return dict(B=''.join(map(str,w)), A=''.join(map(str,a)), prefix=memory,
                triples=len(set(windows(w,3))), transfer_positions=d,
                first_return=delays[0])


def roles(orbit):
    d = len(orbit)
    q = round(d**(1/3))
    assert d == q**3
    w = cyclic_word(q)
    assert len(set(windows(w,3))) == d
    assert not qualifies((0,)*d, q)
    first = role(w, q, orbit)
    for count,(move,other) in enumerate(rivals(w), 1):
        if qualifies(other,q):
            return dict(constant_classes=1, tried=count, move=move,
                        readings=[first, role(other,q,orbit)])
    return dict(constant_classes=1, move=None, readings=[first])


def influence(cells, dest, q):
    # cells[dest now, source now, residual] is the physical slot.
    # Every row pair is related by exchanging two source symbols at fixed
    # destination and fixed residual, on the entire space.
    d = len(dest)
    scores, best, fixed = [], [], []
    for t in range(1, d+1):
        out = dest[(cells+t)%d]
        peak, witness = -1, None
        changes = 0
        for x in range(q):
            for y,z in combinations(range(q), 2):
                swapped = cells.copy()
                swapped[:, [y,z]] = cells[:, [z,y]]
                perm = swapped.ravel()[np.argsort(cells.ravel())]
                near(perm[perm], np.arange(d))
                near(dest[perm], dest)
                src = cells[x,y]
                left, right = out[x,y], dest[(perm[src]+t)%d]
                near(right, out[x,z])
                changes += int(sum(left != right))
                hist = [np.bincount(v, minlength=q) for v in (left,right)]
                tv_num = int(abs(hist[0]-hist[1]).sum()//2)
                if tv_num > peak:
                    peak = tv_num
                    witness = dict(held=x, compare=[y,z], counts=[h.tolist() for h in hist],
                                   slots=[src.tolist(), perm[src].tolist()])
        scores.append(peak)
        best.append(witness)
        fixed.append(changes)
    i = next(i for i,v in enumerate(scores) if v)
    return dict(denominator=q, numerators=scores, first=i+1, witness=best[i],
                at_one=best[0], changed_fixed_residual=fixed)


def geometry(row, orbit, u, p, basis):
    d = len(orbit)
    q = round(d**(1/3))
    a,b = (np.array(list(map(int,row[key]))) for key in ('A','B'))
    slots = np.array([[np.flatnonzero((a==x)&(b==y)) for y in range(q)] for x in range(q)])
    assert slots.shape == (q,q,q)
    forward = influence(slots.swapaxes(0,1), b, q)
    backward = influence(slots, a, q)
    assert forward['numerators'][0] == q and backward['first'] == row['first_return']
    # Full period of return probabilities is a permutation matrix.
    tests = np.array([abs(orbit[:,0].conj()@np.roll(orbit,-t,axis=1))**2 for t in range(d)])
    near(np.max(abs(tests[:,:,None]-tests[:,None,:]), axis=0), 1-np.eye(d))
    # The channel from slots to the joint role basis is a permutation.
    pos = slots[range(q),range(q),0]
    ket = orbit[:,pos].sum(axis=1)/np.sqrt(q)
    pure = np.outer(ket, ket.conj())
    mix = orbit[:,pos]@dag(orbit[:,pos])/q
    diff = pure-mix
    for matrix in (pure, mix):
        r = orbit[:,slots.ravel()]
        tensor = (dag(r)@matrix@r).reshape((q,)*6)
        near(np.einsum('abcdbc->ad',tensor),np.eye(q)/q)
        near(np.einsum('abcaec->be',tensor),np.eye(q)/q)
    near(basis@pack(diff[None])[0], 0)
    # A step is a permutation and both return branches are diagonal.
    # All three backward maps preserve slot diagonality, as do exchanges.
    near(dag(orbit)@p@orbit, np.diag(np.arange(d)==0))
    near(dag(orbit)@u@orbit, np.roll(np.eye(d),1,axis=0))
    for _ in range(d):
        delta = np.diag(dag(orbit)@diff@orbit).real
        near(delta,0)
        for letters in [a,b]:
            near(np.bincount(letters, weights=delta, minlength=q),0)
        diff = u@diff@dag(u)
    near(np.vdot(ket,pure@ket),1)
    near(np.vdot(ket,mix@ket),1/q)
    return dict(forward=forward, reverse=backward, coherent_slots=pos.tolist(),
                return_gap=0, global_overlap=[1,round(1/q,10)], slot_distance=1)


def main():
    rows = []
    for name,seed,u,p in inputs():
        ranks, basis = effects(u,p)
        row = dict(model=name, seed=seed, D=len(u),
                   field='real' if np.isrealobj(u) else 'complex', ranks=ranks)
        if name == 'clock':
            v = clock_slots(u,p,basis)
            info = roles(v)
            row['clock'] = info
            for r in info['readings']:
                r.update(geometry(r,v,u,p,basis))
        print(name,seed,len(u),ranks['closure'],
              [(r['first_return'],r['reverse']['numerators'][:2],
                r['reverse']['changed_fixed_residual'][0])
               for r in row.get('clock',{}).get('readings',[])],flush=True)
        if len(rows)%2:
            assert dict(rows[-1],seed=seed) == row
        rows.append(row)
    data = json.dumps(rows, indent=1)+'\n'
    path = BASE/'histories.json'
    if sys.argv[1:] == ['--verify']:
        assert path.read_text() == data
        print('All-history ledger reproduced')
    elif sys.argv[1:] == ['--record']:
        with path.open('x') as f:
            f.write(data)
    else:
        raise SystemExit('Use --verify to replay')


if __name__ == '__main__':
    main()
