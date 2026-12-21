"""Find complete independent noise sectors from an undivided generator.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B disturbance.py --verify
"""
from itertools import product, permutations
from math import gcd, isqrt, prod
import json
import sys
import numpy as np
from emergence import BASE, rotation, EPS

assert __debug__ and EPS == 1.e-8
SEEDS = (74131, 74132)


def check(a, b):
    np.testing.assert_allclose(a, b, atol=EPS, rtol=0)


def adj(a):
    return a.conj().swapaxes(-1, -2)


def vec(a):
    return a.reshape(-1, 1)


def swap(j):
    d = isqrt(len(j))
    return j.reshape((d,)*4).transpose(0, 2, 1, 3).reshape(j.shape)


def dissipate(c):
    d = isqrt(len(c))
    g = swap(c)
    eye = np.eye(d)
    rate = (adj(g) @ vec(eye)).reshape(d, d)
    return g - .5*(np.kron(rate, eye) + np.kron(eye, rate.T))


def support(g):
    d = isqrt(len(g))
    e = vec(np.eye(d))
    check(adj(e) @ g, 0)
    j = swap(g)
    check(j, adj(j))
    tmp = j - e @ (adj(e) @ j)/d
    c = tmp - (tmp @ e) @ adj(e)/d
    w, u = np.linalg.eigh(c)
    assert w.min() > -EPS
    keep = w > EPS
    check(c, (u[:, keep]*w[keep]) @ adj(u[:, keep]))
    return c, u[:, keep], w[keep]


def matrices(b):
    d = isqrt(len(b))
    return b.T.reshape(-1, d, d)


def project(b, x):
    return b @ (adj(b) @ x)


def orth(x):
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    return u[:, s > EPS]


def ideals(ad):
    # A generic sum of adjoint squares preserves each simple ideal.
    # Split on its eigenvectors, then verify the resulting algebras.
    rng = np.random.default_rng(213)
    weights = rotation(rng, len(ad), False)
    a = (weights @ ad.reshape(len(ad), -1)).reshape(ad.shape)
    w = np.arange(1., len(a)+1)
    _, v = np.linalg.eigh((w[:, None, None]*(adj(a) @ a)).sum(0))
    taken = v[:, :0]
    for x in v.T:
        if np.linalg.norm(project(taken, x)) > .5:
            continue
        z = x[:, None]
        while True:
            y = orth(np.column_stack((z, (ad @ z).transpose(1, 0, 2).reshape(len(z), -1))))
            if y.shape[1] == z.shape[1]:
                break
            z = y
        check(adj(taken) @ z, 0)
        taken = np.column_stack((taken, z))
        yield z
    check(taken @ adj(taken), np.eye(len(ad)))


def diagnose(g):
    # Only the generator enters. No input alphabet, site count or rates.
    d = isqrt(len(g))
    c, b, w = support(g)
    r = len(w)
    row = dict(rank=r)
    if not r:
        row.update(status='no noise')
        return row, []
    check(dissipate(c), g)
    a = matrices(b)
    star = adj(a).reshape(r, -1).T
    if np.linalg.norm(star-project(b, star)) > EPS:
        row.update(status='not adjoint closed')
        return row, []
    bracket = a[:, None] @ a - a @ a[:, None]
    columns = bracket.reshape(r*r, -1).T
    check(project(b, columns), columns)
    ad = (adj(b) @ columns).reshape(r, r, r).transpose(1, 0, 2)
    center = r - np.linalg.matrix_rank(ad.reshape(-1, r), tol=EPS)
    row.update(center=int(center))
    if center:
        row.update(status='nonzero center')
        return row, []
    blocks = []
    for z in ideals(ad):
        f = b @ z
        n = isqrt(f.shape[1]+1)
        assert n*n == f.shape[1]+1
        m = matrices(f)
        full = np.column_stack((vec(np.eye(d))/np.sqrt(d), f))
        products = (m[:, None] @ m).reshape(len(m)**2, -1).T
        check(project(full, products), products)
        check(project(f, adj(m).reshape(len(m), -1).T), adj(m).reshape(len(m), -1).T)
        for _, prev in blocks:
            other = matrices(prev)
            check(m[:, None] @ other, other @ m[:, None])
        blocks.append((n, f))
    blocks.sort(key=lambda x: x[0])
    sizes = [n for n, f in blocks]
    row.update(sectors=sizes, multiplicity=d//prod(sizes))
    assert d % prod(sizes) == 0
    diag = sum(f @ (adj(f) @ c @ f) @ adj(f) for n, f in blocks)
    residual = float(np.linalg.norm(c-diag))
    row['off_block_norm'] = round(residual, 9)
    if residual > EPS:
        row['status'] = 'correlated'
    elif prod(sizes) != d:
        row['status'] = 'incomplete'
    elif len(sizes) == 1:
        row['status'] = 'global'
    else:
        check(sum(dissipate(f @ (adj(f) @ c @ f) @ adj(f)) for n, f in blocks), g)
        row['status'] = 'independent'
    return row, blocks


def law(ops, u, seed, coeff=None):
    cols = (u @ np.asarray(ops) @ adj(u)).reshape(len(ops), -1).T
    w = np.eye(len(ops)) if coeff is None else coeff
    c = cols @ w @ adj(cols)
    # Replace every jump with a global linear combination.
    jump = cols @ np.linalg.cholesky(w) @ rotation(np.random.default_rng(seed+700), len(ops), False)
    check(c, jump @ adj(jump))
    return dissipate(jump @ adj(jump)), c


def first(seed):
    results = []
    for real, q, d in [(True, 2, 8), (False, 2, 8), (False, 2, 16), (False, 3, 27)]:
        u = rotation(np.random.default_rng(seed), d, real)
        h = (u*np.arange(d)) @ adj(u)
        drift = -1j*(np.kron(h, np.eye(d))-np.kron(np.eye(d), h.T))
        closed, _ = diagnose(drift)
        m = d//q
        a = np.eye(d)
        jumps = [np.outer(a[((i//m+1)%q)*m], a[i]) for i in range(d)]
        g, c = law(jumps, u, seed)
        check(g, swap(c)-np.eye(d*d))
        check(support(g+drift)[0], c)
        repair, _ = diagnose(g)
        results.append(dict(real=real, d=d, closed=closed, repair=repair))
    return results


def clock(d, cutoff):
    labels = [(a, b) for a, b in product(range(d), repeat=2)
              if 1 < d//gcd(a, b, d) <= cutoff]
    phase = np.exp(2j*np.pi*np.arange(d)/d)
    ops = [np.roll(np.diag(phase**b), a, axis=0)/np.sqrt(d) for a, b in labels]
    return labels, ops


def second(seed):
    rows = []
    for d, cutoff in [(6, 2), (6, 3), (6, 6), (8, 5), (27, 5), (30, 5)]:
        u = rotation(np.random.default_rng(seed), d, False)
        labels, ops = clock(d, cutoff)
        g, _ = law(ops, u, seed)
        row, _ = diagnose(g)
        two = {(0, 0), *labels}
        two.update(((a+c)%d, (b+e)%d) for a, b in labels for c, e in labels)
        row.update(d=d, cutoff=cutoff, through_two=len(two)-1)
        if (d, cutoff) == (6, 3):
            # Two unit vectors in coefficient space for Hermitian phases.
            i = np.eye(len(ops))
            x = i[labels.index((0, 3))]
            y = (i[labels.index((0, 2))]+i[labels.index((0, 4))])/np.sqrt(2)
            cov = i + .5*(np.outer(x, y)+np.outer(y, x))
            rates = i + .5*(np.outer(x, x)-np.outer(y, y))
            cross, _ = law(ops, u, seed, cov)
            split, _ = law(ops, u, seed, rates)
            _, b0, _ = support(g)
            _, b1, s1 = support(cross)
            _, b2, s2 = support(split)
            check(s1, s2)
            for b in (b1, b2):
                check(b @ adj(b), b0 @ adj(b0))
            row['coupled'] = diagnose(cross)[0]
            row['matched'] = diagnose(split)[0]
            # Two-jump channel support measured independently of order labels.
            step = np.eye(d*d)+g*d/len(labels)
            check(np.linalg.matrix_rank(swap((np.eye(d*d)+step) @ (np.eye(d*d)+step)), tol=EPS), len(two))
        rows.append(row)
    return rows


def tensor(ms):
    out = np.ones((1, 1))
    for m in ms:
        out = np.kron(out, m)
    return out


def site(a, index):
    return tensor([a if k == index else np.eye(len(a)) for k in range(3)])


def frame(blocks, real):
    # Choose arbitrary local gauges using only recovered matrix algebras.
    rng = np.random.default_rng(771)
    d = prod(n for n, f in blocks)
    base = np.eye(d)
    moves = []
    for n, b in blocks:
        def sample():
            h = project(b, rng.normal(size=d*d)).reshape(d, d)
            return h.real if real else h
        h = sample()
        e, v = np.linalg.eigh(h+adj(h))
        check(e.reshape(n, -1)-e.reshape(n, -1)[:, :1], 0)
        assert min(np.diff(e[::d//n])) > EPS
        p = [a @ adj(a) for a in np.split(v, n, axis=1)]
        base = base @ p[0]
        ops = [p[0]]
        h = sample()
        for j in range(1, n):
            t = p[j] @ h @ p[0]
            t = t*np.sqrt(d/n)/np.linalg.norm(t)
            check(adj(t) @ t, p[0])
            check(t @ adj(t), p[j])
            ops.append(t)
        moves.append(ops)
    w, v = np.linalg.eigh(base)
    check(w, np.r_[np.zeros(d-1), 1])
    cols = []
    for steps in product(*moves):
        c = v[:, -1]
        for m in steps:
            c = m @ c
        cols.append(c)
    u = np.column_stack(cols)
    check(adj(u) @ u, np.eye(d))
    return u


def calibration(seed, q, real):
    e = np.eye(q)
    units = [np.outer(x, y) for x, y in product(e, repeat=2)]
    jumps = [site(a, j)/q for j in range(3) for a in units]
    u = rotation(np.random.default_rng(seed), q**3, real)
    g, _ = law(jumps, u, seed)
    row, blocks = diagnose(g)
    assert row['sectors'] == [q]*3
    f = frame(blocks, real)
    for j, (_, b) in enumerate(blocks):
        for a in units:
            x = vec(f @ site(a-np.trace(a)*e/q, j) @ adj(f))
            check(project(b, x), x)
    replay, _ = law(jumps, f, seed+1)
    check(g, replay)
    return row


def squares(q):
    for rows in product(list(permutations(range(q))), repeat=q):
        if all(len(set(c)) == q for c in zip(*rows)):
            yield np.asarray(rows)


def reduce_to(v, keep, q):
    # Index 0 is the external reference only in this diagnostic.
    a = np.asarray(v).reshape([q]*4)
    other = tuple(i for i in range(4) if i not in keep)
    m = a.transpose(tuple(keep)+other).reshape(q**len(keep), -1)
    return m @ adj(m)


def entropy(rho, q):
    w = np.linalg.eigvalsh(rho)
    assert min(w) > -EPS
    x = w[w > EPS]
    return -np.dot(x, np.log(x))/np.log(q)


def profile(code):
    q = len(code)
    v = code.ravel()/np.sqrt(q)
    profiles = {}
    for mask in range(8):
        keep = tuple(j+1 for j in range(3) if mask & (1 << j))
        rb = reduce_to(v, (0,)+keep, q)
        b = reduce_to(v, keep, q)
        values = []
        for dephase in (False, True):
            def s(x):
                return entropy(np.diag(np.diag(x)) if dephase else x, q)
            mi = 1+s(b)-s(rb)
            check(mi, round(mi))
            values.append(round(mi))
        profiles[''.join('ABC'[j-1] for j in keep) or 'empty'] = values
    return profiles


def verify_code(words):
    q = len(words)
    code = np.zeros((q, q, q, q))
    for i in range(q):
        for x in words[i]:
            code[(i,)+x] = 1/np.sqrt(q)
    for lost in range(3):
        # Decode the retained pair to (logical, missing digit).
        decode = np.zeros((q*q, q*q))
        for i in range(q):
            for x in words[i]:
                a, b = x[:lost]+x[lost+1:]
                decode[q*i+x[lost], q*a+b] = 1
        check(decode @ decode.T, np.eye(q*q))
        slices = np.moveaxis(code, 1+lost, 1).reshape(q, q, q*q)
        for i, j in product(range(q), repeat=2):
            check(slices[i] @ slices[j].T, np.eye(q)*(i == j)/q)
            pair = slices[i].T @ slices[j]
            target = np.kron(np.outer(np.eye(q)[i], np.eye(q)[j]), np.eye(q)/q)
            check(decode @ pair @ decode.T, target)
            # Destroy all coherence with the same diagonal probabilities.
            check(decode @ np.diag(np.diag(pair)) @ decode.T, target*(i == j))
    # Map record 0 to 1 by permutations on B and C. Opposite single
    # faults on these records then collide if location is unknown.
    p, r = np.zeros((2, q, q))
    for a, b in zip(words[0], words[1]):
        assert a[0] == b[0]
        p[b[1], a[1]] = r[b[2], a[2]] = 1
    check(p.T @ p, np.eye(q))
    check(r.T @ r, np.eye(q))
    check(site(p, 1) @ code[0].ravel(), site(r.T, 2) @ code[1].ravel())
    return profile(code)


def triangle(q):
    latin = list(squares(q))
    rep = np.zeros((q,)*4)
    for i in range(q):
        rep[i, i, i, i] = 1
    good = []
    for a, b in product(latin, repeat=2):
        words = [[(j, int(a[i, j]), int(b[i, j])) for j in range(q)] for i in range(q)]
        if len({x[1:] for row in words for x in row}) != q*q:
            continue
        p = verify_code(words)
        if good:
            assert p == good[0]['information']
        good.append(dict(words=words, information=p))
    return dict(q=q, latin=len(latin), trials=len(latin)**2, successes=len(good),
                repetition=profile(rep), witness=good[0] if good else None)


def main():
    cases = []
    for seed in SEEDS:
        row = dict(repair=first(seed), clocks=second(seed),
                   planted=[dict(q=q, real=real, result=calibration(seed, q, real))
                            for q, real in [(2, True), (2, False), (3, False)]])
        if cases:
            assert cases[0]['data'] == row
        cases.append(dict(seed=seed, data=row))
    tri = [triangle(q) for q in (2, 3)]
    report = json.dumps(dict(cases=cases, triangle=tri), indent=2)+'\n'
    path = BASE/'disturbance.json'
    if sys.argv[1:] == ['--record']:
        with path.open('x') as f:
            f.write(report)
    elif sys.argv[1:] == ['--verify']:
        assert report == path.read_text()
    else:
        raise SystemExit('Use --verify')
    print('Both rotations agree. Latin pairs:', [(x['successes'], x['trials']) for x in tri])
    print(tri[1]['witness'])


if __name__ == '__main__':
    main()
