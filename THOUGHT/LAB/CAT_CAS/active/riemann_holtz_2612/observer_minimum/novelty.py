"""Distinguish fresh capacity from the necessity of new randomness.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B novelty.py --verify
"""
from itertools import product
import json
import sys
import numpy as np
from emergence import BASE, EPS, rotation, dag, check

assert __debug__ and EPS == 1.e-8
SEEDS = (78531, 78532)
WEIGHTS = ((.5, .5), (.25, .75))
I = np.eye(2)
X = I[::-1]
Z = np.diag([1., -1.])
Y = 1j*X @ Z
PAULI = [I, X, Y, Z]


def adj(x):
    return x.conj().swapaxes(-1, -2)


def vec(x):
    return x.reshape(-1)


def entropy(p):
    a = np.array(p)
    a = a[a > EPS]
    return round(abs(float(-a @ np.log2(a))), 9)


def proj(v):
    return np.outer(v, v.conj())


def mat(s, x):
    m = int(np.sqrt(len(s)))
    return (s @ vec(x)).reshape(m, m)


def channel(k):
    return sum(np.kron(a, a.conj()) for a in k)


def scrambled(k, u, rng):
    # Mix amplitudes as well as output coordinates.
    a = u @ np.array(k, complex)
    b = (rotation(rng, len(a), False) @ a.reshape(len(a), -1)).reshape(a.shape)
    check(channel(a), channel(b))
    return channel(b)


def recover(s):
    # Input: a map alone. Extract minimal amplitudes from its Choi matrix.
    n, m = [int(np.sqrt(d)) for d in s.shape]
    check(vec(np.eye(n)) @ s, vec(np.eye(m)))
    j = s.reshape(n, n, m, m).transpose(0, 2, 1, 3).reshape(n*m, n*m)
    check(j, dag(j))
    vals, v = np.linalg.eigh(j)
    assert min(vals) > -EPS
    p = vals[vals > EPS]/m
    a = v[:, vals > EPS].T.reshape(-1, n, m)*np.sqrt(m)
    check(channel(a*np.sqrt(p[:, None, None])), s)
    frame = np.hstack(a)
    ok = bool(np.linalg.norm(dag(frame) @ frame-np.eye(len(p)*m)) < EPS)
    row = dict(input=m, output=n, reversible=ok, choi_rank=len(p))
    if not ok:
        return row, None
    # An intrinsic embedding independent of a basis for the new factor.
    w, v = np.linalg.eigh(mat(s, np.eye(m)))
    keep = w > EPS
    inv = (v[:, keep]/np.sqrt(w[keep])) @ dag(v[:, keep])
    old = np.kron(inv, inv.conj()) @ s
    check(old, channel(a))
    decoder = channel(adj(a))
    check(decoder @ s, np.eye(m*m))
    row.update(fresh_bits=entropy(p), weights=np.round(p, 9).tolist())
    return row, (frame, old, decoder, a)


def first(seed):
    rng = np.random.default_rng(seed)
    u = rotation(rng, 3, False)
    x = u @ np.ones(3)/np.sqrt(3)
    step = (u*np.exp(2j*np.pi*np.sqrt([0, 2, 3]))) @ dag(u)
    result = {}
    for key, op in [('scalar', np.eye(3)), ('irrational', step)]:
        states = np.column_stack([np.linalg.matrix_power(op, j) @ x for j in range(64)])
        gram = abs(dag(states) @ states)
        count = sum(not np.any(gram[j, :j] > 1-EPS) for j in range(64))
        for y in states.T:
            check(np.linalg.eigvalsh(proj(y)), [0, 0, 1])
        result[key] = dict(distinct_rays=count, span=int(np.linalg.matrix_rank(states, tol=EPS)),
                           state_entropy=0)
    rows = {}
    for m in (2, 3):
        unit = np.eye(m)
        u = rotation(rng, 2*m, False)
        basis = np.eye(2*m)
        random = rotation(rng, 4*m, False)[:, :m].reshape(2, 2*m, m)
        # A mixed output independent of the input. Same output size.
        controls = dict(isometry=[basis[:, :m]],
                        erase=[np.outer(y, x)/np.sqrt(2) for y in basis[:2] for x in unit],
                        dephase=[np.outer(y, x) for y, x in zip(basis, unit)],
                        generic=random)
        for p in WEIGHTS:
            controls[str(p[0])] = [np.sqrt(a)*np.kron(v[:, None], unit) for a, v in zip(p, I)]
        rows[str(m)] = {k: recover(scrambled(ops, u, rng))[0] for k, ops in controls.items()}
    result['channels'] = rows
    return result


def flag(p):
    return [np.sqrt(a)*np.kron(v[:, None], op) for a, v, op in zip(p, I, [I, X])]


def blank(states):
    # Replace the indicated qubit by a fixed state in the indicated frame.
    return channel([np.kron(np.outer(states, x), I) for x in I])


def fidelity(s):
    # Check a maximally entangled reference directly.
    out = sum(np.kron(np.outer(x, y), mat(s, np.outer(x, y)))
              for x, y in product(I, repeat=2))/2
    phi = vec(I)/np.sqrt(2)
    f = np.vdot(phi, out @ phi)
    check(f.imag, 0)
    check(f, np.trace(s)/4)
    return round(float(f.real), 8)


def second(seed, p):
    rng = np.random.default_rng(seed+10)
    u = rotation(rng, 4, False)
    s = scrambled(flag(p), u, rng)
    row, (w, old, decoder, amps) = recover(s)
    assert row['reversible']
    # Verify the old and fresh algebras via the reconstructed isometries.
    fresh = [w @ np.kron(a, I) @ dag(w) for a in PAULI]
    prior = [mat(old, a) for a in PAULI]
    check(np.linalg.matrix_rank(np.stack([vec(a @ b) for a, b in product(fresh, prior)]),
                                tol=EPS), 16)
    for a, b in product(fresh, prior):
        check(a @ b, b @ a)
    check(prior[3], u @ np.kron(Z, Z) @ dag(u))
    check(prior[1], u @ np.kron(I, X) @ dag(u))
    entries = []
    for state in (I[0], I[1], (I[0]+I[1])/np.sqrt(2), (I[0]+1j*I[1])/np.sqrt(2)):
        single = w @ np.kron(state[:, None], I)
        alternative = channel([single])
        replace = channel([w]) @ blank(state) @ channel([dag(w)])
        check(replace @ s, alternative)
        check(dag(replace) @ old, old)
        check(decoder @ alternative, np.eye(4))
        check(recover(alternative)[0]['fresh_bits'], 0)
        entries.append(fidelity(decoder @ alternative))
    erase = channel([u]) @ blank(I[0]) @ channel([dag(u)])
    damaged = decoder @ erase @ s
    check(damaged, p[0]*np.eye(4)+p[1]*np.kron(X, X))
    z = mat(dag(erase), prior[3])
    check(z, u @ np.kron(I, Z) @ dag(u))
    assert np.linalg.norm(z-prior[3]) > 1
    # Rotate the record of the same channel; all prior observables are fixed.
    h = (X+Z)/np.sqrt(2)
    twist = u @ sum(np.kron(np.outer(x, y)*h[i, j], a @ b) for i, (x, a)
                    in enumerate(zip(I, (I, X))) for j, (y, b)
                    in enumerate(zip(I, (I, X)))) @ dag(u)
    check(dag(twist) @ twist, np.eye(4))
    check(channel([twist]) @ old, old)
    invariant = bool(np.linalg.norm(channel([twist]) @ s-s) < EPS)
    return dict(controlled_fidelity=entries, visible_flag_erase=fidelity(damaged),
                rotation_preserves_map=invariant, old_dimension=4, fresh_dimension=4)


def third(seed, p):
    rng = np.random.default_rng(seed+20)
    steps = []
    all_prior = np.eye(4)
    composed = np.eye(4)
    entropy_profile = []
    dims = []
    relative = []
    for t in range(4):
        d = 2**(t+1)
        u = rotation(rng, 2*d, False)
        s = scrambled([np.sqrt(a)*np.kron(v[:, None], np.eye(d))
                       for a, v in zip(p, I)], u, rng)
        result, (w, old, dec, amps) = recover(s)
        assert result['reversible']
        one = channel([amps[0]])
        check(dec @ one, np.eye(d*d))
        check(dec @ s, np.eye(d*d))
        # Full old factor + 4 commuting matrix units exhaust the new space.
        # Intertwining identities imply commutation on every input operator.
        family = []
        for a in PAULI:
            y = w @ np.kron(a, np.eye(d)) @ dag(w)
            family.append(y)
            check(y @ w, w @ np.kron(a, np.eye(d)))
        check(np.linalg.matrix_rank(old, tol=EPS), d*d)
        check(np.linalg.matrix_rank(np.stack([vec(y) for y in family]), tol=EPS), 4)
        relative = [[mat(old, y) for y in fam] for fam in relative] + [family]
        all_prior = old @ all_prior
        composed = s @ composed
        end_row, (_, end_old, end_dec, _) = recover(composed)
        check(end_old, all_prior)
        check(end_dec @ composed, np.eye(4))
        entropy_profile.append(end_row['fresh_bits'])
        dims.append(4*d*d)
        steps.append((s, old, dec, one, w))
    for i, fam in enumerate(relative):
        for x in fam:
            for other in relative[:i]:
                for y in other:
                    check(x @ y, y @ x)
            for z in PAULI:
                y = mat(all_prior, z)
                check(x @ y, y @ x)
    check(np.linalg.matrix_rank(np.stack([vec(y) for fam in relative for y in fam[1:]]),
                                tol=EPS), 12)
    # Collapse any chosen birth, or all of them, with identical later laws.
    tests = []
    for erased in ({0}, {1}, {2}, {3}, {0, 1, 2, 3}):
        out = np.eye(4)
        for i, (s, _, _, one, _) in enumerate(steps):
            out = (one if i in erased else s) @ out
        recovered = out
        for _, _, dec, _, _ in reversed(steps):
            recovered = dec @ recovered
        check(recovered, np.eye(4))
        check(end_dec @ out, np.eye(4))
        report, _ = recover(out)
        tests.append(dict(removed=sorted(i+1 for i in erased),
                          fidelity=fidelity(recovered), rank=report['choi_rank'],
                          fresh_bits=report['fresh_bits']))
    # Entangle the first two records at step 2. The product of their
    # weight matrices has a degeneracy even for unequal probabilities.
    first_s, _, _, _, w1 = steps[0]
    second_s, second_old, _, _, w2 = steps[1]
    pair_frame = w2 @ np.kron(I, w1)
    gate = np.eye(4)
    gate[1:3, 1:3] = (X+Z)/np.sqrt(2)
    interchange = np.eye(4)[[0, 2, 1, 3]]
    contrast = []
    for op in (gate, interchange):
        g = pair_frame @ np.kron(op, I) @ dag(pair_frame)
        modified = channel([g]) @ second_s
        check(modified @ first_s, second_s @ first_s)
        assert np.linalg.norm(modified-second_s) > EPS
        _, (_, modified_old, _, _) = recover(modified)
        check(modified_old, channel([g]) @ second_old)
        # Squared distance of the moved first record Z from the
        # entire original inherited algebra at dimension eight.
        z = mat(second_old, w1 @ np.kron(Z, I) @ dag(w1))
        y = vec(g @ z @ dag(g))
        check(dag(second_old) @ second_old, 2*np.eye(16))
        res = y-second_old @ (dag(second_old) @ y)/2
        sq = float(np.vdot(res, res).real)
        assert sq > EPS
        reduced = op[:, 1].reshape(2, 2)
        schmidt = int(np.linalg.matrix_rank(reduced, tol=EPS))
        alt = modified @ first_s
        for step, *_ in steps[2:]:
            alt = step @ alt
        check(alt, composed)
        contrast.append(dict(branch_schmidt_rank=schmidt, squared_distance=round(sq, 8)))
    return dict(algebra_dimensions=[4]+dims, new_commutant_dimensions=[4]*4,
                entropy=entropy_profile, interventions=tests, alternative_maps=contrast)


def main():
    rows = []
    for seed in SEEDS:
        item = dict(motion=first(seed), knockout=[second(seed, p) for p in WEIGHTS],
                    growing=[third(seed, p) for p in WEIGHTS])
        rows.append(item)
    assert rows[0] == rows[1]
    result = json.dumps(dict(seeds=SEEDS, **rows[0]), indent=2)+'\n'
    path = BASE/'novelty.json'
    if sys.argv[1:] == ['--record']:
        with path.open('x') as f:
            f.write(result)
    elif sys.argv[1:] == ['--verify']:
        assert path.read_text() == result
    else:
        raise SystemExit('Use --verify')
    for r in rows[0]['growing']:
        print(r)
    print('Two orientations matched.')


if __name__ == '__main__':
    main()
