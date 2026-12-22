"""Blind discovery, private damage records and autonomous relaxation.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B damage.py --verify
"""
from fractions import Fraction
from itertools import combinations, product
import json
import sys
import numpy as np
from disturbance import (BASE, EPS, adj, check, diagnose, dissipate, frame,
                         rotation, tensor, vec)

assert __debug__ and EPS == 1.e-8
SEEDS = (76331, 76332)


def mul(x, y):
    z = 0
    while y:
        if y & 1:
            z ^= x
        y >>= 1
        x <<= 1
        if x >= 32:
            x ^= 37
    return z


def power(x, steps):
    for _ in range(steps % 5):
        x = mul(x, x)
    return x


def tr(x):
    a = x
    for k in range(1, 5):
        a ^= power(x, k)
    assert a in [0, 1]
    return a


def w(x, z):
    out = np.zeros((32, 32), complex)
    for j in range(32):
        out[j ^ x, j] = (-1)**tr(mul(j, z))
    return out


def raw():
    dirs = [u for u in range(1, 32) if all(tr(mul(u, power(u, i))) == (i == 0)
                                         for i in range(5))]
    moves = [op for u in dirs for op in (w(u, 0), w(0, u), 1j*w(u, u))]
    return dirs, np.array(moves)


def energy(abc, dirs):
    a, b, c = abc
    terms = []
    for v in range(1, 32):
        if tr(v):
            continue
        z = a*v ^ b*(power(v, 1) ^ power(v, -1)) ^ c*(power(v, 2) ^ power(v, -2))
        weight = sum(tr(mul(u, v)) for u in dirs)
        sign = b*tr(mul(v, power(v, 1)))+c*tr(mul(v, power(v, 2)))
        terms.append(1j**(a*weight)*(-1)**sign*w(v, z))
    h = -sum(terms)/16
    check(h, adj(h))
    return h


def col(ops):
    return ops.reshape(len(ops), -1).T


def gram(ops):
    return col(ops) @ adj(col(ops))


def fraction(x):
    y = Fraction(float(np.real(x))).limit_denominator(100000)
    check(x, float(y))
    return str(y)


def recover_parts(cov):
    # No field labels, spectrum, bath basis or supplied factor count.
    profile, blocks = diagnose(dissipate(cov))
    assert profile['status'] == 'independent'
    local = frame(blocks, False)
    assert all(n == 2 for n, _ in blocks)
    pauli = [np.array([[0, 1], [1, 0]]), np.diag([1, -1]), np.array([[0, -1j], [1j, 0]])]
    errors = []
    for i, (_, f) in enumerate(blocks):
        for a in pauli:
            e = tensor([a if j == i else np.eye(2) for j in range(len(blocks))])
            op = local @ e @ adj(local)
            check(f @ (adj(f) @ vec(op)), vec(op))
            errors.append(op)
    check(gram(np.array(errors)), cov)
    return profile, np.array(errors)


def cool(h, bath):
    # One universal frequency filter. No record or error fed to this rule.
    roots, v = np.linalg.eigh(h)
    a = adj(v) @ bath @ v
    delta = roots[:, None]-roots[None, :]
    down = v @ (a*(delta < -EPS)) @ adj(v)
    lateral = v @ (a*(abs(delta) <= EPS)) @ adj(v)
    return down, lateral


def apply(ops, x):
    return (ops @ x @ adj(ops)).sum(0)


def ground_projection(h):
    roots, v = np.linalg.eigh(h)
    base = v[:, abs(roots-min(roots)) < EPS]
    assert len(np.unique(np.round(roots, 7))) == 2
    return base


def overlap(p, faults):
    # K_e maps an arbitrary unknown message into a damaged sector.
    k = faults @ p
    t = adj(k)[:, None] @ k
    scalar = np.trace(t, axis1=2, axis2=3)/p.shape[1]
    residual = t-scalar[:, :, None, None]*np.eye(p.shape[1])
    return k, scalar, residual


def isolated(h, errors, down):
    p = ground_projection(h)
    d, n = p.shape
    proj = p @ adj(p)
    allops = np.concatenate((np.eye(d)[None], errors))
    k, scalar, residual = overlap(p, allops)
    gamma = (adj(down) @ down).sum(0)
    check(proj @ down, down)
    check(down @ p, 0)
    # Infinite-time map into the ground for arbitrary fault superpositions.
    w0, v = np.linalg.eigh(gamma)
    active = w0 > EPS
    sub = v[:, active]
    assert np.ptp(w0[active]) < EPS
    rate = w0[active][0]
    stable = np.eye(d)-sub @ adj(sub)
    # All test inputs must live in ground plus the decaying subspace.
    check((stable-proj) @ k, 0)
    ret = np.concatenate((proj[None], down/np.sqrt(rate)))
    maps = adj(p) @ ret[:, None] @ k
    # Environmental matrix elements for each pair of alternatives.
    amplitudes = np.trace(maps, axis1=2, axis2=3)/n
    fidelities = (abs(amplitudes)**2).sum(0)
    replacement = (1+fidelities[1:].reshape(-1, 3).sum(1))/4
    check(replacement, replacement[0])
    check((abs(maps)**2).sum(axis=(0, 2, 3))/n, 1)
    passed = np.linalg.norm(residual) < EPS
    row = dict(ground=n, occupied=int(np.linalg.matrix_rank(np.hstack(k), tol=EPS)),
               stable=d-int(active.sum()), fault_rate=fraction(rate), private=bool(passed),
               replacement_fidelity=fraction(replacement[0]))
    if passed:
        check(scalar, np.eye(len(k)))
        check(maps, amplitudes[:, :, None, None]*np.eye(n))
        check(adj(amplitudes) @ amplitudes, np.eye(len(k)))
        check(gamma, np.eye(d)-proj)
        syndrome = np.hstack(k)
        check(syndrome @ adj(syndrome), np.eye(d))
        # In the inferred record basis, actual drainage is identity on
        # the message, with an arbitrary unitary change of bath basis.
        for i, j in product(range(n), repeat=2):
            x = np.zeros((n, n))
            x[i, j] = 1
            check(np.einsum('aeij,jk,aflk->efil', maps, x, maps.conj(), optimize=True),
                  np.eye(len(k))[:, :, None, None]*x)
        row.update(orthogonal_records=len(k), coherence_tests=n*n*len(k)**2)
    return row, p, k


def run(seed, dirs, ops):
    rng = np.random.default_rng(seed)
    u = rotation(rng, len(ops[0]), False)
    mix = rotation(np.random.default_rng(seed+700), len(ops), False)
    bath = (mix @ (u @ ops @ adj(u)).reshape(len(ops), -1)).reshape(ops.shape)
    profile, errors = recover_parts(gram(bath))
    print(seed, profile, flush=True)
    results = {}
    for abc in product([0, 1], repeat=3):
        key = ''.join(map(str, abc))
        h = u @ energy(abc, dirs) @ adj(u)
        down, lateral = cool(h, bath)
        result, p, k = isolated(h, errors, down)
        print(seed, key, result, flush=True)
        results[key] = result
        if result['private']:
            result.update(stress(p, k, h, down, lateral, errors))
    return profile, results


def dual(ops, x):
    rate = (adj(ops) @ ops).sum(0)
    return apply(adj(ops), x)-.5*(rate @ x+x @ rate)


def stress(p, k, h, down, lateral, errors):
    d, n = p.shape
    m = len(errors)
    p0 = p @ adj(p)
    q = np.eye(d)-p0
    up = adj(down)/np.sqrt(m)
    hot = np.concatenate((down, up))
    check((adj(up) @ up).sum(0), p0)
    check((adj(lateral) @ lateral).sum(0), (m-1)*q)
    # The reduced generator alone cannot assign a physical address.
    rng = np.random.default_rng(214)
    r = np.eye(m+1, dtype=complex)
    r[1:, 1:] = rotation(rng, m, False)
    f = np.hstack(k)
    twist = f @ np.kron(r, np.eye(n)) @ adj(f)
    check(twist @ h @ adj(twist), h)
    check(gram(twist @ hot @ adj(twist)), gram(hot))
    assert np.linalg.norm(gram(twist @ errors @ adj(twist))-gram(errors)) > 1
    # Dual equations on the entire Hilbert space, including coherences.
    for i, j in product(range(n), repeat=2):
        x = np.outer(np.eye(n)[i], np.eye(n)[j])
        center = p @ x @ adj(p)
        excited = (k[1:] @ x @ adj(k[1:])).sum(0)
        check(h @ center, center @ h)
        check(h @ excited, excited @ h)
        check(dual(down, center), excited)
        check(dual(down, excited), -excited)
        check(dual(hot, center), excited-center)
        check(dual(hot, excited), center-excited)
        check(dual(lateral, center), 0)
        check(dual(lateral, excited), -16*(excited-np.trace(x)*q/n))
    # Trace of entanglement fidelity, for all distinct-part double hits.
    double = [(i, j) for i, j in combinations(range(m), 2) if i//3 != j//3]
    two = np.stack([errors[j] @ errors[i] @ p for i, j in double])
    check(adj(p) @ two, 0)
    maps = adj(p) @ down[:, None] @ two
    check((abs(maps)**2).sum(axis=(0, 2, 3)), n)
    check(np.trace(maps, axis1=2, axis2=3), 0)
    # Generic-only cooling from an active input. At lateral rate one,
    # contrast on the excited space decays at 1+16 before discharge.
    t = Fraction(1, 17)
    fe = (1+3*t)/4
    return dict(hot_clean='1/2', hot_stationary_logical_units=n*n,
                address_ambiguity=True, double_hits=len(double), double_fidelity=0,
                lateral_decay=16, lateral_fault_fidelity=str(fe),
                lateral_replacement_fidelity=str((1+3*fe)/4))


def triangle():
    # Same syndrome for three displacements on distinct qutrits.
    # Use the previous independent check's collective-error description.
    # Two displacement triples are equivalent if shifted together.
    nonzero = [s for s in product(range(3), repeat=2) if any(s)]
    classes = []
    for a in nonzero:
        current = []
        for pos in range(3):
            x = [a if j == pos else (0, 0) for j in range(3)]
            label = tuple((u-v) % 3 for u, v in zip(x[0], x[1]))
            check(np.mod(np.sum(x, axis=0), 3), a)
            current.append(label)
        assert len(set(current)) == 3
        classes.append(len(current))
    return dict(nonzero_sectors=len(classes), alternatives=classes,
                best_unflagged_fidelity=str((1+sum(Fraction(1, n) for n in classes))/9))


def main():
    dirs, ops = raw()
    rows = [run(seed, dirs, ops) for seed in SEEDS]
    assert rows[0] == rows[1]
    report = json.dumps(dict(seeds=SEEDS, triangle=triangle(), directions=dirs,
                             bare=rows[0][0], laws=rows[0][1]), indent=2)+'\n'
    path = BASE/'damage.json'
    if sys.argv[1:] == ['--record']:
        with path.open('x') as f:
            f.write(report)
    elif sys.argv[1:] == ['--verify']:
        assert report == path.read_text()
    else:
        raise SystemExit('Use --verify')
    print('All eight laws agree across orientations.')


if __name__ == '__main__':
    main()
