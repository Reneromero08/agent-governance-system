"""Finite, closed survival without input roles.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B selection.py --verify
"""
from collections import Counter, defaultdict
from itertools import combinations, combinations_with_replacement
from math import comb, gcd
from hashlib import sha256
from pathlib import Path
import sys
import json
import numpy as np
from emergence import rotation

assert __debug__
D = 12
SEEDS = (77431, 77432)
ROOT = np.exp(2j*np.pi/D)
OUT = Path(__file__).with_name('selection.json')


def eq(x, y):
    np.testing.assert_allclose(x, y, atol=1.e-8, rtol=0)


def dag(x):
    return x.conj().T


def period(r):
    return D//gcd(D, *r)


def grid():
    # Fix one record eigenphase to zero using the opposite phase on V.
    witnesses = defaultdict(dict)
    loose = set()
    for m in range(2, D):
        if D % m:
            continue
        q = D//m
        messages = [s for s in combinations_with_replacement(range(D), q) if s[0] != s[-1]]
        for other in combinations(range(1, D), m-1):
            r = (0,)+other
            t = period(r)
            for s in messages:
                spec = bytes(sorted((x+y) % D for x in r for y in s))
                loose.add(spec)
                if any(t*(y-s[0]) % D for y in s):
                    witnesses[spec].setdefault((m, t), (r, s))
    # Independently visit all candidate laws, including the empty matches.
    summary = Counter()
    classes = Counter()
    digest = sha256()
    for word in combinations_with_replacement(range(D), D):
        spec = bytes(word)
        if spec not in witnesses:
            classes['return_scalar_only' if spec in loose else 'no_moving_product'] += 1
            continue
        shapes = sorted(witnesses[spec])
        for m, t in shapes:
            summary[f'{m}/{t}'] += 1
            digest.update(spec+bytes([m, t]))
        classes['multiple_sizes' if len({m for m, t in shapes}) > 1 else 'one_size'] += 1
    assert sum(classes.values()) == comb(2*D-1, D)
    result = dict(total=sum(classes.values()), passed=len(witnesses),
                  classes=dict(sorted(classes.items())), by_size_period=dict(sorted(summary.items())),
                  digest=digest.hexdigest())
    return result, witnesses


def test_orbit(u, basis, r, s):
    m, q = len(r), len(s)
    indices = [int((x+y) % D) for x in r for y in s]
    order = np.argsort(indices, kind='stable')
    change = basis[:, np.argsort(order)]
    a, v = np.diag(ROOT**np.array(r)), np.diag(ROOT**np.array(s))
    eq(u @ change, change @ np.kron(a, v))
    embed = change @ np.kron(np.ones((m, 1))/np.sqrt(m), np.eye(q))
    b = [embed]
    for _ in range(2*D):
        b.append(u @ b[-1] @ dag(v))
    x = np.hstack(b)
    assert np.linalg.matrix_rank(x, tol=1.e-8) == D
    gram = (dag(x) @ x).reshape(len(b), q, len(b), q)
    hist = gram[:, 0, :, 0]
    eq(dag(x) @ x, np.kron(hist, np.eye(q)))
    assert np.linalg.matrix_rank(hist, tol=1.e-8) == m
    t = period(r)
    assert next(j for j in range(1, D+1) if abs(hist[0, j]) > 1-1.e-8) == t
    eq(b[t], embed)
    ret = np.linalg.matrix_power(v, t)
    assert np.linalg.norm(ret-ret[0, 0]*np.eye(q)) > 1.e-8


def first(witnesses, seed):
    u0 = rotation(np.random.default_rng(seed), D, False)
    examples = {}
    for spec, choices in sorted(witnesses.items()):
        for key, pair in sorted(choices.items()):
            examples.setdefault(key, (spec, pair))
    complete = bytes(range(D))
    runs = list(examples.values()) + [(complete, pair) for pair in witnesses[complete].values()]
    for spec, (r, s) in runs:
        u = (u0*ROOT**np.array(list(spec))) @ dag(u0)
        # Reconstruct the eigenbasis from the globally rotated step.
        h = np.exp(.137j)*u
        _, z = np.linalg.eigh((h+dag(h))/2)
        phases = np.diag(dag(z) @ u @ z)
        ix = np.rint(np.angle(phases)*D/(2*np.pi)).astype(int) % D
        assert sorted(ix) == list(spec)
        test_orbit(u, z[:, np.argsort(ix)], r, s)
    assert bytes(D) not in witnesses
    # A fixed irrational grid offset between neighboring phases has
    # no root-of-unity ratios. Exact proof in the report.
    generic = np.exp(2j*np.pi*np.sqrt(2)*np.arange(D))
    for i, j in combinations(range(D), 2):
        assert min(abs((generic[i]/generic[j])**np.arange(1, D+1)-1)) > 1.e-8
    return dict(examples=len(examples), complete=[list(k) for k in sorted(witnesses[complete])],
                identity=False, incommensurate=False)


def second():
    ledger = []
    for hits in range(1, 6):
        h = 2**hits
        q = 2
        # Distinguishable input alternatives retain every message
        # matrix element when their labels are moved into memory.
        # Test the most generous return-only capacity independently
        # of the extra distinguishable ready/away condition below.
        required = h*q
        transport = rotation(np.random.default_rng(77450+hits), required, False)
        states = transport.reshape(required, h, q)
        gram = np.einsum('xai,xbj->abij', states.conj(), states)
        eq(gram, np.eye(h)[:, :, None, None]*np.eye(q))
        if required > D:
            # No compression of a full basis into D rows is isometric.
            projected = transport[:D]
            assert np.linalg.matrix_rank(projected) == D
            eq(np.linalg.norm(dag(projected) @ projected-np.eye(required))**2, required-D)
        # Tight conditional construction: rotate an already present
        # history word at each return, distinguish away and ready.
        shift = np.zeros((2*h, 2*h))
        for w in range(h):
            nxt = (2*w) % h + w//(h//2)
            shift[h+w, w] = shift[nxt, h+w] = 1
        eq(dag(shift) @ shift, np.eye(2*h))
        eq(np.linalg.matrix_power(shift, 2*hits), np.eye(2*h))
        x = np.eye(2*h)[:, :h]
        seen = []
        for _ in range(hits):
            x = shift @ x
            eq(x[:h], 0)
            seen.append(x[h:].argmax(axis=0)//(h//2))
            x = shift @ x
            eq(x[h:], 0)
        words = {tuple(bits) for bits in zip(*seen)}
        assert len(words) == h
        eq(x, np.eye(2*h)[:, :h])
        gate = np.diag([1, ROOT])
        autonomous = np.kron(shift, gate)
        launch = np.kron(x, np.eye(q))
        eq(np.linalg.matrix_power(autonomous, 2*hits) @ launch,
           launch @ np.kron(np.eye(h), np.linalg.matrix_power(gate, 2*hits)))
        ledger.append(dict(binary_events=hits, histories=h, minimum_at_return=q*h,
                           minimum_with_away=2*q*h, fits_at_return=q*h <= D,
                           fits_with_away=2*q*h <= D))
    return ledger


def shift(n):
    return np.roll(np.eye(n), 1, axis=0)


def third(seed):
    w = rotation(np.random.default_rng(seed), D, False)
    u = (w*ROOT**np.arange(D)) @ dag(w)
    v = np.diag([1, ROOT])
    f = ROOT**(2*np.outer(np.arange(6), np.arange(6)))/np.sqrt(6)
    base = w @ np.kron(f, np.eye(2))
    eq(u @ base, base @ np.kron(shift(6), v))
    b = base[:, :2]
    # Two descriptions of the same full physical trajectory.
    spectra = {}
    squares = []
    transports = {}
    for name, second_register in [('residue', lambda t: 2*t % 3), ('carry', lambda t: t//2)]:
        labels = [(t % 2, second_register(t)) for t in range(6)]
        r = np.eye(6)[:, [3*a+c for a, c in labels]]
        change = base @ np.kron(dag(r), np.eye(2))
        move = r @ shift(6) @ dag(r)
        eq(dag(change) @ u @ change, np.kron(move, v))
        eq(change[:, :2], b)
        squares.append(move @ move)
        eq(move @ move, np.kron(np.eye(2), shift(3)))
        eq(np.linalg.matrix_power(move, 6), np.eye(6))
        transports[name] = move.argmax(axis=0).tolist()
        op = move.reshape(2, 3, 2, 3).transpose(0, 2, 1, 3).reshape(4, 9)
        initial = np.kron([1, 1], [1, 0, 0])/np.sqrt(2)
        z = (move @ initial).reshape(2, 3)
        weights = np.linalg.eigvalsh(z @ dag(z))
        spectra[name] = dict(operator_rank=int(np.linalg.matrix_rank(op)),
                             output_eigenvalues=[round(abs(float(a)), 7) for a in weights],
                             labels=labels)
        y = b
        for n in range(37):
            ref = change @ np.kron(r[:, [n % 6]], np.linalg.matrix_power(v, n))
            eq(y, ref)
            eq(dag(y) @ y, np.eye(2))
            if n % 6 == 0:
                eq(y, b @ np.linalg.matrix_power(v, n))
            y = u @ y
    eq(*squares)
    # A symmetry of U fixes the step yet changes the proposed protected
    # algebra. In energy coordinates the logical flip pairs even/odd.
    flip = np.kron(np.eye(6), shift(2))
    phase = np.eye(D, dtype=complex)
    phase[1, 1] = -1
    symmetry = w @ phase @ dag(w)
    eq(symmetry @ u, u @ symmetry)
    twist = phase @ flip @ phase
    best = np.trace(twist.reshape(6, 2, 6, 2), axis1=0, axis2=2)/6
    residual = np.linalg.norm(twist-np.kron(np.eye(6), best))**2
    eq(residual, 20/3)
    # Return alone need not keep intermediate histories private.
    biased = np.zeros((D, 2), complex)
    biased[::2, 0] = np.sqrt([.5]+[.1]*5)
    biased[1::2, 1] = 1/np.sqrt(6)
    biased = w @ biased
    eq(dag(biased) @ biased, np.eye(2))
    eq(np.linalg.matrix_power(u, 6) @ biased, biased @ np.linalg.matrix_power(v, 6))
    eq(dag(biased) @ u @ biased @ dag(v), np.diag([.4, 0]))
    assert np.linalg.matrix_rank(np.hstack([np.linalg.matrix_power(u, i) @ biased
                                          for i in range(6)]), tol=1.e-8) == D
    return dict(frames=spectra, moves=transports, verified_ticks=36,
                symmetry_residual_squared='20/3', biased_one_tick=[.4, 0])


def main():
    stats, witnesses = grid()
    trials = [first(witnesses, seed) for seed in SEEDS]
    history = second()
    geo = [third(seed) for seed in SEEDS]
    assert trials[0] == trials[1] and geo[0] == geo[1]
    data = dict(seeds=SEEDS, census=stats, tests=trials[0], history=history, geometry=geo[0])
    report = json.dumps(data, indent=2)+'\n'
    if sys.argv[1:] == ['--record']:
        with OUT.open('x') as f:
            f.write(report)
    elif sys.argv[1:] == ['--verify']:
        assert OUT.read_text() == report
    else:
        raise SystemExit('Use --verify')
    print(stats, trials[0])
    print('Closed survival ledger matched across both orientations.')


if __name__ == '__main__':
    main()
