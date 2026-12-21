"""Independent path counts, path intersections, phase loss and a reference qubit.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B conservation_check.py
"""
from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np
from conservation import COINS, fabric, run


def literal(links, source=0):
    """Enumerate each history separately, even after destructive interference."""
    p, n = links.shape
    coin = COINS[p]
    scale = 9 if p == 3 else 3
    rows = run(links, source, 8)
    paths = [(0, source, 1)]
    seen = set()
    for t, row in enumerate(rows):
        station, port, amp, classical = (Counter() for _ in range(4))
        for a, i, x in paths:
            station[i] += 1
            port[a, i] += 1
            amp[a, i] += x
            classical[i] += x*x
        seen.update(station)
        w = Counter()
        for (_, i), x in amp.items():
            w[i] += x*x
        assert row[:4] == [len(seen), sum(x > 0 for x in w.values()),
                           sum(x for x in station.values() if x > 1),
                           sum(x for x in port.values() if x > 1)]
        norm = scale**t
        assert sum(w.values()) == sum(classical.values()) == norm
        assert row[6] == sum(100*x >= norm for x in w.values())
        actual = [norm**2/sum(x*x for x in dist.values()) for dist in (w, classical)]
        actual.extend([max(w.values())/norm,
                       sum(abs(w[i]-classical[i]) for i in range(n))/(2*norm)])
        np.testing.assert_allclose(actual, row[4:6]+row[7:], atol=1e-8, rtol=0)
        if t < 8:
            paths = [(b, int(links[b, i]), int(coin[b, a])*x)
                     for a, i, x in paths for b in range(p) if coin[b, a]]


def reference(links, rng):
    """Build the full linear map on the port space, then carry complex labels."""
    p, n = links.shape
    size = p*n
    unit = np.zeros((size, size))
    local = COINS[p]/np.sqrt(9 if p == 3 else 3)
    for a, i in product(range(p), range(n)):
        for b in range(p):
            unit[b*n+links[b, i], a*n+i] = local[b, a]
    close = dict(rtol=0, atol=1e-12)
    u = np.linalg.matrix_power(unit, 8)
    np.testing.assert_allclose(u.T @ u, np.eye(size), **close)
    # All ports populated, carrying complex amplitudes on label and reference.
    initial = rng.normal(size=(size, 4))+1j*rng.normal(size=(size, 4))
    initial /= np.linalg.norm(initial)
    np.testing.assert_allclose(u.T @ (u @ initial), initial, **close)
    bell = np.array([1, 0, 0, 1j])/np.sqrt(2)
    x = np.zeros_like(initial)
    x[0] = bell
    out = u @ x
    np.testing.assert_allclose(out.T @ out.conj(), np.outer(bell, bell.conj()), **close)
    np.testing.assert_allclose(u.T @ out, x, **close)
    # Throw away the phase between distinct channels after one step.
    psi = unit[:, 0]
    density = np.diag(psi**2)
    rest = np.linalg.matrix_power(unit, 7)
    recovered = u.T @ rest @ density @ rest.T @ u
    np.testing.assert_allclose(np.trace(recovered), 1, **close)
    np.testing.assert_allclose(recovered[0, 0], 11/27 if p == 3 else 1/3, **close)


def reduced_words(squares):
    """Words in four involutions, with optional commuting pairs (0,1), (2,3)."""
    paths = [(0, (), 1)]
    visited = {()}
    for t in range(1, 11):
        new = []
        for last, word, sign in paths:
            for letter in range(4):
                if last == letter:
                    continue
                factor = letter//2 if squares else letter
                symbol = 1 << (letter%2) if squares else 1
                end = word
                if word and word[-1][0] == factor:
                    symbol ^= word[-1][1]
                    end = word[:-1]
                if symbol:
                    end = end+((factor, symbol),)
                new.append((letter, end, sign*int(COINS[4][letter, last])))
        paths = new
        visited.update(w for _, w, _ in paths)
        bins, amplitudes = Counter(), Counter()
        for last, word, sign in paths:
            bins[last, word] += 1
            amplitudes[last, word] += sign
        assert sum(v*v for v in amplitudes.values()) == len(paths) == 3**t
        if squares:
            assert len({w for (_, w), v in amplitudes.items() if v}) >= 3*2**(t-1)
            assert sum(v == 1 for v in bins.values()) <= 23**(t//3)*3**(t%3)
            if t == 3:
                assert any(bins[k] == 2 and v == 0 for k, v in amplitudes.items())
                assert any(bins[k] == 2 and abs(v) == 2 for k, v in amplitudes.items())
        else:
            assert len(visited) == (3**(t+1)-1)//2 and len(bins) == len(paths)
    print('forced squares' if squares else 'free contacts', len(visited), 'stations at 10')


def main():
    assert __debug__
    for p, arm in [(3, 'anonymous'), (4, 'anonymous'), (4, 'squares')]:
        rng = np.random.default_rng(231800+p)
        links = fabric(32, p, arm, rng)
        literal(links)
        reference(links, rng)
    for squares in (False, True):
        reduced_words(squares)
    data = json.loads(Path(__file__).with_name('conservation.json').read_text())
    samples = [s for panel in data['panels'] for s in panel['samples']]
    assert len(samples) == 39
    assert all(0 <= r[6] <= 100 for s in samples for r in s['rows'])
    print('Explicit histories, reference, phase control and observer budget passed')


if __name__ == '__main__':
    main()
