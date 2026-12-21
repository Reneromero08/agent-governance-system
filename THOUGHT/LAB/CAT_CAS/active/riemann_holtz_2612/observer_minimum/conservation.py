"""Number conserving, reversible propagation on anonymous contacts.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B conservation.py --verify
"""
import argparse
import json
from math import log2
from pathlib import Path
from statistics import median

import numpy as np

from causal import cubic, draw

SIZES = (3072, 24576, 196608)
COINS = {
    3: 2*np.ones((3, 3), dtype=np.int64)-3*np.eye(3, dtype=np.int64),
    4: np.array([[0, 1, 1, 1], [1, 0, 1, -1],
                 [1, -1, 0, 1], [1, 1, -1, 0]], dtype=np.int64)
}
FIELDS = ('visited', 'occupied', 'paths_sharing_site', 'paths_sharing_port',
          'effective', 'dephased', 'above_one_percent', 'max_probability', 'tv')


def fabric(n, p, arm, rng):
    if arm == 'cubic':
        links = cubic(16)
        assert links.shape[1] == n
        if p == 4:
            idx = np.arange(n)
            links = np.vstack([links, 6*(idx//6)+(idx+3)%6])
        return links
    if arm == 'anonymous':
        links = draw(n, rng)
        if p == 3:
            return links
        while True:
            a, b = rng.permutation(n).reshape(-1, 2).T
            q = np.empty(n, np.int32)
            q[a], q[b] = b, a
            if not np.any(links == q):
                return np.vstack([links, q])
    assert p == 4 and arm == 'squares'
    links = np.empty((4, n), np.int32)
    for j in (0, 2):
        while True:
            blocks = rng.permutation(n).reshape(-1, 4)
            links[j, blocks] = blocks[:, [1, 0, 3, 2]]
            links[j+1, blocks] = blocks[:, [3, 2, 1, 0]]
            if all(not np.any(links[:j] == r) for r in links[j:j+2]):
                break
        assert np.array_equal(links[j][links[j+1]], links[j+1][links[j]])
    return links


def exchange(x, links):
    return np.take_along_axis(x, links, axis=1)


def measures(amp, prob, paths, seen, scale, t):
    # All integers through 9**16. Convert only after the exact checks.
    w = (amp*amp).sum(axis=0)
    q = prob.sum(axis=0)
    counts = paths.sum(axis=0)
    assert w.sum() == q.sum() == scale and counts.sum() == 3**t
    assert np.all((q > 0) == (counts > 0)) and np.all(w[q == 0] == 0)
    seen |= counts > 0
    a, b = w/scale, q/scale
    return [int(seen.sum()), int(np.count_nonzero(w)),
            int(3**t - np.count_nonzero(counts == 1)),
            int(3**t - np.count_nonzero(paths == 1)),
            round(float(1/(a @ a)), 8), round(float(1/(b @ b)), 8),
            int(np.count_nonzero(100*w >= scale)), round(float(a.max()), 12),
            round(float(abs(a-b).sum()/2), 12)]


def run(links, source, steps=16):
    p, n = links.shape
    assert steps <= 16
    for i, r in enumerate(links):
        assert np.array_equal(r[r], np.arange(n)) and np.all(r != np.arange(n))
        assert not np.any(links[:i] == r)
    coin = COINS[p]
    norm = 9 if p == 3 else 3
    assert np.array_equal(coin.T @ coin, norm*np.eye(p, dtype=np.int64))
    amp = np.zeros((p, n), np.int64)
    amp[0, source] = 1
    initial = amp.copy()
    paths, prob = initial.copy(), initial.copy()
    seen = np.zeros(n, bool)
    rows = [measures(amp, prob, paths, seen, 1, 0)]
    for t in range(1, steps+1):
        y = coin @ amp
        assert np.array_equal((y*y).sum(axis=0), norm*(amp*amp).sum(axis=0))
        amp = exchange(y, links)
        paths = exchange(abs(np.sign(coin)) @ paths, links)
        prob = exchange((coin*coin) @ prob, links)
        rows.append(measures(amp, prob, paths, seen, norm**t, t))
    for _ in range(steps):
        y = coin.T @ exchange(amp, links)
        assert not (y % norm).any()
        amp = y//norm
    assert np.array_equal(amp, initial)
    return rows


def summary(samples):
    med = [[median(values) for values in zip(*(s['rows'][t] for s in samples))]
           for t in range(17)]
    exps = {FIELDS[j]: [round(log2(med[t*2][j]/med[t][j]), 5) for t in (1, 2, 4, 8)]
            for j in (0, 4, 5)}
    return dict(median=med, slopes=exps)


def panel(n, p, arm):
    samples = []
    for j in range(6 if arm == 'cubic' else 3):
        seed = 229000+n+100*p+j
        rng = np.random.default_rng(seed)
        links = fabric(n, p, arm, rng)
        source = 6*(8*16**2+8*16+8)+j if arm == 'cubic' else int(rng.integers(n))
        rows = run(links, source)
        samples.append(dict(seed=seed if arm != 'cubic' else None, source=source, rows=rows))
        if j == 0:
            perm = rng.permutation(n)
            other = np.empty_like(links)
            other[:, perm] = perm[links]
            for actual, expected in zip(run(other, perm[source]), rows):
                assert actual[:4] == expected[:4] and actual[6] == expected[6]
                np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)
    result = summary(samples)
    print(n, p, arm, result['median'][-1], result['slopes']['visited'], flush=True)
    return dict(n=n, ports=p, arm=arm, samples=samples, **result)


def main():
    assert __debug__
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    cases = []
    for n in SIZES:
        for p in (3, 4):
            cases.append(panel(n, p, 'anonymous'))
            if p == 4:
                cases.append(panel(n, p, 'squares'))
            if n == SIZES[1]:
                cases.append(panel(n, p, 'cubic'))
    text = json.dumps(dict(fields=FIELDS, panels=cases), separators=(',', ':'))+'\n'
    out = Path(__file__).with_suffix('.json')
    if args.verify:
        assert out.read_text() == text
        print('Conservation ledger reproduced')
    else:
        out.write_text(text)


if __name__ == '__main__':
    main()
