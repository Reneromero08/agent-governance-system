"""Direct launches and an observer-only check of the return identity.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B listening_check.py
"""
import json
from pathlib import Path

import numpy as np

from listening import CASES, COINS, TIMES, COPIES, backwards, fabric, recovered


def direct(edges, src, dest, steps):
    """Independent launch from each port, with full removal after a click."""
    p, n = edges.shape
    coin = COINS[p] / np.linalg.norm(COINS[p][:, 0])
    a = np.zeros((p, n, p))
    a[:, src] = np.eye(p)
    channel = np.arange(p)
    cumulative = np.zeros(p)
    snap = a.copy() if n <= 32 else None
    for _ in range(steps):
        a = (a @ coin.T)[:, edges.T, channel]
        cumulative += np.sum(a[:, dest, :]**2, axis=1)
        a[:, dest, :] = 0
        assert np.max(abs((a*a).sum(axis=(1, 2))+cumulative-1)) < 1e-9
        last = None
        if snap is not None:
            snap = (snap @ coin.T)[:, edges.T, channel]
            last = (snap[:, dest, :]**2).sum()/p
        yield cumulative.copy(), last


def small_tests(p, arm):
    rng = np.random.default_rng(258000+p)
    n = 32
    edges = fabric(n, p, arm, rng)
    perm = rng.permutation(n)
    mapped = np.empty_like(edges)
    mapped[:, perm] = perm[edges]
    launches = [list(direct(edges, i, 0, 16)) for i in range(n)]
    relabeled = backwards(mapped, perm[0], 16)
    running_best = np.zeros(n)
    for t, hit, snap, best, reach in backwards(edges, 0, 16):
        _, alt, altsnap, altbest, altreach = next(relabeled)
        expected = np.stack([row[t-1][0] for row in launches]).T
        snapshot = np.array([row[t-1][1] for row in launches])
        running_best = np.maximum(running_best, snapshot)
        assert np.array_equal(reach, altreach[perm])
        for a, b in [(hit, expected), (hit, alt[:, perm]), (snapshot, snap),
                     (snap, altsnap[perm]), (best, running_best), (best, altbest[perm])]:
            assert np.max(abs(a-b)) < 1e-9
        outside = hit.mean(axis=0)[1:].sum()
        escape = sum(1-h.mean() for h, _ in launches[0][:t])
        assert abs(outside-escape) < 1e-9
        for r in COPIES:
            clicks = recovered(hit.mean(axis=0), r)
            # Local records are no click, label 0 or label 1.
            e = np.zeros_like(clicks)
            zero = np.array([1-clicks, clicks, e])
            one = np.array([1-clicks, e, clicks])
            success = np.maximum(zero, one).sum(axis=0)/2
            assert np.max(abs(success-(1+clicks)/2)) < 1e-9
            erased = np.array([[1, 0, 0], [0, .5, .5], [0, .5, .5]])
            null = np.maximum(erased @ zero, erased @ one).sum(axis=0)/2
            assert np.max(abs(null-.5)) < 1e-9
    print('all ports, all origins, relabeling and label erasure passed', p, arm)


def return_only(panel):
    """No scan of possible origins. Launch only at the listener and test for return."""
    n, p = panel['n'], panel['ports']
    for case in panel['samples']:
        rng = np.random.default_rng(case['seed'] or 0)
        links = fabric(n, p, panel['arm'], rng)
        site = case['receiver']
        observations = list(direct(links, site, site, TIMES[-1]))
        escape = np.array([1-q.mean() for q, _ in observations])
        assert np.all(np.diff(escape) <= 1e-12)
        for row in case['rows']:
            # The ledger rounds aggregate information to six decimals.
            measured = row['measurements']['listen'][0][1]
            assert abs(measured-escape[:row['t']].sum()) < 5.01e-7
    print('return-only predictions passed', n, p, panel['arm'], flush=True)


def main():
    assert __debug__
    for p, arm in CASES:
        small_tests(p, arm)
    for hops in (1, 2):
        q = 1/(4*3**(hops-1))
        s = (1+recovered(q, 16))/2
        print(hops, 'hops, success', s)
        assert (s >= .95) == (hops == 1)
    data = json.loads(Path(__file__).with_name('listening.json').read_text())
    for panel in data['panels']:
        return_only(panel)


if __name__ == '__main__':
    main()
