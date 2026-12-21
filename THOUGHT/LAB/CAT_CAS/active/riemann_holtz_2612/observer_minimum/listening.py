"""Local absorption and decoding without a map, fitting or a source ID.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B listening.py --verify
"""
import argparse
import json
from math import log2
from pathlib import Path
from statistics import median

import numpy as np

from conservation import COINS, fabric

TIMES = (1, 2, 4, 8, 16, 32)
COPIES = (1, 16, 256, 4096)
MODES = ('listen', 'port_zero', 'last', 'best')
CASES = ((3, 'anonymous'), (4, 'anonymous'), (4, 'squares'))


def backwards(links, receiver, steps):
    """Rows of P U (Q U)^(t-1) and P U^t from the same receiver."""
    p, n = links.shape
    coin = COINS[p].T / np.sqrt(9 if p == 3 else 3)
    reach = np.zeros((p, n), dtype=np.int8)
    reach[:, receiver] = 1
    ever = np.zeros(n, bool)
    # First index holds the absorbing rows then the snapshot rows.
    rows = np.zeros((2*p, p, n))
    rows[:, :, receiver] = np.tile(np.eye(p), (2, 1))
    total = np.zeros((p, n))
    best = np.zeros(n)
    previous = 1.
    for t in range(1, steps+1):
        if t > 1:
            rows[:p, :, receiver] = 0
        # Reverse transport, then transpose the junction.
        for j in range(p):
            rows[:, j, :] = np.take(rows[:, j, :], links[j], axis=1)
            reach[j] = reach[j, links[j]]
        reach = np.sign(np.abs(np.sign(COINS[p].T)).astype(np.int8) @ reach)
        ever |= np.any(reach, axis=0)
        ever[receiver] = False
        rows = coin @ rows
        hit = np.einsum('ijk,ijk->jk', rows[:p], rows[:p])
        total += hit
        last = np.einsum('ijk,ijk->k', rows[p:], rows[p:])/p
        assert abs(last.sum()-1) < 1e-9
        assert hit.sum()/p <= previous+1e-9
        previous = hit.sum()/p
        assert total.max() < 1+1e-9 and total.sum() <= p*t+1e-9
        best = np.maximum(best, last)
        yield t, total, last, best, ever


def recovered(q, copies):
    """Probability of a non-erasure, also the information in bits for a fair bit."""
    with np.errstate(divide='ignore'):
        return -np.expm1(copies*np.log1p(-np.clip(q, 0, 1)))


def evaluate(links, receiver):
    p, n = links.shape
    results = []
    for t, total, last, best, ever in backwards(links, receiver, TIMES[-1]):
        if t not in TIMES:
            continue
        measurements = {}
        for key, q in zip(MODES, [total.mean(axis=0), total[0], last, best]):
            q = q.copy()
            q[receiver] = 0.
            assert not np.any(q[~ever] > 1e-15)
            limit = dict(listen=t, port_zero=p*t, last=1, best=t)[key]
            assert q.sum() <= limit+1e-9
            values = []
            for copies in COPIES:
                prob = recovered(q, copies)
                assert prob.sum() <= copies*limit+1e-7
                assert not np.any(abs(prob-.9) < 1e-11)
                values.append([int(np.count_nonzero(prob >= .9)), round(float(prob.sum()), 6)])
            measurements[key] = values
        results.append(dict(t=t, reachable=int(ever.sum()), measurements=measurements))
    return dict(receiver=receiver, rows=results)


def panel(n, p, arm, old):
    samples = []
    if n == 196608 or arm == 'cubic':
        ref = next(r for r in old if (r['n'], r['ports'], r['arm']) == (n, p, arm))
        cases = [(s['seed'], s['source']) for s in ref['samples']]
    else:
        cases = [(252000+100*p+j, None) for j in range(3)]
    for seed, expected in cases:
        rng = np.random.default_rng(seed or 0)
        links = fabric(n, p, arm, rng)
        receiver = expected if arm == 'cubic' else int(rng.integers(n))
        if expected is not None:
            assert receiver == expected
        samples.append(dict(seed=seed, **evaluate(links, receiver)))
    summary = []
    for i, t in enumerate(TIMES):
        rows = [sample['rows'][i] for sample in samples]
        measurements = {}
        for key in MODES:
            measurements[key] = [[median(row['measurements'][key][r][j] for row in rows)
                                  for j in (0, 1)] for r in range(len(COPIES))]
        summary.append(dict(t=t, reachable=median(row['reachable'] for row in rows),
                            measurements=measurements))
    slopes = {}
    for key in MODES:
        slopes[key] = []
        for r in range(len(COPIES)):
            pairs = [row['measurements'][key][r] for row in summary]
            slopes[key].append([[round(log2(b/a), 4) if a and b else None
                                 for a, b in zip(x, y)] for x, y in zip(pairs, pairs[1:])])
    print(n, p, arm, 'reach', [row['reachable'] for row in summary], flush=True)
    for r, copies in enumerate(COPIES):
        print(copies, [row['measurements']['listen'][r][0] for row in summary],
              'total bits', summary[-1]['measurements']['listen'][r][1], flush=True)
    return dict(n=n, ports=p, arm=arm, samples=samples, median=summary, slopes=slopes)


def main():
    assert __debug__
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    old = json.loads(Path(__file__).with_name('conservation.json').read_text())['panels']
    panels = []
    for n in (24576, 196608):
        for p, arm in CASES:
            panels.append(panel(n, p, arm, old))
        if n == 24576:
            for p in (3, 4):
                panels.append(panel(n, p, 'cubic', old))
    data = dict(times=TIMES, copies=COPIES, success=.95,
                entries=['reliable_other_sources', 'sum_information_bits'], panels=panels)
    path = Path(__file__).with_suffix('.json')
    text = json.dumps(data, separators=(',', ':'))+'\n'
    if args.verify:
        assert path.read_text() == text
        print('Listening ledger reproduced')
    else:
        path.write_text(text)


if __name__ == '__main__':
    main()
