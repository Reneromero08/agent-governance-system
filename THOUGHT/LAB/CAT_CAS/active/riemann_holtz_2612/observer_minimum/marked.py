"""What one remembered site adds to a return record.

FRAME: calibration
CARRIER: software_orbit
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B marked.py --verify
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order
from conservation import fabric
from echo_dimension import control
from echo_check import rooted_pair

TIMES = [32, 64, 128, 256, 512]
SHOTS = 10**6
BASE = Path(__file__).parent


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=2e-10, atol=1e-23)


def decode(q, order=3):
    q = np.array(q, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        d = 2/(order-1)*np.log2(q[..., :-1]/q[..., 1:])
    return d


def pass_count(d, target):
    return int(np.sum(np.all(np.abs(d[..., -3:]-target) <= .25, axis=-1)))


def graphs():
    old = json.loads((BASE/'echo_dimension.json').read_text())
    for i, row in enumerate(old['cases']):
        if row['arm'] == 'control':
            d = row['target']
            yield f'cal-{d}', control((row['side'],)*d), 0, d
        else:
            p, arm, seed = row['ports'], row['arm'], row['seed']
            yield (f'{arm}-{p}-{i%3+1}', fabric(row['n'], p, arm,
                   np.random.default_rng(seed)), row['source'], None)
    for j, (arm, p) in enumerate([('anonymous', 3), ('anonymous', 4), ('squares', 4)]):
        yield (f'{arm}-{p}-fresh', fabric(196608, p, arm,
               np.random.default_rng(282111+j)), 0, None)


def measure(p, multiplicity, reach):
    close(p.sum(), 1.)
    site = p/multiplicity
    q2 = float(p @ site)
    q3 = float(p @ (site*site))
    remote = q3-p[0]**3
    assert 0 < remote <= q3 <= q2
    return dict(home=float(p[0]), q2=q2, q3=q3, remote2=float(q2-p[0]**2),
                remote3=float(remote), reach=int(reach),
                trials95=math.ceil(math.log(.05)/math.log1p(-remote)))


def panel(edges, origin):
    degree, n = edges.shape
    walk = csr_matrix((np.full(n*degree, .5/degree), edges.T.ravel(),
                      np.arange(0, n*degree+1, degree)), shape=(n, n))
    order, parent = breadth_first_order(walk, origin)
    distance = np.full(n, n)
    distance[origin] = 0
    for i in order[1:]:
        distance[i] = distance[parent[i]]+1
    x = np.zeros(n)
    x[origin] = 1
    rows = []
    for t in range(1, 1025):
        x = .5*x+walk @ x
        if t in TIMES:
            a = x.copy()
            a[[0, origin]] = x[[origin, 0]]
            rows.append(measure(a, 1, (distance <= t).sum()))
        if t//2 in TIMES and t % 2 == 0:
            row = rows[TIMES.index(t//2)]
            row['direct'] = float(x[origin])
            close(row['q2'], row['direct'])
    return rows


def shell(b, r):
    return 1 if not r else b**r.bit_length()


def tree(b, limit=4096):
    sizes = np.array([shell(b, i) for i in range(limit+1)])
    r = np.arange(limit+1)
    down = r/(4*(r+1))
    up = .5-down
    x = np.zeros(limit+1)
    x[0] = 1.
    rows = []
    for t in range(1, limit+1):
        y = .5*x
        y[1:] += up[:-1]*x[:-1]
        y[:-1] += down[1:]*x[1:]
        x = y
        if t in TIMES+[1024, 2048, 4096]:
            row = measure(x, sizes, sizes[:t+1].sum())
            row['direct'] = float((x/(r+1)) @ (x/(r+1)))
            rows.append(row)
    return rows


def survey(name, rows, rng, target=None):
    # Three binary outcomes: placement home, first and second replies.
    counts = []
    for row in rows[:5]:
        h, a, c = row['home'], row['remote2'], row['remote3']
        bins = np.array([1-h-2*a+c, a-c, a-c, c,
                         h*(1-h)**2, h*h*(1-h), h*h*(1-h), h**3])
        assert bins.min() >= 0
        close(bins.sum(), 1.)
        close(bins[3]+bins[7], row['q3'])
        close(bins[[2, 3, 6, 7]].sum(), row['q2'])
        # Put largest cell last so the complement never swamps a rare event.
        counts.append(np.roll(rng.multinomial(SHOTS, np.roll(bins, -1),
                                              size=64), 1, axis=1))
    counts = np.stack(counts, axis=1)
    double = counts[:, :, 3]+counts[:, :, 7]
    point = decode([r['q3'] for r in rows])
    single = decode([r['q2'] for r in rows], 2)
    sample = decode(double)
    out = dict(name=name, rows=rows, slopes=point.tolist(), one=single.tolist(),
               three=pass_count(point[:4], 3), sampled_three=pass_count(sample, 3),
               resolved=int(np.sum(np.all(double[:, 1:] > 0, axis=1))),
               counts=counts.tolist())
    if target:
        out.update(target=target, match=pass_count(point[:4], target),
                   sampled_match=pass_count(sample, target))
    if len(rows) > 5:
        out['fourfold'] = ((point[1:]+point[:-1])/2).tolist()
    print(name, np.round(point, 3), out['resolved'], out['sampled_three'],
          rows[4]['trials95'], flush=True)
    return out


def main():
    assert __debug__
    rng = np.random.default_rng(282110)
    results = [survey(name, panel(e, o), rng, d) for name, e, o, d in graphs()]
    for d in range(1, 5):
        results.append(survey(f'tree-{d}', tree(2**(d-1)), rng, d))
    out = BASE/'marked.json'
    data = json.dumps(dict(times=TIMES, shots=SHOTS, cases=results),
                      separators=(',', ':'))+'\n'
    if '--verify' in sys.argv:
        assert out.read_text() == data
        print('All records reproduced')
    else:
        out.write_text(data)


if __name__ == '__main__':
    main()
