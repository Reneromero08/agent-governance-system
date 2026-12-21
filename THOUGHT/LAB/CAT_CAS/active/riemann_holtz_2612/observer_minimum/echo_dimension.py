"""Blind spectral slopes from monitored local return times.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B echo_dimension.py --verify
"""
import argparse
import json
from math import comb
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from conservation import COINS, fabric

LIMIT = 512
TIMES = np.array([8, 16, 32, 64, 128, 256])
REPEATS, SHOTS = 64, 1_000_000


def check(a, b):
    err = float(np.max(np.abs(a-b)))
    assert err < 1e-9, err
    return err


def control(sides):
    """Geometry is supplied here only for labeled calibration and slab checks."""
    d = len(sides)
    w = 2*d
    i = np.arange(w*int(np.prod(sides)), dtype=np.int32)
    cell, port = i//w, i%w
    stride = np.cumprod([1]+list(sides[:-1]))[port%d]
    base = np.array(sides)[port%d]
    coord = (cell//stride)%base
    step = ((coord+np.where(port < d, 1, -1))%base-coord)*stride
    opposite = (port+d)%w
    links = np.array([i ^ 1, cell*w+(port+np.where(port%2, 1, -1))%w,
                      (cell+step)*w+opposite, cell*w+opposite], dtype=np.int32)
    for k, row in enumerate(links):
        assert np.array_equal(row[row], i) and not np.any(links[:k] == row)
    return links


def diffusion(links, source, limit=LIMIT):
    """Two independent ensembles. Check only the first one for arrival each tick."""
    p, n = links.shape
    # Column 0 is killed at the listener. Column 1 evolves without measurements.
    walk = csr_matrix((np.full(n*p, .5/p), links.T.ravel(),
                       np.arange(0, n*p+1, p, dtype=np.int32)), shape=(n, n))
    x = np.zeros((n, 2))
    x[source] = 1
    returns = np.zeros((limit+1, 2))
    returns[0, 1] = 1
    for t in range(1, limit+1):
        x = .5*x+walk @ x
        returns[t] = x[source]
        x[source, 0] = 0
    check(returns[:, 0].sum()+x[:, 0].sum(), 1)
    check(x[:, 1].sum(), 1)
    return returns.T


def blind(first, launches):
    """Only the first-return counts, including zeros for unobserved bins."""
    f = np.atleast_2d(first)/launches
    u = np.zeros_like(f)
    u[:, 0] = 1
    for t in range(1, u.shape[1]):
        u[:, t] = np.einsum('ij,ij->i', f[:, 1:t+1], u[:, t-1::-1])
    assert (u > 0).all()
    slopes = -2*np.log2(u[:, 2*TIMES]/u[:, TIMES])
    return u, slopes


def passes(slopes, target):
    return np.all(np.abs(slopes[:, -3:]-target) <= .25, axis=1)


def echoes(links, source, steps):
    """Port-resolved coherent first returns vs undisturbed amplitudes."""
    p, n = links.shape
    c = COINS[p]/np.linalg.norm(COINS[p][:, 0])
    a = np.zeros((2*p, p, n))
    a[:, :, source] = np.tile(np.eye(p), (2, 1))
    first = np.zeros((steps+1, p, p))
    free = first.copy()
    free[0] = np.eye(p)
    for t in range(1, steps+1):
        a = c @ a
        for j in range(p):
            a[:, j, :] = np.take(a[:, j, :], links[j], axis=1)
        first[t] = a[:p, :, source].T
        free[t] = a[p:, :, source].T
        a[:p, :, source] = 0
    return first, free


def quantum(links, source, expected):
    p = len(links)
    f, u = echoes(links, source, 32)
    reconstructed = np.zeros_like(u)
    reconstructed[0] = np.eye(p)
    wrong = np.zeros(len(u))
    wrong[0] = 1
    fp = np.sum(f*f, axis=(1, 2))/p
    obs = np.sum(u*u, axis=(1, 2))/p
    for t in range(1, len(u)):
        reconstructed[t] = sum(reconstructed[t-j] @ f[j] for j in range(1, t+1))
        wrong[t] = fp[1:t+1] @ wrong[t-1::-1]
    check(reconstructed, u)
    result = dict(first=np.round(fp, 12).tolist(), unrestricted=np.round(obs, 12).tolist(),
                  scalar_error=round(float(np.max(abs(obs-wrong))), 12))
    if p == 3:
        # Equal superposition at the caller. The echo includes the relative sign.
        moments = reconstructed.sum(axis=(1, 2))/p
        return_law = np.array([sum(comb(2*t, t+j)*moments[abs(j)]
                                   for j in range(-t, t+1))/4**t for t in range(33)])
        check(return_law, expected[:33])
        result['signed_echo'] = np.round(moments, 12).tolist()
        result['inferred_lazy_return'] = np.round(return_law, 12).tolist()
    return result


def score(links, source, rng, target=None, validate=False):
    f, truth = diffusion(links, source)
    u, slopes = blind(f, 1)
    check(u[0], truth)
    counts = rng.multinomial(SHOTS, np.r_[f, 1-f.sum()], size=REPEATS)
    samples, estimates = blind(counts[:, :-1], SHOTS)
    result = dict(first=[float('%.12g'%x) for x in f],
                  unrestricted=[float('%.12g'%x) for x in u[0]],
                  censored=round(float(1-f.sum()), 10),
                  slopes=slopes[0].round(6).tolist(), three=bool(passes(slopes, 3)[0]),
                  sample_slopes=estimates.round(5).tolist(),
                  sample_three=int(passes(estimates, 3).sum()))
    if target:
        result.update(target=target, match=bool(passes(slopes, target)[0]),
                      sample_match=int(passes(estimates, target).sum()))
    if validate:
        result['coherent'] = quantum(links, source, truth)
    return result


def main():
    assert __debug__
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    old = json.loads(Path(__file__).with_name('listening.json').read_text())
    rng = np.random.default_rng(282010)
    cases = []
    for panel in old['panels']:
        n, p, arm = panel['n'], panel['ports'], panel['arm']
        if n != 196608:
            continue
        for j, case in enumerate(panel['samples']):
            links = fabric(n, p, arm, np.random.default_rng(case['seed']))
            result = score(links, case['receiver'], rng, validate=(j == 0))
            result.update(arm=arm, ports=p, n=n, source=case['receiver'], seed=case['seed'])
            print(arm, p, j, result['slopes'], result['sample_three'],
                  result.get('coherent', {}).get('scalar_error'), flush=True)
            cases.append(result)
    for d, side in [(2, 32), (3, 24), (4, 16)]:
        links = control((side,)*d)
        result = score(links, 0, rng, target=d)
        result.update(arm='control', n=links.shape[1], ports=4, source=0, side=side)
        print('control', d, result['slopes'], result['sample_match'], result['sample_three'],
              flush=True)
        cases.append(result)
    text = json.dumps(dict(times=TIMES.tolist(), launches=SHOTS, repetitions=REPEATS,
                           cases=cases), separators=(',', ':'))+'\n'
    out = Path(__file__).with_suffix('.json')
    if args.verify:
        assert out.read_text() == text
        print('Echo ledger reproduced')
    else:
        out.write_text(text)


if __name__ == '__main__':
    main()
