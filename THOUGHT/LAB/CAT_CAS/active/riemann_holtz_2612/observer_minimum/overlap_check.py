"""Endpoint, frame, cost and visibility audit independent of fit scores.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B overlap_check.py
"""
import json
from math import comb, log2
import sys

import numpy as np
from overlap import BASE, experiments, make, trial, verify_oracle, anchor
from route import calibration
from route_check import balls


def charge(p, sizes, extended):
    # Counts by length, independent of comparison replay.
    n = [1]+[p*(p-1)**i for i in range(4)]
    hops, reads, catalog, checks = 4, 0, 0, 0
    for depth, count in enumerate([1, p, sizes[2]-1-p] if extended else [1]):
        N = sum(n[:4])
        S = sum((depth+k)*n[k] for k in range(4))
        hops += count*2*N*S
        reads += count*comb(N, 2)
        catalog += count*(N-int(depth == 0))
        checks += count*sum((k+depth)*(comb(n[k], 2)+n[k]*sum(n[:k])) for k in range(4))
    if extended:
        q = comb(p, 2)*(p-1)**6
        hops += 16*q+2*sum(k*x for k, x in enumerate(n))
        catalog += sum(n[1:])
        reads += q
        checks += 4*q
    return dict(hops=hops, ingress=hops//2, catalog=catalog, readings=reads, port_checks=checks)


def audit(e, o, key, order, row, rng):
    p = len(e)
    perm = rng.permutation(e.shape[1])
    new = np.empty_like(e)
    new[:, perm] = perm[e]
    shuffled = np.empty_like(order)
    shuffled[perm] = order
    sim = make(new, perm[o], shuffled)
    replay = trial(sim)
    verify_oracle(sim)
    for k, v in replay.items():
        assert json.loads(json.dumps(v)) == row[k]
    # A withheld validator can see the physical station labels.
    root = anchor(e, o)
    v = balls(e, root)
    assert row['local_classes'] == v[3]
    recovered = 'pairs' in row
    cost = charge(p, v, recovered)
    for name, value in cost.items():
        assert row['bill'][name] == value
    exact = 0
    if recovered:
        # In the recoloring control only, restore original link ordering
        # in this validator to identify physical directions.
        true = calibration(3) if key == 'recolored' else e
        def directions(x):
            here = e[order[x], x]
            return [int(np.flatnonzero(true[:, x] == y)[0]) for y in here]
        home = directions(root)
        _, words, _, _, _ = sim.reports[0]
        for index, mapping in row['learned']:
            x = root
            for port in words[index]:
                x = e[order[x, port], x]
            observed = directions(x)
            assert [observed[j] for j in mapping] == home
            exact += 1
        assert exact == v[3]
    sim.recover()
    disabled = make(e, o, order)
    disabled.ask(disabled=True)
    assert not disabled.reports[0][-1].any()
    disabled.recover()
    late = [round(log2(v[2*r]/v[r]), 8) for r in (8, 16)]
    return dict(name=key, labels=row['labels'], frames_verified=exact,
                volumes=v, late=late, volume_match=recovered and row['volumes'] == v[:7],
                cubic=all(abs(x-3) <= .25 for x in late),
                disabled_hops=disabled.bill['hops'])


def main():
    assert __debug__
    rows = json.loads((BASE/'overlap.json').read_text())
    rng = np.random.default_rng(282134)
    checks = []
    for (key, e, o, mode, order), row in zip(experiments(), rows, strict=True):
        assert (key, mode) == (row['name'], row['labels'])
        result = audit(e, o, key, order, row, rng)
        if mode == 'local':
            assert checks[-1]['volumes'] == result['volumes']
            assert rows[len(checks)-1]['ranks'] == row['ranks']
            print(key, result['frames_verified'], result['volume_match'], result['late'],
                  result['cubic'], flush=True)
        checks.append(result)
    assert len(checks) == 46
    out = BASE/'overlap_audit.json'
    encoded = json.dumps(checks, separators=(',', ':'))+'\n'
    if '--write' in sys.argv:
        out.write_text(encoded)
    else:
        assert out.read_text() == encoded
    print('Checked frames', sum(r['frames_verified'] for r in checks))
    print('All replays, disabled sensors, travel bills and endpoint checks passed')


if __name__ == '__main__':
    main()
