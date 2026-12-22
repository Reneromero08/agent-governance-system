"""Post hoc explanation on sealed paths only. No planner or new trials.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_bearing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, test informational necessity between discoveries in anonymous image processing
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
from itertools import product
from verify_bearing import ROOT, load, decode
from collections import Counter
import json
import numpy as np


def components(g, s):
    parts = [{i} for i in range(5)]
    for e, (a, b) in enumerate(g):
        if s >> e & 1:
            joint = parts[a] | parts[b]
            for j in joint:
                parts[j] = joint
    return parts


def explain(row, recorded):
    g = row['graph']
    w = np.array(list(product(range(6), repeat=5)))
    n, m = len(w), len(g)
    full = (1 << m)-1
    idx = np.arange(n)
    # A connected component is resolved exactly when three programs occur.
    known = np.zeros((1 << m, n, 5), dtype=bool)
    touched = np.zeros((1 << m, 5), dtype=bool)
    for s in range(1 << m):
        for j, members in enumerate(components(g, s)):
            labels = np.sort(w[:, sorted(members)], axis=1)
            known[s, :, j] = (np.diff(labels, axis=1) != 0).sum(axis=1) >= 2
            touched[s, j] = len(members) > 1
    entails = np.array([[~(known[:, :, b] & ~known[:, :, a]).any(axis=0)
                         for b in range(5)] for a in range(5)])
    out = {}
    for name in ('live', 'fixed', 'immediate'):
        s = np.zeros(n, dtype=int)
        birth = np.zeros_like(w)
        depth = np.zeros_like(w)
        opportunities = set()
        score = []
        fresh = first = 0
        for t, actions in enumerate(decode(row['paths'][name], 'u1', m).T):
            old = s.copy()
            s |= np.where(actions == 255, 0, 1 << actions.astype(int))
            now = known[s, idx]
            score.append(int(now.sum()))
            for e, (i, j) in enumerate(g):
                for a, b in ((i, j), (j, i)):
                    keep = ((actions == e) & known[old, idx, a] & ~touched[old, b]
                            & (w[:, a] != w[:, b]) & entails[a, b] & now[:, b]
                            & ~known[full ^ (1 << e), :, b]
                            & ~known[full ^ birth[:, a], idx, b])
                    depth[keep, b] = 1+depth[keep, a]
                    if name == 'live':
                        prior = known[old, idx]
                        fresh += int((keep & ~(prior & (w == w[:, b, None])).any(axis=1)).sum())
                    opportunities.update((int(k), t, b) for k in np.flatnonzero(keep))
            if name == 'live':
                for i, start, *_ in decode(recorded['witnesses'], '<u2', 8).tolist():
                    if start == t:
                        first += int(not known[old[i], i].any())
            birth = np.where(now & ~known[old, idx], (s ^ old)[:, None], birth)
        assert sum(score) == recorded['arms'][name]['value']
        if name == 'live':
            links = decode(recorded['witnesses'], '<u2', 8).tolist()
            assert opportunities == {(l[0], l[4], l[6]) for l in links}
        out[name] = Counter(dict(enumerate(score)), links=len(opportunities),
                            worlds=int((depth.max(axis=1)>0).sum()), two=int((depth.max(axis=1)>1).sum()))
        if name == 'live':
            print('live', g, 'first batch', first, 'fresh program', fresh)
    return out


if __name__ == '__main__':
    assert __debug__
    ledger = json.loads((ROOT/'bearing_ledger.json').read_bytes())
    c = np.array(ledger['signatures'])
    assert (np.diag(c) == 0).all() and np.array_equal(c, c.T)
    assert len({0, *c[np.triu_indices(6, 1)]}) == 16
    for k, panel in load().items():
        counts = [explain(row, layout) for row, layout in zip(panel, ledger[k]['layouts'], strict=True)]
        for name in counts[0]:
            print(k, name, dict(sum((r[name] for r in counts), Counter())))
