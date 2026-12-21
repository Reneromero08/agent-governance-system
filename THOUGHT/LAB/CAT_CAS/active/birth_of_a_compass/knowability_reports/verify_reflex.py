"""Independently rebuild parity, interval refinement, deletion links and decoded worker IDs.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_reflex.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recursive falsification and reuse with online Eigen updates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from itertools import combinations
from random import Random
from collections import Counter
from time import process_time
import json

from audit_reflex import ROOT, CAP, GATE, open_record, digest, KIND, BASE
from protocol_service import inverse, maps, rings
from protocol_language import execute


def read(name):
    return json.loads((ROOT/name).read_bytes())


def physical(kind, seed, slot):
    rng = Random(seed)
    x, y = (rings(rng, 30, 3), rings(rng, 30, 3)) if kind == 'training' else maps(kind, rng)
    n = len(x)
    act = dict(X=x, Y=y, x=inverse(x), y=inverse(y))
    lamp = []
    for i in range(n):
        j = i
        for t in range(1, n+1):
            for a in execute(slot, 'X', 'Y'):
                j = act[a][j]
            if j == i:
                break
        assert j == i
        lamp.append(t % 2)

    def col(w):
        out = lamp
        for a in reversed(w):
            out = [out[i] for i in act[a]]
        return ''.join(map(str, out))

    labels, dist = lamp, {}
    for depth in range(n):
        for i, j in combinations(range(n), 2):
            if labels[i] != labels[j]:
                dist.setdefault((i, j), depth)
        rows = [(labels[i], labels[x[i]], labels[y[i]]) for i in range(n)]
        if len(set(rows)) == len(set(labels)):
            break
        labels = [rows.index(r) for r in rows]
    return col, dist, n


def audit_history(history, col, n):
    assert [r['word'] for r in history[:3]] == ['', 'X', 'Y']
    assert 3 <= len(history) <= 11
    tags = [0]*n
    operands = set('XY')
    for k, row in enumerate(history):
        w = row['word']
        assert len(w) <= 16 and col(w) == row['column']
        if k >= 3:
            assert len(row['parents']) == 2 and ''.join(row['parents']) == w
            assert set(row['parents']) <= operands
        first, before, split = [], 0, 0
        if k:
            for i, j in combinations(range(n), 2):
                if tags[i] == tags[j]:
                    before += 1
                    if row['column'][i] != row['column'][j]:
                        split += 1
                        if not first:
                            first = [i, j]
        assert first == row['witness'] and row['gain'] == split/max(1, before)
        if split or row['repurchase']:
            operands.add(w)
        tags = [2*a+int(b) for a, b in zip(tags, row['column'])]
    return tags


def links(ep, col, dist, n):
    cert, live = ep['cert'], ep['rows']['live']['out']['history']
    missing, depths, edges = {}, {}, []
    for k, r in enumerate(live[3:], 3):
        if not r['witness']:
            continue
        w = r['word']
        d = dist[tuple(r['witness'])]
        assert cert['shortest'][w] == d
        if d == len(w):
            depths[w] = 1
        if k+1 < len(live):
            for mode in ('token', 'update'):
                fork = cert['forks'][w][mode]['out']['history']
                assert fork[:k+1] == live[:k+1]
                if mode == 'token':
                    for step in fork[k+1:]:
                        assert w not in step['parents']
                        if step['word'] == w:
                            assert step['repurchase']
                            break
                missing[w, mode] = audit_history(fork, col, n)
    for r in live[3:]:
        if not r['witness']:
            continue
        w = r['word']
        for t in live[3:]:
            if w not in t['parents'] or not t['witness']:
                continue
            v = t['word']
            i, j = t['witness']
            a, b = [missing[w, mode][i] == missing[w, mode][j] for mode in ('token', 'update')]
            strict = w in depths and v in depths and a
            edges.append([w, v, a, b, strict])
            if strict:
                depths[v] = max(depths[v], depths[w]+1)
    assert edges == cert['links'] and depths == cert['depths']
    assert cert['depth'] == max(depths.values(), default=0)
    assert cert['weight'] == any(t[-1] and t[-2] for t in edges)


def verify():
    assert __debug__
    start = process_time()
    cfg = read(CAP.name)
    slot = open_record((ROOT/'protocol_language.holo').read_bytes(),
                       cfg['packet022'], 'compass.protocol-language.v1')['slot']
    report, pairs = read('reflex_capability.result.json'), read('reflex_pairs.json')
    assert report['plan_sha256'] == digest(CAP.read_bytes())
    assert pairs['plan_sha256'] == digest(GATE.read_bytes())
    train = read('reflex_training.json')
    warm = open_record((ROOT/'reflex_warm.holo').read_bytes(), train['pin'], KIND)
    assert warm['weights'] and not warm['history']
    for i, record in enumerate(train['logs']):
        col, _, n = physical('training', cfg['warm_seed']*1000+i, slot)
        audit_history(record['out']['history'], col, n)
    for key in cfg['holdouts']:
        _, kind, seed = key.split('_')
        stats, sums = report['strata'][key], Counter()
        episodes = (ROOT/('reflex_'+kind+'.jsonl')).read_bytes().splitlines()
        assert len(episodes) == cfg['devices']
        for j, line in enumerate(episodes):
            col, dist, n = physical(kind, int(seed)*1000+j, slot)
            ep = json.loads(line)
            rows = ep['rows']
            assert rows['live'] == rows['rename']
            links(ep, col, dist, n)
            for a, row in rows.items():
                history = row['out']['history']
                tags = audit_history(history, col, n)
                if a == 'live':
                    pending = [(i, k) for i, k in dist if tags[i] == tags[k]]
                    c = ep['cert']['closure']
                    assert c['resolvable'] == len(pending) and c['stable'] == (not pending)
                    if j == 0 and row['out']['trace']:
                        raw = (ROOT/('reflex_'+kind+'.holo')).read_bytes()
                        assert open_record(raw, row['out']['trace'][-1][-1], KIND)['history'] == history
                d = row['diagnosis']
                hits = 0
                assert len(d['paths']) == n
                for i, path in enumerate(d['paths']):
                    assert len(path) <= 8
                    keep = set(range(n))
                    for k, bit in path:
                        keep = {x for x in keep if history[k]['column'][x] == bit}
                    assert i in keep
                    hits += len(keep) == 1
                assert hits == d['wins']
                sums[a] += hits
        assert dict(sums) == stats['sums']
        pair = pairs['rows'][key]
        assert pair['candidate']['value'] == sums['live']
        assert pair['baseline']['value'] == sums[stats['best']]
        assert pair['signal'] == abs(sums['live']-sums['frozen'])
        print(key, 'verified')
    print('verify CPU', process_time()-start)


if __name__ == '__main__':
    verify()
