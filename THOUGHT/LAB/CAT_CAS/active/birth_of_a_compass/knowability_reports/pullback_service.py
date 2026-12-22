"""Reuse whole binary splits on observable histories and fork new discoveries.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_pullback.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inferring reversible motion from shared distinctions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from collections import deque

from audit_reflex import diagnose
from lens_evidence import periods
from return_lens import measured
from pullback import acquire, LETTERS, word


def exchange(log, chooser, ask):
    n = len(log[0]['column'])
    by_word = {r['word']: k for k,r in enumerate(log)}
    assert len(by_word) == len(log)
    physical = [[] for _ in range(n)]
    keep = [list(range(n)) for _ in range(n)]
    cache = {}

    def query(w, i):
        k = by_word[w]
        key = k, tuple(keep[i])
        if key not in cache:
            col = log[k]['column']
            legal = []
            for j, row in enumerate(log):
                if len(row['word']) >= len(w):
                    continue
                signs = {row['column'][v] != col[v] for v in keep[i]}
                if len(signs) == 1:
                    legal.append((len(row['word']), j, signs.pop()))
            cache[key] = min(legal, default=(len(w), k, False))[1:]
        j, flip = cache[key]
        bit = ask(log[j]['word'], i)
        physical[i].append([j, bit])
        value = str(int(bit)^int(flip))
        keep[i] = [v for v in keep[i] if log[k]['column'][v] == value]
        return value

    result = diagnose(log, chooser, query)
    return dict(wins=result['wins'], paths=physical, canonical=result['paths'])


def distinct_nodes(log, d):
    nodes = set()
    for path, actual in zip(d['canonical'], d['paths'], strict=True):
        keep = tuple(range(len(d['paths'])))
        for (k, value), (j, bit) in zip(path, actual, strict=True):
            sub = tuple(v for v in keep if log[k]['column'][v] == value)
            assert sub == tuple(v for v in keep if log[j]['column'][v] == bit)
            if j != k and len(sub) < len(keep):
                nodes.add((tuple(map(tuple, path[:path.index([k,value])])), k))
            keep = sub
    return len(nodes)


def distances(world, log):
    root = log[0]['word']
    unknown = {tuple(r['witness']) for r in log if r['witness']}
    pending = deque([(root,0)])
    seen, solved, work = {root}, {}, 0
    limit = max(r.get('level',0) for r in log)
    while pending and unknown and work < 100000:
        w, d = pending.popleft()
        sizes = periods(world, w)
        work += 1
        for i,j in sorted(unknown):
            if (sizes[i]-sizes[j]) % 2:
                solved[i,j] = d
                unknown.remove((i,j))
        if d < limit and unknown:
            for move in (True,False):
                for a in LETTERS:
                    v = word(w,a,move)
                    if v and len(v) <= 16 and v not in seen and len(seen) < 100000:
                        seen.add(v)
                        pending.append((v,d+1))
    return solved, work


def certify(world, slot, live, before):
    log = live['history']
    shortest, work = distances(world, log)
    minima, depths, forks, links = {}, {}, {}, []
    for row in log:
        if row['witness']:
            w = row['word']
            minima[w] = shortest.get(tuple(row['witness']))
            if minima[w] == row['level']:
                depths[w] = 1
    for i, row in enumerate(log):
        w = row['word']
        children = [c for c in log[i+1:] if c['parents'] == [w] and c['witness']]
        if not row['witness'] or not children:
            continue
        forks[w] = {}
        for mode, weights in [('operand', before[i]), ('weight', before[i-1])]:
            initial, ask, bill = measured(world, slot)
            alt, _, _, _ = acquire(weights, initial, ask, 'live', 0,
                                    log[:i+1], w if mode == 'operand' else None)
            bill['updates'] = len(alt['trace'])
            forks[w][mode] = dict(out=alt, bill=bill)
        for child in children:
            a, b = child['witness']
            v = child['word']
            def lost(mode):
                return all(r['column'][a] == r['column'][b]
                           for r in forks[w][mode]['out']['history'])
            operand = lost('operand')
            strict = operand and w in depths and v in depths
            if strict:
                depths[v] = max(depths[v], depths[w]+1)
            links.append([w, v, operand, lost('weight'), strict])
    return dict(minima=minima, work=work, links=links, forks=forks, depths=depths,
                depth=max(depths.values(), default=0), weight=any(e[3] and e[4] for e in links))
