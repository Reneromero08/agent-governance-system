"""Reconstruct joint and restricted reachability by a work queue. Audit physical evidence.

FRAME: readout
OFF-FRAME: simulated sample exchange with real quantized image operations
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_interlock.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, causal order of discoveries in coupled processes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from collections import Counter, deque
from itertools import permutations, product
import json
from PIL import Image, ImageOps
from audit_vantage import ROOT, open_record, digest
from reagent_bench import OPS
from interlock_bench import START, WORLDS, exclude, manufacture, manifest, bench, saturate


def explore(surfaces, world, initial, hidden=None):
    # Activate each pair when its last ingredient enters the stock.
    seen, split = set(), set()
    queue = deque(initial)
    while queue:
        x = queue.popleft()
        if x in seen:
            continue
        seen.add(x)
        for y in seen:
            for addr in {x*256+y, y*256+x}:
                for i, pair in enumerate(surfaces):
                    v = pair[world[i]][addr]
                    if v != pair[1-world[i]][addr]:
                        if i == hidden:
                            continue
                        split.add(i)
                    if v not in seen:
                        queue.append(v)
    return seen, split


def bounds(surfaces, world, initial):
    truth = [s[w] for s, w in zip(surfaces, world)]
    possible = set()
    orders = []
    sizes = []
    for h in (None, 0, 1, 2):
        stock, reveals = explore(surfaces, world, initial, h)
        closed = saturate(truth, initial, None if h is None else (h, surfaces[h][1-world[h]]))
        assert closed == stock
        sizes.append(len(closed))
        if h is None:
            possible = reveals
        else:
            for j in sorted(possible-{h}):
                # Flip j only. This alternate assignment preserves every
                # observation admissible while h stays hidden iff j is absent.
                paired = all(surfaces[j][0][256*x+y] == surfaces[j][1][256*x+y]
                             for x, y in product(closed, repeat=2))
                assert paired == (j not in reveals)
                if paired:
                    orders.append((h, j))
    chains = [(a, b, c) for a, b, c in permutations(range(3))
              if (a, b) in orders and (b, c) in orders]
    return dict(possible=sorted(possible), forced=orders, chains=chains, sizes=sizes)


def physical(name, label, a, b):
    x, y = Image.new('L', (1, 1), a), Image.new('L', (1, 1), b)
    f, g, k = [OPS[j] for j in label]
    p = f(x, y)
    if name == 'cross4':
        return ImageOps.posterize(k(p, g(y, x)), 4).getpixel((0, 0))
    return ImageOps.posterize(k(p, g(p, x)), 5).getpixel((0, 0))


def remake(past, initial, target):
    for n in range(len(past)+1):
        for seq in permutations(range(len(past)), n):
            ready = set(initial)
            for j in seq:
                _, x, y, v = past[j]
                if {x, y} <= ready:
                    ready.add(v)
                else:
                    break
            else:
                if target <= ready:
                    return seq
    raise AssertionError('missing preparation')


def check_path(log, surfaces, world, initial, bound, read):
    assert len(log) <= 6
    ready, times, parents, source = set(initial), {}, {}, {}
    cold, credit, rebuilt, repeats = 0, 0, 0, []
    for t, (i, x, y, v) in enumerate(log):
        assert {x, y} <= ready and read(i, x, y) == v
        seq = remake(log[:t], initial, {x, y})
        repeats.append(seq)
        cold += len(seq)+1
        for j in seq:
            k, a, b, u = log[j]
            assert read(k, a, b) == u
        assert read(i, x, y) == v
        pair = surfaces[i]
        assert v == pair[world[i]][256*x+y]
        ancestors = source.get(x, set()) | source.get(y, set())
        if i not in times and pair[0][256*x+y] != pair[1][256*x+y]:
            times[i] = t
            parents[i] = ancestors
            credit += 6-t
            rebuilt += max(0, 7-cold)
        if v not in ready:
            source[v] = ancestors | {t}
            ready.add(v)
    assert set(times) <= set(bound['possible'])
    links = used = direct = 0
    for a, b in bound['forced']:
        if b in times:
            assert times[a] < times[b]
            links += 1
            used += times[a] in parents[b]
            direct += log[times[a]][3] in log[times[b]][1:3]
    return dict(credit=credit, solved=len(times), calls=len(log), links=links, used=used,
                direct=direct, cold=cold, rebuilt=rebuilt, repeats=repeats,
                signal=int(bool(bound['chains']) and len(times) == 3))


def inspect(name, panel, tables, labels):
    stocks, classes, selected = manifest(name, tables)
    assert panel['labels'] == list(map(list, labels))
    assert panel['classes'] == classes and len(panel['trials']) == len(selected)
    summary, rows, solo = {}, [], 0
    for i, f in enumerate(tables):
        stock, _ = explore([(f, f)], [0], START)
        assert stock == stocks[i]
    for trio, trial in zip(selected, panel['trials'], strict=True):
        assert list(map(list, trio)) == trial['trio']
        surfaces, initial = bench(tables, stocks, trio)
        for a, b in trio:
            solo += len(stocks[a])**2
            for x, y in product(stocks[a], repeat=2):
                assert tables[a][x*256+y] == tables[b][x*256+y]
        assert trial['reverse'] == trial['runs']['live']['logs']
        histories = {}
        for h, world in enumerate(WORLDS):
            bound = bounds(surfaces, world, initial)
            def read(i, x, y):
                return physical(name, labels[trio[i][world[i]]], x, y)
            scores = {}
            for arm, run in trial['runs'].items():
                log = run['logs'][h]
                # No branch can consult the hidden assignment before a reply.
                prefix = (arm,)
                for event in log+[None]:
                    q = event[:3] if event else None
                    assert histories.setdefault(prefix, q) == q
                    if event:
                        prefix += (tuple(event),)
                scores[arm] = check_path(log, surfaces, world, initial, bound, read)
                agg = summary.setdefault(arm, Counter())
                agg.update({k:v for k,v in scores[arm].items() if k != 'repeats'})
                agg['complete'] += scores[arm]['solved'] == 3
            rows.append(dict(bound=bound, scores=scores))
    return dict(solo=solo, rows=rows, summary=summary)


if __name__ == '__main__':
    assert __debug__
    old = exclude()
    raw = (ROOT/'interlock.holo').read_bytes()
    panels = open_record(raw, digest(raw), 'compass.interlock.v1')
    ledger = json.loads((ROOT/'interlock_ledger.json').read_bytes())
    for name, panel in panels.items():
        verified = inspect(name, panel, *manufacture(name, old))
        assert json.loads(json.dumps(verified)) == ledger[name]
        print(name, 'physical histories, closure, forced orders and paid replay verified')
