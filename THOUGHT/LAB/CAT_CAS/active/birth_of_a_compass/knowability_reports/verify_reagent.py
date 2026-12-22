"""Replay physical histories, counterfactual access and independent action prices.

FRAME: readout
OFF-FRAME: offline image operations and generated experimental inputs
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_reagent.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, recursive experimental access from self-produced inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from collections import Counter, deque
from itertools import product
from math import fsum, log
import json
import numpy as np

from audit_vantage import ROOT, digest, open_record
from reagent_bench import call, catalog, direct_check

SEEDS = {64, 192}


def pairs(stock):
    return [256*x+y for x, y in product(sorted(stock), repeat=2)]


def layers(row, path):
    # Exact closure through the highest depth used in this trajectory.
    xs = [set(SEEDS)]
    depth = dict.fromkeys(SEEDS, 0)
    for a, b, v in path:
        if v not in depth:
            grown = xs[-1] | set(map(int, row[pairs(xs[-1])]))
            for q in grown-xs[-1]:
                depth[q] = len(xs)
            xs.append(grown)
            assert v in depth
    return xs, depth


def rebuild(log, targets):
    # Any order of earlier logged reactions, including alternate producers.
    todo = deque([(frozenset(SEEDS), [])])
    seen = set()
    while todo:
        stock, program = todo.popleft()
        if stock in seen:
            continue
        seen.add(stock)
        if targets <= stock:
            return program
        for i, (a, b, y) in enumerate(log):
            if {a, b} <= stock and y not in stock:
                todo.append((stock | {y}, program+[i]))
    raise AssertionError('missing preparation')


def rival(table, row, candidates, required):
    for i in candidates:
        if np.array_equal(table[i, required], row[required]):
            return int(i)
    return None


def trace(family, triple, table, i, path):
    assert len(path) <= 8
    row = table[i]
    levels, depth = layers(row, path)
    active = np.arange(len(table))
    stock, born = SEEDS.copy(), {}
    longest, events, cold = 0, [], 0
    for t, (a, b, v) in enumerate(path):
        assert len(active) > 1 and {a, b} <= stock
        key = 256*a+b
        assert int(row[key]) == v == call(family, triple, a, b)
        different = table[active, key] != v
        assert different.any() or v not in stock
        candidates = active[different]
        d = max(depth[a], depth[b])
        required = pairs(levels[d-1]) if d else []
        witness = rival(table, row, candidates, required)
        event = dict(depth=d, witness=witness, left=int(len(active)-len(candidates)),
                     producer=None, knockout=None, chain=0, new=v not in stock,
                     constant=not len(candidates))
        if witness is not None:
            for tile in sorted({a, b} & born.keys()):
                start = born[tile]
                parent = events[start]
                if depth[tile] != d or parent['depth']+1 != d or parent['witness'] is None:
                    continue
                remaining = pairs(stock-{tile})
                other = rival(table, row, candidates, sorted(set(required+remaining)))
                if other is None:
                    continue
                # This rival survived every actual earlier call, even calls
                # using the erased sample. It survives every remaining query.
                assert table[other, key] != v
                assert all(table[other, 256*x+y] == z for x, y, z in path[:t])
                u, w, val = path[start]
                assert val == tile and table[parent['witness'], 256*u+w] != tile
                if parent['chain']+1 > event['chain']:
                    event.update(chain=parent['chain']+1, producer=start, knockout=other)
        longest = max(longest, event['chain'])
        program = rebuild(path[:t], {a, b})
        ready = SEEDS.copy()
        for j in program:
            x, y, z = path[j]
            assert {x, y} <= ready and call(family, triple, x, y) == z
            ready.add(z)
        assert {a, b} <= ready and len(program) >= d and call(family, triple, a, b) == v
        cold += 1+len(program)
        event['rebuild'] = program
        events.append(event)
        active = active[~different]
        if v not in stock:
            born[v] = t
        stock.add(v)
    if len(active) > 1 and len(path) < 8:
        known = table[active][:, pairs(stock)]
        assert (known == known[0]).all() and set(map(int, known[0])) <= stock
    solved = len(active) == 1
    return dict(events=events, chain=longest, calls=len(path), cold=cold, solved=solved,
                credit=9-len(path) if solved else 0, cold_credit=max(0, 9-cold) if solved else 0)


def price(arm, stock, group, table, remaining):
    # Independent Python partition scoring. Every bucket shares one history.
    def blocks(q, members):
        out = {}
        for j in members:
            out.setdefault(int(table[j, q]), []).append(j)
        return out

    def cost(parts):
        sizes = list(map(len, parts.values()))
        return sum(n for n in sizes if n > 1), sum(n*n for n in sizes)

    ranks = []
    for q in pairs(stock):
        split = blocks(q, group)
        if len(split) == 1 and next(iter(split)) in stock:
            continue
        n, c = cost(split)
        if arm in ('live', 'static') and remaining > 1:
            residual = 0
            for tile, ids in split.items():
                revised = stock | {tile} if arm == 'live' else stock
                x, y = min(cost(blocks(k, ids)) for k in pairs(revised)) if len(ids)>1 else (0, 1)
                n += x
                residual += y
            rank = n, residual, c
        elif arm == 'collision':
            rank = (c,)
        elif arm == 'entropy':
            rank = round(fsum(len(g)*log(len(g)) for g in split.values()), 8), c
        else:
            rank = n, c
        ranks.append((rank, q))
    return min(ranks)[1] if ranks else None


def check_policy(paths, table, arm):
    groups = {}
    for i, path in enumerate(paths):
        prefix = ()
        for a, b, v in path:
            groups.setdefault(prefix, []).append((i, 256*a+b))
            prefix += ((a, b, v),)
    for past, branch in groups.items():
        stock = SEEDS | {v for _, _, v in past}
        ids = [i for i, q in branch]
        possible = np.arange(len(table))
        for x, y, z in past:
            possible = possible[table[possible, x*256+y] == z]
        assert possible.tolist() == ids
        expected = price(arm, stock, ids, table, 8-len(past))
        assert {q for i, q in branch} == {expected}


def inspect(family, panel, table, triples, thorough=False):
    assert panel['digest'] == digest(table.tobytes())
    direct_check(family, table, triples)
    raw = Counter(bytes(row) for row in table[:, pairs(SEEDS)])
    summary = dict(worlds=len(table), stock_only=sum(n == 1 for n in raw.values()), arms={})
    assert panel['arms']['live']['paths'] == panel['rename']['paths'][::-1]
    for arm, data in panel['arms'].items():
        paths = data['paths']
        if thorough:
            check_policy(paths, table, arm)
        cases = [trace(family, triple, table, i, path)
                 for i, (triple, path) in enumerate(zip(triples, paths, strict=True))]
        sums = {k:sum(t[k] for t in cases) for k in ('calls','cold','solved','credit','cold_credit')}
        stats = dict(**sums, peak=max(t['calls'] for t in cases),
                     depth=dict(Counter(t['chain'] for t in cases)),
                     signal=sum(t['chain'] >= 2 for t in cases),
                     setups=sum(e['constant'] for t in cases for e in t['events']),
                     meter=data['meter'], cases=cases)
        summary['arms'][arm] = stats
    return summary


if __name__ == '__main__':
    assert __debug__
    raw = (ROOT/'reagent.holo').read_bytes()
    panels = open_record(raw, digest(raw), 'compass.reagent.v1')
    ledger = json.loads((ROOT/'reagent_ledger.json').read_bytes())
    for family, panel in panels.items():
        checked = inspect(family, panel, *catalog(family), thorough=True)
        assert json.loads(json.dumps(checked)) == ledger[family]
        print(family, 'actions, access, rebuilds and all cases verified', flush=True)
