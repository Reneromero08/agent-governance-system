"""Post hoc parity rivals and a cost identity on the sealed measurements only.

FRAME: readout
OFF-FRAME: anonymous aggregate readings of archived image and source data
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_wicker.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learning an experimental language by reusing prediction errors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from base64 import b64decode
from collections import Counter
from itertools import combinations
import json
from struct import iter_unpack
from audit_vantage import ROOT, digest, open_record
from wicker import predict


def toggle(support, word, target, other):
    # Remove the parity class containing the chosen occupied vertex.
    # Each pair differs only in the current bit, preserving past predictions.
    take, give = [word], [word ^ (1 << target)]
    for j in other:
        more = [q ^ (1 << j) for q in give]
        if not all(q in support for q in more):
            return None
        give.extend(q ^ (1 << j) for q in take)
        take.extend(more)
    return take, give


def search(run, j):
    gates = run['program']['gates'][:j+1]
    target = gates[-1]['bit']
    if not any(i >= 16 for i in gates[-1]['gate'][1]):
        return None
    support = dict(run['output'])
    previous = [node['bit'] for node in gates[:-1]]
    def error(w):
        return ((w >> target) & 1) ^ predict(gates, w)
    for w in sorted(support):
        neighbors = [b for b in previous if w ^ (1 << b) ^ (1 << target) in support]
        for bits in combinations(neighbors, 3):
            cube = toggle(support, w, target, bits)
            if not cube:
                continue
            take, give = cube
            delta = sum(map(error, give))-sum(map(error, take))
            if not delta:
                continue
            dims = bits+(target,)
            # Equality after deleting each varied bit implies equality on
            # every triple, even those involving fixed coordinates.
            for b in dims:
                assert Counter(v & ~(1 << b) for v in take) == Counter(v & ~(1 << b) for v in give)
            assert all(support[v] > 0 for v in take)
            value = sum(error(x)*n for x, n in support.items())
            assert value == next(iter_unpack('<HHH', b64decode(run['steps'][j])))[2]
            return dict(step=j, bits=dims, base=w, actual=value, rival=value+delta)
    return None


def cost(keys, mass, err):
    # An interval gets a paid child reading exactly when it is internal
    # and neither entirely correct nor entirely wrong.
    if len(keys) == 1:
        return 0
    m = len(keys)//2
    n = sum(mass[k] for k in keys)
    e = sum(err[k] for k in keys)
    return int(0 < e < n)+cost(keys[:m], mass, err)+cost(keys[m:], mass, err)


def analyze(run, events):
    hist = dict(run['output'])
    gates = run['program']['gates']
    mask = 0
    mismatch = Counter()
    for j, node in enumerate(gates):
        target = node['bit']
        mass = Counter()
        for x, n in hist.items():
            mass[x & mask] += n

        def summary(program):
            err = Counter()
            for x, n in hist.items():
                if predict(program, x) != ((x >> target) & 1):
                    err[x & mask] += n
            return sum(err.values()), 1+cost(sorted(mass), mass, err)

        mistakes, calls = summary(gates[:j+1])
        assert calls*6 == len(b64decode(run['steps'][j]))
        # Mixed leaves stay mixed under any prefix-wise prediction.
        # An omniscient table can orient every pure group the same way.
        pos = Counter()
        for x, n in hist.items():
            if x >> target & 1:
                pos[x & mask] += n
        irreducible = {k:min(pos[k], mass[k]-pos[k]) for k in mass}
        floor = 1+cost(sorted(mass), mass, irreducible)
        assert floor <= calls
        mismatch['fixed_tree_floor'] += floor
        for event in events:
            if event['child'] == j:
                other, price = summary(gates[:j]+[dict(node, gate=event['alternate'])])
                assert price-calls == event['call_gap']
                mismatch['tested'] += 1
                mismatch['better'] += other > mistakes
                mismatch['worse_price_despite_better'] += other > mistakes and price < calls
        mask |= 1 << target
    return mismatch


if __name__ == '__main__':
    assert __debug__
    raw = (ROOT/'wicker.holo').read_bytes()
    data = open_record(raw, digest(raw), 'compass.wicker.v1')
    ledger = json.loads((ROOT/'wicker_ledger.json').read_bytes())
    for name, blocks in data.items():
        found = []
        tally = Counter()
        for i, block in enumerate(blocks):
            run = block['runs']['live']
            events = ledger[name][i]['events']
            tally.update(analyze(run, events))
            for j in sorted({e['child'] for e in events}):
                certificate = search(run, j)
                if certificate:
                    found.append((i, certificate))
        print(name, dict(tally), len(found), 'four-bit rivals', found[:2])
        print('two-link block checks', [(i, c) for i, c in found if ledger[name][i]['depth'] >= 2])
