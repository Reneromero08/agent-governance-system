"""Independent fits, flattening, disjoint count checks and evidence-preserving ablations.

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
from struct import iter_unpack
import json
import numpy as np

from audit_vantage import ROOT, digest, open_record
from wicker_bench import blocks, evaluate
from wicker import count_step


def best(bank, ids, labels):
    options = []
    for n in range(3):
        for group in combinations(sorted(ids), n):
            z = np.zeros(len(labels), dtype=int)
            for j, key in enumerate(group):
                z += bank[key]*(2**j)
            no = np.bincount(z[labels == 0], minlength=1 << n)
            yes = np.bincount(z[labels == 1], minlength=1 << n)
            code = sum(1 << k for k in np.flatnonzero(yes > no).tolist())
            options.append((int(np.minimum(no, yes).sum()), n, group, code))
    cost, _, group, code = min(options)
    return [cost, list(group), code]


def verify_fit(program, history, arm):
    x = np.asarray(history, dtype=int)
    bank = [(x >> j) & 1 for j in range(16)]
    raw, mask = [], 0
    for pos, node in enumerate(program):
        k = node['bit']
        assert k == min((j for j in range(16) if j not in raw),
                        key=lambda j:(len(np.unique(x & (mask | (1 << j)))), j))
        if arm in ('raw', 'fallback', 'live'):
            available = raw + (list(range(16, 16+pos)) if arm == 'live' else [])
            assert node['gate'] == best(bank, available, bank[k])
        else:
            assert node['gate'] == [int(bank[k].sum()), [], 0]
        if arm in ('lookup', 'fallback'):
            pairs = Counter(zip((x & mask).tolist(), bank[k].tolist()))
            assert node['lookup'] == [[v, int(pairs[v, 1] > pairs[v, 0])]
                                      for v in sorted(set((x & mask).tolist()))]
        else:
            assert not node['lookup']
        if arm == 'live':
            bank.append(list(evaluate(program[:pos+1], x))[-1][1])
        raw.append(k)
        mask |= 1 << k
    return bank


def replay_step(keys, groups, errors, direct):
    c = np.concatenate(([0], np.cumsum([errors[k] for k in keys])))
    n = np.concatenate(([0], np.cumsum([groups[k] for k in keys])))
    if direct:
        return [(j, j+1, int(errors[k])) for j, k in enumerate(keys)]
    # Grader can inspect the actual errors. Learner receives scalar counts only.
    log = [(0, len(keys), int(c[-1]))]
    todo = [(0, len(keys))]
    while todo:
        i, j = todo.pop()
        if j > i+1 and 0 < c[j]-c[i] < n[j]-n[i]:
            m = (i+j)//2
            log.append((i, m, int(c[m]-c[i])))
            todo.extend([(m, j), (i, m)])
    return log


def flatten(gates):
    # Build every prefix's answer, not just the ones found in this population.
    all_words = np.arange(65536)
    data = list(evaluate(gates, all_words))
    errors = [v for _, v in data]
    mask = 0
    table = []
    for node, (p, _) in zip(gates, data):
        assert np.array_equal(p, p[all_words & mask])
        table.append(p)
        mask |= 1 << node['bit']
    return table, errors


def ablate(block, history, words):
    gates = block['program']['gates']
    bank = verify_fit(gates, history, 'live')
    predictions, features = flatten(gates)
    x = np.asarray(words[::-1], dtype=int)
    paid = [list(iter_unpack('<HHH', b64decode(s))) for s in block['steps']]
    events, depths, raw = [], [0]*16, []
    mask = 0
    for j, node in enumerate(gates):
        ids = node['gate'][1]
        k = node['bit']
        groups = Counter((x & mask).tolist())
        keys = sorted(groups)

        def flat_sensor(keys, program):
            # Arbitrary prefix lookup recompiled without stored error wires.
            lookup = predictions[j]
            counts = Counter((x[lookup[x & mask] != ((x >> k) & 1)] & mask).tolist())
            return lambda a, b:sum(counts[key] for key in keys[a:b])

        # Decode with the flattened values as well. No active residual
        # circuit is needed even on the reconstruction side.
        decoders = [dict(bit=t, gate=[0, [], 0], lookup=[]) for t in raw]
        decoders.append(dict(bit=k, gate=[0, [], 0],
                             lookup=[[u, int(predictions[j][u])] for u in keys]))
        recovered, tape = count_step(groups, decoders, flat_sensor)
        assert list(iter_unpack('<HHH', b64decode(tape))) == paid[j]
        assert recovered == Counter((x & (mask | (1 << k))).tolist())

        for inp in ids:
            if inp < 16:
                continue
            a = inp-16
            removed = {16+t for t in range(j) if np.array_equal(features[t], features[a])
                       or np.array_equal(features[t], 1-features[a])}
            for t in range(j):
                if removed.intersection(gates[t]['gate'][1]):
                    removed.add(16+t)
            replacement = best(bank, set(raw) | (set(range(16, 16+j))-removed), bank[k])
            alt = dict(bit=k, gate=replacement, lookup=[])
            p = list(evaluate(gates[:j]+[alt], x))[-1][0]
            errors = Counter((x[p != ((x >> k) & 1)] & mask).tolist())
            cost = len(replay_step(keys, groups, errors, False))
            fits = replacement[0]-node['gate'][0]
            delta = cost-len(paid[j])
            assert fits >= 0
            ok = bool(predictions[a].min() != predictions[a].max() and
                      paid[a][0][2] > 0 and fits > 0 and delta > 0)
            if ok:
                depths[j] = max(depths[j], depths[a]+1)
            events.append(dict(parent=a, child=j, removed=sorted(removed), alternate=replacement,
                               mistake_gap=fits, call_gap=delta, strict=ok))
        raw.append(k)
        mask |= 1 << k
    return dict(events=events, depth=max(depths))


def inspect(panel, data, thorough):
    previous, rows = [], []
    for (identity, words), block in zip(blocks(panel), data, strict=True):
        assert identity == block['identity']
        arms = {}
        x = np.asarray(words, dtype=int)
        for arm, r in block['runs'].items():
            program = r['program']['gates']
            assert len(program) == len(r['steps']) == 16
            assert dict(r['output']) == Counter(words)
            if thorough and arm != 'live':
                verify_fit(program, previous, arm)
            mask, calls = 0, 0
            for node, (_, err), packed in zip(program, evaluate(program, x), r['steps']):
                groups = Counter((x & mask).tolist())
                errors = Counter((x[err != 0] & mask).tolist())
                expected = replay_step(sorted(groups), groups, errors, arm == 'direct')
                assert list(iter_unpack('<HHH', b64decode(packed))) == expected
                calls += len(expected)
                mask |= 1 << node['bit']
            arms[arm] = dict(calls=calls, fits=r['program']['fits'],
                             model_bytes=len(json.dumps(r['program'], separators=(',', ':')).encode()),
                             lookup_entries=sum(len(g['lookup']) for g in program))
        check = ablate(block['runs']['live'], previous, words)
        rows.append(dict(arms=arms, support=len(set(words)), **check))
        previous = words
    return rows


if __name__ == '__main__':
    assert __debug__
    raw = (ROOT/'wicker.holo').read_bytes()
    data = open_record(raw, digest(raw), 'compass.wicker.v1')
    ledger = json.loads((ROOT/'wicker_ledger.json').read_bytes())
    for panel, batches in data.items():
        assert inspect(panel, batches, True) == ledger[panel]
        print(panel, 'fits, counts, reversed-row flattening and interventions verified', flush=True)
