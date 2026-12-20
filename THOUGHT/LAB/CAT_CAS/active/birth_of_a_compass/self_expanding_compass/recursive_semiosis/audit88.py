"""Replay hidden outcomes independently of the learner and its graph.

FRAME: bridge
CONSTRUCTION INPUTS: saved Reader 88 traces
VERIFICATION INPUTS: regenerated lamp transitions and repair requests
CARRIER: catalytic_tape
REPRO: python3 -B audit88.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, audit diagnostic vocabulary transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software simulation
"""
import json
from pathlib import Path
from random import Random

if not __debug__:
    raise SystemExit('Assertions required')
here = Path(__file__).resolve().parent
pairs = json.loads((here/'pairs88.json').read_text())['rows']
for panel, machines in json.loads((here/'traces88.json').read_text()).items():
    totals = {}
    base = 880000 if panel == 'ring88' else 881000
    assert set(map(int, machines)) == set(range(base, base+32))
    for key, arms in machines.items():
        seed = int(key)
        r = Random(seed)
        ids = range(20)
        order = r.sample(ids, 20)
        right = r.sample(ids, 20) if base == 881000 else list(ids)
        edges = [(order[(order.index(i)+1)%20], right[i]) for i in ids]
        lamps = r.sample(ids, 4)

        def light(i, word):
            for x in word:
                i = edges[i][x == '1']
            return str(int(i in lamps))

        log = arms['split']
        assert len(set(zip(*log['columns']))) == 20
        for w, column in zip(log['words'], log['columns'], strict=True):
            assert column == ''.join(light(i, w) for i in ids)
        for arm, row in arms.items():
            assert len(row['words']) <= 41 and sum(map(len,row['words'])) <= 420
            q = Random(seed+10000)
            assert len(row['hits']) == len(row['commands']) == 64
            for cmd, hit in zip(row['commands'], row['hits']):
                i = q.randrange(20)
                path = ''.join(q.choices('01', k=48))
                goal = str(q.randrange(2))
                assert len(cmd) <= 19 and set(cmd) <= set('01')
                assert (light(i, path+cmd) == goal) == (hit == '1')
            totals[arm] = totals.get(arm,0)+row['hits'].count('1')
    assert totals.pop('split') == pairs[panel]['candidate']['value'] == 2048
    assert max(totals.values()) == pairs[panel]['baseline']['value']
    print(panel, totals)

# Incomplete coverage. Two dark starts agree after either single switch.
# Both switches follow the same map. One hidden successor leads to light.
from run88 import learn, decode
def probe(w):
    return tuple(int(start == 0 and len(w) >= 2) for start in (0,1))
cols, splits, done = learn(probe, 'split', None)
assert done and not splits and probe('00') == (1,0)
# Complete four-dock example with a genuine merge. Equal parity stays equal.
sig, graph = decode(learn(lambda w: tuple((i+w.count('0'))%2 for i in range(4)),
                          'split', None)[0])
assert len(graph) == 2 and all(graph[sig[i]] == [sig[(i+1)%4], sig[i]] for i in range(4))
print('Incomplete coverage counterexample and complete parity quotient verified')
