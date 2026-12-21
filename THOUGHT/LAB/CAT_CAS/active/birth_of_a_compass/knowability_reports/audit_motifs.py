"""Frozen action pattern discovery stream and independent pulse tests.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_motifs.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning portable action patterns from incompatible movements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible switchboards, no hardware claim
"""
import json
from pathlib import Path
from random import Random
from resource import getrusage, RUSAGE_SELF
import sys
from time import perf_counter, process_time

import numpy as np

from audit_contrast import Trip
from audit_kindling import plant, train
from audit_switchyard import reach
from kindling import Closure, recover
from motifs import Cabinet, compile_board, mine, pad
from switchyard import LIMIT, WORD, grid

HERE = Path(__file__).resolve().parent


def stream():
    rng = Random(921207)
    index = 0
    for n in (4,6,8):
        for regime in ('mixed','dense'):
            for _ in range(8):
                gates = []
                for i in range(n):
                    if regime == 'dense':
                        terms = []
                        while not any(t.bit_count() == 2 for t in terms):
                            terms = [k for k in grid(n) if not k >> i & 1 and rng.randrange(2)]
                        gates.append((i, terms, None))
                    else:
                        args = rng.sample([j for j in range(n) if i != j], 2)
                        gates.append((i, args, rng.choice([1,2,4,6,7,8,9,11,13,14])))
                image, basis = [0], []
                while len(basis) < n:
                    v = rng.randrange(1,1 << n)
                    if v not in image:
                        image += [x ^ v for x in image]
                        basis.append(v)
                rng.shuffle(gates)
                yield regime, basis, gates, 921208+index, None
                index += 1
    for line in (HERE/'kindling_stream.jsonl').read_text().splitlines():
        old = json.loads(line)
        if (old['i'] and old['reach'] == (1 << old['n'])
                and len(old['recursive']['words']) < old['n']):
            yield old['regime'], old['basis'], old['gates'], 921174+old['i'], old


def matches(table, word, delta):
    if max(word,default=-1) >= len(table):
        return False
    states = np.arange(table.shape[1])
    x = states
    for q in word:
        x = table[q,x]
    return np.array_equal(x, states ^ delta)


def validate(table, actual, word, delta):
    assert len(word) <= WORD and matches(actual,word,delta)
    t = Trip(table)
    for q in word:
        t.step(q)
    assert t.x == delta
    return t.finish()


def check_arm(table, actual, output, dirs, budget):
    out, trials, counts = output
    for p,info in out.items():
        info['test'] = validate(table, actual, info['word'], dirs[p])
        budget -= len(info['word'])
    assert budget >= 0
    return dict(issued=list(out.items()), attempts=trials, counts=counts)


def score(memory, index, case):
    kind, basis, gates, seed, old = case
    n = len(basis)
    table = plant(basis,gates)
    actual = np.array(table)
    start = process_time()
    paid, obs = train(table,seed)
    elapsed = [0.0]*7
    elapsed[0] = process_time()-start
    if old:
        assert paid == old['calibration']
    now = process_time()
    reached, _ = reach(table)
    row = dict(i=index, historical=old['i'] if old else None, regime=kind, n=n,
               basis=basis, gates=gates, paid=paid, reach=len(reached), stop='unfitted')
    if not paid['complete']:
        elapsed[1] = process_time()-now
        return row,elapsed
    dirs, image, guards = recover(obs)
    cols = []
    for j,v in enumerate(dirs):
        col = bytearray(len(image))
        for k,x in enumerate(image):
            col[x] = x ^ (v if guards[j] >> k & 1 else 0)
        assert list(col) == table[j]
        cols.append(pad(bytes(col)))
    # The observer uses only reconstructed columns for its decision.
    model_reach, _ = reach([c[:len(image)] for c in cols])
    assert model_reach == reached
    row.update(dirs=dirs, stop='disconnected')
    if len(model_reach) < len(image):
        elapsed[1] = process_time()-now
        return row,elapsed
    baseline = Closure(guards, 'recursive').run()
    fixed = {}
    budget = LIMIT-paid['reads']
    for p in sorted(baseline.outputs, key=lambda j:(baseline.birth[j],j)):
        w = baseline.outputs[p]
        if w is not None and len(w) <= budget:
            fixed[p] = dict(word=w,test=validate(table,actual,w,dirs[p]))
            budget -= len(w)
    if old:
        assert sorted(fixed) == sorted(a['p'] for a in old['recursive']['words'])
    row.update(fixed=list(fixed.items()), closure=sorted(baseline.birth.items()),
               closure_cost=dict(baseline.cost), stop='fixed')
    elapsed[1] = process_time()-now
    requests = [(p,pad(bytes(x ^ v for x in range(1 << n))))
                for p,v in enumerate(dirs) if p not in fixed]
    if not requests:
        return row,elapsed

    now = process_time()
    rng = Random(seed)
    trail = bytes(rng.randrange(n) for _ in range(paid['reads']))
    seeds, stats = mine(cols, trail)
    row.update(seeds=list(seeds.items()), mining=stats,stop='extended')
    elapsed[2] = process_time()-now
    for k, mode in enumerate(('live','cold','direct')):
        cabinet = memory if mode == 'live' else Cabinet()
        now = process_time()
        outcome = compile_board(cols,seeds,requests,budget,cabinet,mode)
        row[mode] = check_arm(table,actual,outcome,dirs,budget)
        elapsed[3+k] = process_time()-now
    assert row['live']['issued'] == row['cold']['issued']
    assert row['live']['attempts'] == row['cold']['attempts']
    now = process_time()
    transfers = []
    new = {}
    for p,entry in row['live']['issued']:
        key = (entry['shape'],tuple(map(tuple,entry['recipe'])),tuple(entry['effect']))
        if key in memory.origins:
            earlier, w = memory.origins[key]
            assert earlier < index
            transfers.append((p,earlier,matches(actual,w,dirs[p]),max(w) < n))
        else:
            new.setdefault(key, (index,entry['word']))
    memory.origins.update(new)
    row['transfers'] = transfers
    row['cache'] = (len(memory.plans),len(memory.origins))
    if row['live']['issued']:
        p,entry = row['live']['issued'][0]
        outcome = compile_board(cols,seeds,[(j,g) for j,g in requests if j == p],
                                budget,Cabinet(),'delete',entry['shape'])
        row['deletion'] = check_arm(table,actual,outcome,dirs,budget)
    elapsed[6] = process_time()-now
    return row,elapsed


def main(write):
    path = HERE/'motifs_stream.jsonl'
    old = path.read_text().splitlines(True) if path.exists() else []
    start, cpu = perf_counter(), process_time()
    memory, totals = Cabinet(), [0.0]*7
    with path.open('a' if write else 'r') as f:
        for i, board in enumerate(stream()):
            row, timing = score(memory, i, board)
            totals = [a+b for a,b in zip(totals,timing,strict=True)]
            line = json.dumps(row, sort_keys=True, separators=(',', ':'))+'\n'
            if i < len(old):
                assert line == old[i], i
            else:
                assert write
                f.write(line)
                f.flush()
            print(i,row['historical'],row['regime'],row['stop'],len(row.get('fixed',[])),
                  [t[0] for t in row.get('seeds',[])],
                  [len(row[m]['issued']) for m in ('live','direct') if m in row],
                  row.get('live',{}).get('counts',{}).get('expansions'),flush=True)
        assert i == 58 and len(old) <= i+1
    print('elapsed cpu peakKiB and CPU breakdown', perf_counter()-start, process_time()-cpu,
          getrusage(RUSAGE_SELF).ru_maxrss, totals)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
