"""Sealed observer stream, independent execution and feedback interventions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_grain.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering the unit of action and feeding the result back
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible switchboards, no hardware claim
"""
from collections import Counter
import json
from pathlib import Path
from random import Random
from resource import RUSAGE_SELF, getrusage
import sys
from time import process_time, perf_counter

import numpy as np

from audit_kindling import plant, train
from audit_motifs import validate
from audit_switchyard import reach
from grain import feedback, fund, learn, model
from kindling import Closure, recover
from motifs import Cabinet
from switchyard import LIMIT, grid

HERE = Path(__file__).resolve().parent
ARMS = ('live','flat','direct','three','cold')


def stream():
    rng, index = Random(921242), 0
    for n in (6,7,8):
        for label,count in zip(('independent','one-way','open'),
                               (4,4,0) if n == 6 else (3,3,2),strict=True):
            for _ in range(count):
                for rejected in range(2048):
                    split = rng.randint(3,n-3)
                    gates = []
                    for i in range(n):
                        allowed = [j for j in range(n) if j != i and
                                   (label == 'open' or (label == 'one-way' and i >= split)
                                    or ((i < split) == (j < split)))]
                        mask = sum(1 << j for j in allowed)
                        terms = []
                        while not any(t.bit_count() == 2 for t in terms):
                            terms = [k for k in grid(n) if k & mask == k and rng.randrange(2)]
                        gates.append((i, terms, None))
                    t = plant([1 << j for j in range(n)],gates)
                    if len(reach(t)[0]) == (1 << n):
                        break
                else:
                    raise AssertionError(('sample cap',index))
                image,basis = [0],[]
                while len(basis) < n:
                    v = rng.randrange(1,1 << n)
                    if v not in image:
                        image += [x ^ v for x in image]
                        basis.append(v)
                rng.shuffle(gates)
                yield label,split,rejected,basis,gates,921243+index,None
                index += 1
    for line in (HERE/'motifs_stream.jsonl').read_text().splitlines():
        r = json.loads(line)
        if r['reach'] < (1 << r['n']) or len(r.get('fixed',[]))+len(
                r.get('live',{}).get('issued',[])) == r['n']:
            continue
        seed = (921208+r['i'] if r['historical'] is None else 921174+r['historical'])
        yield 'history',None,0,r['basis'],r['gates'],seed,r


def validate_all(table, actual, dirs, programs):
    return [(p,list(w),validate(table,actual,w,dirs[p])) for p,w in programs.items()]


def play(memories, index, board, timers):
    label,split,reject,basis,gates,seed,old = board
    table = plant(basis,gates)
    actual, n = np.array(table), len(table)
    assert len(reach(table)[0]) == 1 << n
    now = process_time()
    paid, obs = train(table,seed)
    if old:
        assert paid == old['paid']
    r = dict(i=index,label=label,motifs=old['i'] if old else None,n=n,split=split,
             rejected=reject,seed=seed,basis=basis,gates=gates,calibration=paid)
    timers['fit'] += process_time()-now
    if not paid['complete']:
        return r
    now = process_time()
    dirs,image,guards = recover(obs)
    inv,cols,goals = model(dirs,image,guards)
    assert list(map(list,cols)) == table
    baseline = Closure(guards,'recursive').run()
    fixed,budget = fund(baseline,LIMIT-paid['reads'],set())
    wanted = [p for p in range(n) if p not in fixed]
    r.update(dirs=dirs,fixed=validate_all(table,actual,dirs,fixed),cost=dict(baseline.cost),
             birth=sorted(baseline.birth.items()))
    if old:
        assert sorted(fixed) == sorted(p for p,_ in old['fixed'])
    rng = Random(seed)
    trail = bytes(rng.randrange(n) for _ in range(paid['reads']))
    timers['base'] += process_time()-now
    for mode in ARMS:
        now = process_time()
        cabinet = Cabinet() if mode == 'cold' else memories[mode]
        learned, journal = learn(dirs,image,guards,trail,wanted,budget,cabinet,mode)
        spent = sum(map(len,learned.values()))
        later, detail = feedback(guards,fixed,learned,budget-spent)
        assert spent + sum(map(len,later.values())) <= budget
        journal.update(learned=validate_all(table,actual,dirs,learned),
                       later=validate_all(table,actual,dirs,later),feedback=detail,
                       memory=len(cabinet.plans))
        r[mode] = journal
        timers[mode] += process_time()-now
        now = process_time()
        if later and mode == 'live':
            journal['deletions'] = []
            for p,w in learned.items():
                reduced = {j:v for j,v in learned.items() if j != p}
                rest, result = feedback(guards,fixed,reduced,budget-spent+len(w))
                journal['deletions'].append((p,validate_all(table,actual,dirs,rest),result))
        timers['ablate'] += process_time()-now
    for field in ('learned','later','traces'):
        assert r['live'][field] == r['cold'][field]
    for a,b in zip(r['live']['views'],r['cold']['views'],strict=True):
        assert a['issued'] == b['issued'] and a['attempts'] == b['attempts']
    for p,trace in r['live']['traces']:
        # Check the initial single-bit view independently of the learner.
        answers = {(table[p][x] ^ x) for x,u in enumerate(inv) if u >> p & 1 == 0}
        assert answers == {0,dirs[p]} and trace[1] > 2
    return r


def main(write):
    path = HERE/'grain_stream.jsonl'
    old = path.read_text().splitlines(True) if path.exists() else []
    start, cpu = perf_counter(), process_time()
    memories = {a:Cabinet() for a in ARMS}
    timers = Counter()
    with path.open('a' if write else 'r') as f:
        for i, board in enumerate(stream()):
            r = play(memories,i,board,timers)
            line = json.dumps(r, sort_keys=True, separators=(',',':'))+'\n'
            if i < len(old):
                assert old[i] == line, i
            else:
                assert write
                f.write(line)
                f.flush()
            print(i,r['label'],r['motifs'],r['n'],len(r.get('fixed',[])),
                  [(len(r[a]['learned']),len(r[a]['later'])) for a in ARMS if a in r],
                  flush=True)
        assert i == 32 and len(old) <= i+1
    print('elapsed cpu peakKiB and CPU split',perf_counter()-start,process_time()-cpu,
          getrusage(RUSAGE_SELF).ru_maxrss,dict(timers))


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in (['record'],['check'])
    main(sys.argv[1] == 'record')
