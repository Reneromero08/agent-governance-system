"""Verify the inherited blind spot and audit adjacent vs mediated effects.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_dialect.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing transfer of learned experiments across real text recognizers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded software calibration on Python text parsers, no hardware claim
"""
from collections import Counter, deque
from hashlib import sha256
from time import process_time, perf_counter
import json

from audit_dialect import FILE, ORDER, acquire, accepts, workload, digest
from dialect import ALPHABET, LIMIT, INDEX, Machine


def state(m, w):
    k = 0
    for a in w:
        k = m.edges[k][INDEX[a]]
    return k


def equivalent(a, b):
    queue = deque([(0, 0)])
    reached = set()
    while queue:
        p, q = queue.popleft()
        if (p, q) in reached:
            continue
        reached.add((p, q))
        if a.finals[p] != b.finals[q]:
            return False
        queue.extend(zip(a.edges[p], b.edges[q]))
    return True


def signed(w):
    return 'e+' in w or 'e-' in w


def composites(d, m):
    # Enumerate candidates from positives. No hidden parser evaluations.
    positive = {w for w, bit in d.items() if bit and w}
    pool = set()
    for w in positive:
        left = [v[:-len(w)] for v in positive if len(v)>len(w) and v.endswith(w)]
        for a in left:
            for b in left:
                x = a+b+w
                if len(x) <= LIMIT and x not in d and not m.predict(x):
                    pool.add(x)
    return pool


def check():
    assert __debug__
    payload = FILE.read_bytes()
    assert sha256(payload).hexdigest() == '07bac0e6b3952b43926d2f5fe4aba8cc7c06332eea69d6259c87bbdc0a689914'
    rows = list(map(json.loads, payload.splitlines()))
    assert len(rows) == 122
    tests = [workload(i) for i in ORDER]
    print('long input calls and bill', sum(map(len, tests)),
          sum(len(w)+1 for t in tests for w, _ in t))
    for r in rows:
        test = tests[r['index']]
        assert r['test'] == digest(test)
        m = Machine(**r['machine'])
        assert len(set(w for w,b in test)) == len(test) == 512
        assert min(len(w) for w,b in test) > LIMIT
        predictions = [m.finals[state(m,w)] for w,b in test]
        assert digest(predictions) == r['prediction']
        assert sum(int(v == b) for v,(w,b) in zip(predictions,test)) == r['correct']
        assert r['correct'] == r['true_positive'] + r['true_negative']
    by = {}
    for mode in ('live', 'direct', 'last', 'sham'):
        base = [r for r in rows if r['mode']==mode and 'path' not in r]
        by[mode] = base
        assert len(base) == 9
        print(mode, 'correct TP TN splits states',
              *[sum(r[k] for r in base) for k in ('correct','true_positive','true_negative')],
              sum(len(r['changes']) for r in base), sum(len(r['machine']['edges']) for r in base))
        print('totals', sum((Counter({k:v for k,v in r['stats'].items() if k!='peak_tests'})
                             for r in base), Counter()),
              'peak candidates', max(r['stats']['peak_tests'] for r in base))
        start, cpu = perf_counter(), process_time()
        history = []
        for j, r in enumerate(base):
            m, sample = acquire(mode, j, history)
            history.append(m)
            assert sample['observations'] == [tuple(t) for t in r['observations']]
            assert sample['stats'] == r['stats']
        print('including checks wall CPU', perf_counter()-start, process_time()-cpu)
        if mode not in ('live','sham'):
            continue
        paths = {tuple(r['path']):r for r in rows if r['mode']==mode and 'path' in r}
        assert all((i,j) in paths for i in range(9) for j in range(i+1,9))
        print('interventions',len(paths),sum(r['stats']['bill'] for r in paths.values()),
              'losses',[(path,r['gain']) for path,r in paths.items() if r['gain']<0])
        for path, r in paths.items():
            actual = base[path[-1]]
            extra = set(actual['machine']['suffixes']) - set(r['machine']['suffixes'])
            differs = actual['observations'] != r['observations']
            assert r['gain'] == actual['correct']-r['correct']
            assert r['survives'] == (differs and bool(extra) and r['gain'] >= 6)
            if r['survives']:
                assert len(path)==2
                assert all(path+(j,) in paths for j in range(path[-1]+1,9))
                print('edge',path,r['gain'],sorted(extra))
        branch = paths[0,1,8]
        assert paths[0,1]['survives'] and paths[1,8]['survives']
        assert branch['first'] is not None and branch['gain'] == 0
        same = equivalent(Machine(**branch['machine']), Machine(**base[8]['machine']))
        print('mediated',branch['first'],branch['gain'],'same language',same)
    gain = Counter()
    blind = Counter()
    for j, (actual, sham) in enumerate(zip(by['live'], by['sham'])):
        m = Machine(**actual['machine'])
        n = Machine(**sham['machine'])
        d = dict(actual['observations'])
        # The twin rejects signed exponents even if the real parser accepts.
        assert not any(bit and signed(w) for w,bit in d.items())
        for sign in '+-':
            assert state(m,'0e'+sign) == state(m,'0.'+sign)
        pool = composites(d,m)
        print(actual['parser'],actual['correct'],sham['correct'],len(pool),
              sum(1+len(w) for w in pool))
        if ORDER[j] in (1,2,3,4,5):
            assert all(d[v] for v in ('0','-0','0e0','0.0'))
            assert '0e-0' in pool and not d['0.-0']
            assert accepts(ORDER[j],'0e-0') and not accepts(ORDER[j],'0.-0')
        for w, bit in tests[j]:
            if bit and signed(w):
                blind[actual['parser']] += 1
                assert not m.predict(w)
            gain[bit,signed(w)] += int(n.predict(w)==bit) - int(m.predict(w)==bit)
    print('blind',blind,blind.total(),'sham gain by truth and sign',gain)
    assert blind.total()==833 and gain.total()==511 and gain[True,True]==554
    assert sum(r['correct'] for r in by['sham']) == 3992
    print('verified')


if __name__ == '__main__':
    check()
