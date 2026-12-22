"""Independent sealed trace, cost, substitution and retained evidence checks.

FRAME: readout
OFF-FRAME: blind calibration of text service lengths from byte strings
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_pleat.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turning successful predictions into experiments against their assumptions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

import json
from base64 import b64decode
from zlib import decompress
import binascii
import textwrap

from audit_vantage import ROOT, pack, digest, open_record
from pleat import run, menu, ARMS
from pleat_bench import workload, privileged


KIND = 'compass.pleat.v1'


def unpack(raw):
    packed = open_record(raw,digest(raw),KIND)
    return json.loads(decompress(b64decode(packed['payload'],validate=True)))


def reference(name,j):
    if name=='quoted':
        table = [65,9,61,95]
        return lambda s:len(binascii.b2a_qp(bytes(table[int(c)] for c in s),
                                          quotetabs=j%2,header=j//2))
    assert name=='wrap'
    wrapper = textwrap.TextWrapper(width=[8,16,24,32][j])
    return lambda s:len(wrapper.fill(''.join('a -b'[int(c)] for c in s)))


def evaluator(m):
    step = [{str(a):(q,d) for a,(q,d) in enumerate(row)} for row in m['rows']]
    def price(w):
        cost = m['start']
        q = 0
        for c in w:
            q,bill = step[q][c]
            cost += bill
        return cost
    return price


def stale(trace,meter):
    rounds = trace['checkpoints']
    queries = [w for w,_ in trace['memo']]
    tests, work, longest, streak = [],0,0,0
    for j in range(1,len(rounds)-1):
        earlier, now, after = rounds[j-1:j+2]
        assert earlier['failure'] and now['failure']
        assert earlier['splits'] < now['splits'] < after['splits']
        sizes = [len(x['model']['reps']) for x in (earlier,now,after)]
        assert sizes[0]<sizes[1]<sizes[2]
        taken = set(queries[:now['start']])
        batch = []
        for t in menu(earlier['model'],'live',None):
            if t not in taken:
                batch.append(t)
                taken.add(t)
                if len(batch)==32:
                    break
        price = evaluator(now['model'])
        wrong = [i for i,t in enumerate(batch) if meter(t)!=price(t)]
        work += len(batch)
        first = now['end']-now['start']
        passed = len(batch)==32 and not wrong and first<=32
        streak = streak+1 if passed else 0
        longest = max(longest, streak)
        tests.append(dict(round=j, sizes=sizes, new=first, stale=len(batch),
                          failures=wrong, pin=digest(pack(batch)),passed=passed))
    return tests,work,longest


def inspect(t,arm,meter,words,answers):
    memo = t['memo']
    cache = dict(reversed(memo))
    assert len(cache)==len(memo)<=3072
    assert all(len(w)<=256 and meter(w)==v for w,v in memo)
    rebuilt = run(cache.__getitem__,arm)
    final_price = evaluator(rebuilt['model'])
    outputs = list(map(final_price,words))
    assert outputs==t['forecast']
    assert rebuilt=={k:v for k,v in t.items() if k!='forecast'}
    for w,i,u,v,tail,x,y,end in t['splits']:
        prior = dict(memo[:end])
        assert w in prior and tail==w[i+1:] and u[-1]==w[i] and tail
        assert prior[u+tail]-prior[u]==x!=y==prior[v+tail]-prior[v]
    previous = 0
    for r in t['checkpoints']:
        start,end = r['start'],r['end']
        assert previous<=start<=end<=min(len(memo),start+128)
        check = evaluator(r['model'])
        assert all(check(w)==v for w,v in memo[:start])
        failures = [w for w,v in memo[start:end] if check(w)!=v]
        if r['failure'] is not None:
            assert failures==[r['failure']]==[memo[end-1][0]]
        else:
            assert not failures
        previous = end
    tests,work,chain = stale(t,meter) if arm=='live' else ([],0,0)
    misses = sum(p!=v for p,v in zip(outputs,answers,strict=True))
    costs = dict(calibration=len(memo),symbols=sum(map(len,cache)),
                 deployment=len(answers),corrections=misses)
    return dict(costs=costs, value=misses+len(memo), size=len(pack(t['model'])),
                checkpoints=len(t['checkpoints']), broken=sum(bool(r['failure']) for r in t['checkpoints']),
                last_size=len(t['model']['reps']), splits=len(t['splits']), limit=t['reason'],
                chain=chain, stale=tests, extra=work,
                unfitted=sum(final_price(w)!=v for w,v in memo))


def verify(data):
    out = {}
    for name,rows in data.items():
        assert len(rows)==4
        out[name] = []
        for j,row in enumerate(rows):
            exclude = {w for t in row['traces'].values() for w,_ in t['memo']}
            words = workload(name,j,exclude)
            assert digest(pack(words))==row['workload'] and not set(words)&exclude
            meter = reference(name,j)
            answers = [meter(w) for w in words]
            scores = {a:inspect(row['traces'][a],a,meter,words,answers) for a in ARMS}
            scores['direct'] = dict(value=len(words),costs=dict(calibration=0,
                 symbols=0,deployment=len(words),corrections=len(words)))
            out[name].append(dict(scores=scores, privileged=privileged(name,j,words),
                                  target=digest(pack(answers))))
    return out


if __name__=='__main__':
    assert __debug__
    raw = (ROOT/'pleat.holo').read_bytes()
    ledger = verify(unpack(raw))
    assert ledger==json.loads((ROOT/'pleat_ledger.json').read_bytes())
    print('retained evidence, exact recompilation and deployment verified',digest(raw))
