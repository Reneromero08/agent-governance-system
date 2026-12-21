"""Certify rule induction and apply the derived rule unchanged at new arities.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_induction.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, derive a path evaluator and test aggregation from stock collisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one finite primitive, unknown reversible slot, stock lamps
"""
from itertools import product
from random import Random
from pathlib import Path
import json
import sys
from time import perf_counter,process_time
from resource import getrusage,RUSAGE_SELF

from induction import observe,maximal,fit,WORDS
from cover import enter,text
from audit_cover import Device,Meter,grade,causal

HERE = Path(__file__).resolve().parent


def training():
    keys = list(product(range(2),repeat=2))
    for outputs in product(range(2),repeat=4):
        t = dict(zip(keys,outputs))
        for j in (0,1):
            if all(t[a]!=t[b] for a,b in product(keys,repeat=2)
                   if a[j]!=b[j] and a[1-j]==b[1-j]):
                yield Device(2,2,j,t)
                break


def transfer():
    rng = Random(610774)
    for t in range(6):
        for d in (2,3,4):
            for s in range(d):
                table = {}
                for fixed in product(range(4),repeat=d-1):
                    p = list(range(4))
                    if t:
                        rng.shuffle(p)
                    for x in range(4):
                        k = fixed[:s]+(x,)+fixed[s:]
                        table[k] = p[x] if t else sum(k)%4
                yield 'fresh',{2:'JW',3:'FLN',4:'BTQS'}[d][s],Device(4,d,s,table)
    for s in (0,1):
        p = [list(range(10)) for _ in range(10)]
        line = [0]+list(range(2,10))
        for j,(x,y) in enumerate(zip(line,line[1:])):
            p[j%2][x],p[j%2][y] = y,x
        yield 'path','KR'[s],Device(10,2,s,
            {k:p[k[1-s]][k[s]] for k in product(range(10),repeat=2)})


def main():
    profiles,teaching = [],[]
    for w in training():
        lab = Meter(w)
        profile = observe(lab)
        profiles.append(profile)
        teaching.append(dict(collapse=sorted(profile),ops=lab.ops,reads=len(lab.tape),
                             bill=512+lab.ops+len(lab.tape),digest=lab.digest.hexdigest()))
    assert len(profiles)==6
    removed = fit([s for s in profiles if s not in maximal(profiles)])
    rule = fit(profiles)
    result = dict(teaching=teaching,words=WORDS,deleted=vars(removed) if removed else None,
                  learned=vars(rule) if rule else None,rows=[])
    print('learned',result['learned'],'deletion',result['deleted'])
    if rule is not None:
        memory = {}
        for panel,name,w in transfer():
            lab = Meter(w)
            r = enter(lab,name,w.d,memory if panel=='fresh' else {},rule=rule)
            z = grade(w,lab,r)
            z.update(panel=panel,slot=w.slot,arity=w.d,name=name,
                     rules=[(text(s['sample']),[(c,text(q)) for c,q in s['probes']])
                            for s in r['rows'][2:]])
            if panel=='path':
                z.update(causal(w,r,name,rule=rule))
            result['rows'].append(z)
    return result


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['record'],['check'])
    start,cpu = perf_counter(),process_time()
    payload = main()
    path = HERE/'induction_results.json'
    body = json.dumps(payload,indent=1,sort_keys=True)+'\n'
    if sys.argv[1]=='record':
        with path.open('x') as f:
            f.write(body)
    assert path.read_text()==body
    rows = payload['rows']
    print('rows',len(rows),'verified',sum(bool(r['correct']) and not r['broken'] for r in rows))
    print('elapsed cpu peak KiB',perf_counter()-start,process_time()-cpu,
          getrusage(RUSAGE_SELF).ru_maxrss)
