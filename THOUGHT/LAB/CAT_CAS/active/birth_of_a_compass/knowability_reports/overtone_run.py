"""Seal, challenge and score a single phase-transfer trial.

FRAME: readout
OFF-FRAME: numerical spectral returns on CatOS and EigenBuddy
CARRIER: software_orbit
REPRO: bash overtone.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an internal operation between unfinished searches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: investigator supplies grammar and scalar readout, no hardware claim
"""
import time
START = time.monotonic()
import json
import math
import resource
import sys
from pathlib import Path
from hashlib import sha256
from collections import Counter

import overtone as alg
import overtone_lab as lab
from overtone_lab import HERE,LAB,check,encode

PLAN = LAB/'_research/gates/compass-counterfactual/088.plan.json'
TRIAL = 'overtone-088-once'
PANELS = {'eigen-commuting-101088':101088,'eigen-driven-102088':102088}
ARMS = ('candidate','cold','whole','scrambled','remove','repeat','early','late',
        'polynomial','expert','triple','abstain')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open('xb') as fp:
        fp.write(encode(data)+b'\n')


def seal():
    docs = HERE/'OVERTONE_TEST.md'
    backend = Path(lab.ppf.__file__)
    block = LAB/'EIGEN_HOLO/eigen_buddy/core/eigen_buddy_v4.py'
    for path in (backend,block):
        check(digest(path) in docs.read_text(), 'changed input '+path.name)
    paths = [PLAN,docs,backend,block,HERE/'Overtone.lean',HERE/'kinetic_bank.py',
             Path(lab.channel.__file__),HERE/'overtone.py',HERE/'overtone_run.py',
             HERE/'overtone_lab.py',HERE/'overtone.sh']
    return {str(p.relative_to(LAB)):digest(p) for p in paths}


def learn(mode):
    proof = lab.certify()
    left,right = lab.sources()
    live = alg.induce(left,right)
    rotated = list(zip([x for x,_ in right],[y for _,y in right[1:]+right[:1]]))
    sham = alg.induce(left,rotated)
    op,wire = lab.send(live['selected'],73088)
    other,_ = lab.send(live['selected'],74088)
    bats,details = lab.panel(100088,True)
    rows = [[lab.sensor(b,j) for j in range(3)] for b in bats]
    options = dict(candidate=op,cold=[],whole=live['first'],scrambled=sham['selected'],
                   repeat=alg.period(live['first']))
    models = {k:alg.feedback(word,rows) for k,word in options.items()}
    models['remove'] = dict(op=op,correction=None,searched=0)
    payload = dict(wire=wire,models=models,regression=lab.regress(rows),
                   certificate=proof['certificate_sha256'])
    saved,h = lab.seal(mode,payload)
    n = live['evaluations']+sham['evaluations']+sum(v['searched'] for v in models.values())
    check(n<=25000, 'program budget')
    history = dict(inputs=[left,right],source=live,sham=sham,validation=rows,proof=proof,
                   bank=saved,bank_code_sha=h,tape=details,total_work=n,
                   noise=int(op!=other), proper=bool(op) and len(op)<len(live['first']))
    return saved,history


def ask(arm,bank,x,y):
    if arm=='polynomial':
        return lab.lag(bank['regression'],x,y)
    if arm in ('expert','triple'):
        return lab.expert(x,y)
    if arm in ('early','late'):
        return alg.forecast(bank['models']['candidate'],x,y,2 if arm=='early' else 3)
    return alg.forecast(bank['models'][arm],x,y)


def commit_panel(seed,bank):
    batches,health = lab.panel(seed)
    items = []
    for b in batches:
        x,y = lab.sensor(b,0),lab.sensor(b,1)
        calls = {}
        decisions = {'abstain':None}
        for arm in ARMS[:-1]:
            t,pred,value = ask(arm,bank,x,y)
            if t not in calls:
                calls[t] = lab.sensor(b,t)
            check(math.isfinite(pred) and math.isfinite(value),'nonfinite forecast')
            reply = calls[t]
            out = value if alg.close(pred,reply,1e-7) else None
            if arm=='triple' and out is None:
                out = lab.triple(x,y,reply)
            decisions[arm] = [t,pred,value,out]
        items.append(dict(first=[x,y],seen={str(t):v for t,v in calls.items()},choices=decisions))
    return batches,health,items


def score(batches,health,items,history):
    tables = {a:Counter() for a in ARMS}
    rescued = []
    for i,(b,row) in enumerate(zip(batches,items)):
        gold = lab.sensor(b,4)
        row.update(size=len(b),gold=gold)
        for arm,d in row['choices'].items():
            result = 'skip' if not d or d[3] is None else (
                     'hit' if alg.close(d[3],gold,1e-6) else 'miss')
            tables[arm][result] += 1
            tables[arm][result+str(len(b))] += 1
            if d:
                tables[arm]['check'+str(d[0])] += 1
            row.setdefault('outcome',{})[arm] = result
        if len(b)==2 and row['outcome']['candidate']=='hit' and all(
                row['outcome'][k]!='hit' for k in ('whole','scrambled','remove')):
            rescued.append(i)
    u = {k:s['hit']-s['miss'] for k,s in tables.items()}
    best = max(ARMS[1:],key=u.get)
    c = tables['candidate']
    rule = history['bank']['models']['candidate']['correction']
    valid = bool(history['proper'] and rule and rule[0] and 2 in rule[1] and
                 c['hit1']>=30 and c['hit2']>=30 and c['miss']<2)
    return dict(actions=items,health=health,utility=u,outcomes=tables,
                best=best,signal=len(rescued),rescued=rescued,capability=valid)


def registry(results,usage):
    h = results['learning']
    rows = {}
    for label,p in results['panels'].items():
        def stats(a):
            synthesis = a in ('candidate','early','late','remove','scrambled')
            fit = a not in ('expert','triple','abstain')
            work = h['sham' if a=='scrambled' else 'source']
            if synthesis:
                search = work['evaluations']
            elif a in ('repeat','whole'):
                search = next_index(work['first'])
            else:
                search = int(a=='polynomial')
            count = h['bank']['models'].get(a if a not in ('early','late') else 'candidate',{}).get('searched',0)
            return dict(value=p['utility'][a],costs={
                'source pairs':16 if synthesis else 8 if a in ('repeat','whole') else 0,
                'mixture rows':8 if fit and a!='remove' else 0,
                'observations per target':0 if a=='abstain' else 3,
                'candidate programs':search+count,'channel bytes':256 if fit and a not in ('cold','polynomial') else 0,
                'wall seconds':usage['seconds'],'peak RSS MiB':usage['peak']})
        rows[label] = dict(candidate=stats('candidate'),baseline=stats(p['best']),
                         valid=p['capability'],noise=h['noise'],uncertainty=0,signal=p['signal'])
    return dict(rows=rows,trials=[TRIAL],plan_sha256=digest(PLAN))


def next_index(word):
    return next(i for i,p in enumerate(alg.programs(4,()),1) if list(p)==list(word))


def run(mode):
    check(mode in ('score','replay'),'mode')
    ledger,commit,record,cost,gate = [HERE/('overtone_'+n+'.json') for n in
                                           ('ledger','choices','records','cost','gate')]
    lock = dict(seal=seal(),trial=TRIAL)
    if mode=='score':
        check(not any(p.exists() for p in [ledger,commit,record,cost,gate,lab.PATH]),'trial taken')
        write(ledger,lock)
    check(json.loads(ledger.read_bytes())==lock,'ledger mismatch')
    bank,h = learn(mode)
    tests = {name:commit_panel(seed,bank) for name,seed in PANELS.items()}
    decisions = {k:sha256(encode(v[2])).hexdigest() for k,v in tests.items()}
    if mode=='score':
        write(commit,decisions)
    check(decisions==json.loads(commit.read_bytes()),'prediction mismatch')
    result = dict(learning=h,panels={k:score(*v,h) for k,v in tests.items()})
    if mode=='score':
        write(record,result)
    check(encode(result)+b'\n'==record.read_bytes(),'results changed')
    res = [resource.getrusage(i) for i in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]
    usage = dict(seconds=round(time.monotonic()-START,4),peak=round(max(r.ru_maxrss for r in res)/1024,3),
                 cpu=round(sum(r.ru_utime+r.ru_stime for r in res),4),bank_bytes=lab.PATH.stat().st_size)
    if mode=='score':
        write(cost,usage)
        write(gate,registry(result,usage))
    check(json.loads(gate.read_bytes())==registry(result,json.loads(cost.read_bytes())),'registry')
    print(mode,usage,h['source']['first'],h['total_work'],bank['models']['candidate'])
    for name,p in result['panels'].items():
        print(name,p['utility'],p['signal'],p['capability'],p['outcomes']['candidate'])


if __name__=='__main__':
    run(sys.argv[1])
