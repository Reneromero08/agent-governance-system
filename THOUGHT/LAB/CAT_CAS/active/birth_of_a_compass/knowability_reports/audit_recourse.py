"""Freeze discovery and intervention histories separately from external scoring.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_recourse.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discover and reuse certified substitutions of the observer's own experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
import json
import sys
from time import process_time,monotonic
from resource import RUSAGE_SELF,getrusage

from audit_aftermath import ROOT,preflight as parent,open_record,digest,transition,envelope,seal
from active_reads import simulate
from aftermath_tasks import observe as practice
from recourse_tasks import observe,menu,grade
from recourse import Space,Researcher,lab,mask,invent
from recourse_proof import check

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/044.plan.json'
PIN = '6187e644782e0a59e4d45680bbb9fb9c7ad5f8c309ead46b6e0a3fe9786837d8'
PRIOR = 'a383ae4d1d8b5e61cd16703d3cdc3b75877d5cfd9469d1a6ba0df59fcc8990f7'
RIVALS = ['parent','filter','direct','entropy','collision']


def preflight():
    assert __debug__ and digest(PLAN.read_bytes())==PIN
    old = parent()
    for name,pin in {
        'RECOURSE_TEST.md':'08e8da5379930dea37ee8121495c37625efbc3c8621bd4fd1cb6a5ffd787a340',
        'aftermath.py':'e775c4bee5dd43b430ad0c21c8a34313977c0cb572f09e364033fb87cc134f90',
        'aftermath_tasks.py':'5421e805cce40dd24c1e5fd3abc6a264b2cb6a38f38f42eca3a7070f9093e83a',
        'audit_aftermath.py':'1ed3f5bdb5a5e7e21528341146029341d7dff0cb4e2e8ffef99b7b4901486ebe'
    }.items():
        assert digest((ROOT/name).read_bytes())==pin
    tree = open_record((ROOT/'aftermath_policy.holo').read_bytes(),PRIOR,'compass.aftermath.policy')
    return json.loads(PLAN.read_bytes()),old['holdouts'],tree['rules']['live']


def store(name,obj,record):
    kind = 'compass.recourse.'+name
    raw = envelope(kind,obj,[transition({},obj,'project',0)],'freeze '+name)
    seal('recourse_'+name+'.holo',raw,record)
    restored = open_record(raw,digest(raw),kind)
    assert restored==json.loads(json.dumps(obj))
    return restored


def rehearse(env,block):
    book,rows = [],{}
    for k,(x,space) in env.items():
        rows[k] = [practice(Researcher(space,book,True,block),k,j,'live',x) for j in range(81)]
    paid = sum(len(t['trace']) for g in rows.values() for t in g)
    assert paid<=1296 and len(book)<=12
    return dict(book=book,rows=rows,paid=paid,masks=[mask(t) for t in book])


def dependencies(runs):
    live = runs['live']
    events,edges = [],[]
    for k,rows in live['rows'].items():
        for j,t in enumerate(rows):
            for step,(_,moves,before,after,_) in enumerate(t['steps']):
                for i in range(before,after):
                    f = next(m[3] for m in moves if m[0]==i)
                    alone = invent(tuple(f))
                    events.append(dict(key=k,case=j,step=step,trigger=f,alone=list(alone)))
    assert len(events)==len(live['book'])
    for b,event in enumerate(events):
        k,j,h = event['key'],event['case'],event['step']
        t = live['rows'][k][j]
        for a in range(b):
            ma,mb = live['masks'][a],live['masks'][b]
            ko = runs['drop'+str(a)]
            other = ko['rows'][k][j]
            gone = all(mb & ~v for v in ko['masks']+runs['off']['masks'])
            independent = bool(ma & ~mb and mb & ~ma)
            different = h>0 and t['steps'][h-1][4] not in {s[4] for s in other['steps']}
            changed = [i for i in range(min(h,len(other['steps'])))
                       if any(m[0]==a for m in t['steps'][i][1])
                       and t['trace'][i][0]!=other['trace'][i][0]
                       and t['steps'][i][4]!=other['steps'][i][4]]
            edges.append(dict(a=a,b=b,gone=gone,incomparable=independent,different=different,
                              changed=changed,passed=bool(gone and independent and different and changed)))
    return dict(events=events,edges=edges)


def learn(old,tree,record):
    env = {}
    for k in old:
        x = menu(k)
        env[k] = x,Space(simulate(x)[0],tree)
    runs = {'live':rehearse(env,())}
    book = runs['live']['book']
    print('rehearsal complete',flush=True)
    runs['off'] = rehearse(env,'all')
    for i,r in enumerate(book):
        runs['drop'+str(i)] = rehearse(env,(mask(r),))
    union = list(dict.fromkeys(t for run in runs.values() for t in run['book']))
    cert = check(union)
    obj = dict(runs=runs,relations=dependencies(runs),certificate=cert,proof_order=union,
               comparisons=sum(w for _,w in lab()))
    return store('discovery',obj,record)


def transfer(k,tree,book):
    x = menu(k)
    m,groups = simulate(x)
    space,neg = Space(m,tree),Space(255-m,tree)
    rows,answers = [],{}
    for j in range(81):
        row = {}
        for a in ['live',*RIVALS,'rename']+['drop'+str(i) for i in range(len(book))]:
            block = (mask(book[int(a[4:])]),) if a.startswith('drop') else ()
            obs = Researcher(neg if a=='rename' else space,book,False,block,a if a in RIVALS else 'live')
            item = observe(obs,k,j,a,x)
            b = item['answer']
            if b is not None:
                answers[str(b)] = groups[b][0]
            row[a] = item
        assert row['live']==row['rename']
        rows.append(row)
    print(k,'paid transcripts ready',flush=True)
    return dict(rows=rows,answers=answers,matrix=digest(m.tobytes()),n=len(m))


def tally(plan,discovery,data):
    summary,pairs = {},{}
    live = discovery['runs']['live']
    chains = [(e['a'],e['b']) for e in discovery['relations']['edges'] if e['passed']]
    for k,d in data.items():
        rows = d['rows']
        arms = {}
        for a in rows[0]:
            ts = [r[a] for r in rows]
            ns = [len(t['trace']) for t in ts]
            costs = dict(paid=sum(ns),per_case=max(ns),programs=26880,simulated_cells=3440640,
                         rehearsal_reads=live['paid'] if a not in RIVALS else 0,
                         laws=len(live['book']) if a not in RIVALS else 0)
            assert all(costs[q]<=n for q,n in plan['caps'].items())
            arms[a] = dict(value=sum(t['credit'] for t in ts),costs=costs,
                           exact=sum(t['credit']>0 for t in ts),
                           wrong=sum(t['answer'] is not None and not t['credit'] for t in ts),
                           edits=sum(len(s[1]) for t in ts for s in t['steps']))
        best = max(RIVALS,key=lambda a:arms[a]['value'])
        delta = {a:arms['live']['value']-r['value'] for a,r in arms.items()}
        chains = [(a,b) for a,b in chains if delta['drop'+str(b)]>=1]
        summary[k] = dict(arms=arms,best=best,delta=delta)
        def price(a):
            return {key:arms[a][key] for key in ('value','costs')}
        pairs[k] = dict(candidate=price('live'),baseline=price(best),signal=max(0,delta['parent']),
                        noise=0,uncertainty=0,valid=False)
        print(k,best,delta,flush=True)
    for k,s in summary.items():
        r = s['arms']['live']
        pairs[k]['valid'] = bool(chains and r['edits'] and not r['wrong'] and not s['arms'][s['best']]['wrong'])
    return (dict(summary=summary,chains=chains,trials=data),
            dict(plan_sha256=PIN,rows=pairs,trials=['recourse']))


def main(record):
    plan,old,tree = preflight()
    t0,w = process_time(),monotonic()
    discovery = learn(old,tree,record)
    t1 = process_time()
    book = [tuple(r) for r in discovery['runs']['live']['book']]
    data = store('transfer',{k:transfer(k,tree,book) for k in plan['holdouts']},record)
    t2 = process_time()
    for k,d in data.items():
        grade(k,d['rows'],d['answers'])
    ledger,pairs = tally(plan,discovery,data)
    for name,obj in [('ledger',ledger),('pairs',pairs)]:
        seal('recourse_'+name+'.json',(json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n').encode(),record)
    print('rehearsal CPU',t1-t0,'transfer CPU',t2-t1,'grading CPU',process_time()-t2,
          'elapsed',monotonic()-w,'KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert sys.argv[1:] in (['record'],['check'])
    main(sys.argv[1]=='record')
