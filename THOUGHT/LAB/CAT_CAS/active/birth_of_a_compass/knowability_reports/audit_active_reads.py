"""One census with sealed question histories before program grading.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_active_reads.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, choose observations from unresolved program behavior
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
import json
from resource import getrusage,RUSAGE_SELF
import sys
from time import monotonic,process_time
import numpy as np

from active_reads import Observer,menu,simulate,design
from active_oracle import observe,grade
from audit_relevance import ROOT,preflight as previous
from audit_graft import seal
from audit_vantage import envelope,open_record,digest,transition

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/042.plan.json'
PIN = '303117ec40f88b66f552acacfc1ef5be33262dc07bc1f42aacd1ee7f2cc6869e'
KIND = 'compass.active_reads.v1'
RIVALS = ('entropy','collision','minimax','static','random','donor')
ARMS = ('live',*RIVALS,'swap','rename')


def preflight():
    assert __debug__ and digest(PLAN.read_bytes())==PIN
    assert digest((ROOT/'ACTIVE_READS_TEST.md').read_bytes())=='e381c153fe759e3e35713987aad6adf065e64c393e0271dbc646e83928887bc1'
    previous()
    return json.loads(PLAN.read_bytes())


def ask(keys,x,m):
    static = design(m)
    random = np.random.default_rng(120243).permutation(128)[:8].tolist()
    pupil,negative = Observer(m),Observer(255-m)
    trials = {}
    for k in keys:
        rows = []
        for j in range(81):
            r = {}
            for a in ('live','entropy','collision','minimax','static','random','rename'):
                path = static if a=='static' else random if a=='random' else ()
                r[a] = observe(negative if a=='rename' else pupil,x,k,j,a,path)
            assert r['live']==r['rename']
            rows.append(r)
        for j,r in enumerate(rows):
            other = [t[0] for t in rows[(j+1)%81]['live']['trace']]
            schedule = other+[q for q in static if q not in other]
            r['donor'] = observe(pupil,x,k,j,'donor',schedule[:8])
            r['swap'] = observe(pupil,x,k,j,'swap',other)
        trials[k] = rows
        print(k,'sealed decisions ready',flush=True)
    return dict(trials=trials,static=static,random=random,behavior_count=len(m),
                menu_pin=digest(x.tobytes()),behavior_pin=digest(m.tobytes()))


def total(rows,a,programs,nq):
    items = [r[a] for r in rows]
    n = [len(t['trace']) for t in items]
    success = sum(t['credit']>0 for t in items)
    wrong = sum(t['answer'] is not None for t in items)-success
    costs = dict(paid=sum(n),per_case=max(n),programs=programs,
                 simulated_cells=programs*nq,decisions=sum(n))
    return dict(success=success,wrong=wrong,value=sum(t['credit'] for t in items),costs=costs)


def witnesses(rows):
    found = []
    for j,row in enumerate(rows):
        a = row['live']['trace']
        b = rows[(j+1)%81]['live']['trace']
        if (min(len(a),len(b))>=2 and a[0][0]==b[0][0] and a[0][1]!=b[0][1]
                and a[1][0]!=b[1][0] and row['live']['credit']>row['donor']['credit']):
            found.append(j)
    return found


def tally(plan,trials,groups):
    summary,pairs = {},{}
    for k,g in trials.items():
        arms = {a:total(g,a,sum(map(len,groups)),128) for a in ARMS}
        for r in arms.values():
            assert all(r['costs'][q]<=n for q,n in plan['caps'].items())
        best = max(RIVALS,key=lambda a:arms[a]['value'])
        w = witnesses(g)
        live = arms['live']
        drift = {a:live['value']-r['value'] for a,r in arms.items()}
        cap = bool(w) and live['success']>=65 and not live['wrong'] and min(drift['static'],drift['donor'])>=9
        summary[k] = dict(arms=arms,best=best,witnesses=w,capability=cap,delta=drift)
        def result(r):
            return {p:r[p] for p in ('value','costs')}
        pairs[k] = dict(candidate=result(live),baseline=result(arms[best]),
                        signal=max(0,drift['donor']),noise=0,uncertainty=0,
                        valid=cap and not arms[best]['wrong'])
        print(k,cap,best,{a:(r['value'],r['success'],r['wrong']) for a,r in arms.items()},flush=True)
    return dict(summary=summary,trials=trials),dict(plan_sha256=PIN,rows=pairs,trials=['two-read'])


def main(record):
    plan = preflight()
    wall,start = monotonic(),process_time()
    x = menu()
    m,groups = simulate(x)
    build = process_time()
    obj = ask(plan['holdouts'],x,m)
    obj['answers'] = {str(i):dict(code=groups[i][0],aliases=len(groups[i]))
                      for rows in obj['trials'].values() for row in rows for t in row.values()
                      if (i:=t['answer']) is not None}
    raw = envelope(KIND,obj,[transition({},obj,'project',0)],'freeze paid transcripts and byte programs')
    seal('active_reads.holo',raw,record)
    restored = open_record(raw,digest(raw),KIND)
    assert restored==obj
    trials = restored['trials']
    ready = process_time()
    grade(trials,groups)
    ledger,pairs = tally(plan,trials,groups)
    for name,data in [('ledger',ledger),('pairs',pairs)]:
        seal('active_reads_'+name+'.json',(json.dumps(data,sort_keys=True,separators=(',',':'))+'\n').encode(),record)
    print('behaviors',len(m),'build CPU',build-start,'ask and seal CPU',ready-build,
          'grade CPU',process_time()-ready,'wall',monotonic()-wall,'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert sys.argv[1:] in (['record'],['check'])
    main(sys.argv[1]=='record')
