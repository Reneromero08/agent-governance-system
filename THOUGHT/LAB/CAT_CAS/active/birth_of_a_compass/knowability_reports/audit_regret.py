"""One paired census and exact intervention checks. Keep the truth outside the learner.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_regret.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning the stopping point from reconstructed worlds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible experiments with priced references
"""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from resource import getrusage,RUSAGE_SELF
import sys
from time import perf_counter,process_time

from access import run
from audit_reference import Lab,geometry,verify,strict,load_law
from growth import mix
from regret import Student,physical

HERE = Path(__file__).resolve().parent
PLAN = HERE.parents[3]/'_research/gates/compass-counterfactual/001.plan.json'
STOCKS = 'abc'


def stream():
    sources = {6:Random(451871),8:Random(451872)}
    for t in range(96):
        for price,n in product((128,8192),(6,8)):
            w = []
            for _ in range(n):
                col = list(range(n))
                for _ in range(n//2-2):
                    a,b = sources[n].sample(range(n),2)
                    col[a],col[b] = col[b],col[a]
                w.append(col)
            yield ('six' if n==6 else 'eight')+str(price),t,price,w


def grade(lab,r,states,minimum):
    verify(lab,r,states,minimum)
    assert r['status']=='certified'
    return [physical(r),r['hash']]


def episode(w,price,law,learners):
    states,minimum = geometry(w,STOCKS)
    arms,info = {},{}
    for name,student in learners.items():
        lab = Lab(w,STOCKS)
        r,z = student.enter(lab,STOCKS,price)
        arms[name] = grade(lab,r,states,minimum)
        info[name] = z
        if name=='live':
            selected = r
    main = info['live']
    menu = main['menu']
    for name in info:
        assert info[name]['menu']==menu and info[name]['replay']==main['replay']
    sham = info.pop('sham')
    noise = abs(sham['choice']-main['choice'])
    assert arms.pop('sham')==arms['live']
    for i in range(len(menu)+1):
        lab = Lab(w,STOCKS)
        alt = run(lab,STOCKS,law,menu[:i])
        arms[str(i)] = grade(lab,alt,states,minimum)
        if menu:
            assert arms[str(i)]==main['replay'][i]
    for i in range(len(menu)+1,7):
        arms[str(i)] = arms[str(len(menu))]
    for name,z in info.items():
        assert arms[name]==arms[str(z['choice'])]
        del z['replay']
    for name,recipes,mode in [('prepay',[],'prepay'),
                              ('pairs',[mix(x,y) for x,y in product(STOCKS,repeat=2)],'defer')]:
        lab = Lab(w,STOCKS)
        arms[name] = grade(lab,run(lab,STOCKS,law,recipes,mode),states,minimum)
    depth = strict(w,STOCKS,states,selected,law,menu[:main['choice']])
    return dict(price=price,minimum=minimum,depth=depth,noise=noise,arms=arms,info=info,
                ablation=selected['ablation'],links=[s for s in selected['steps'] if 'strict' in s])


def bill(r,a):
    (reads,ops,paid,_),_ = r['arms'][a]
    return reads+ops+paid*r['price']+sum(r['info'].get(a,{}).get('meter',[])[:2])


def score(rows):
    pairs = dict(plan_sha256=sha256(PLAN.read_bytes()).hexdigest(),
                 trials=['online-price-replay'],rows={})
    for panel in json.loads(PLAN.read_text())['holdouts']:
        pool = [r for r in rows if r['panel']==panel]
        assert len(pool)==96
        totals = {a:sum(bill(r,a) for r in pool) for a in pool[0]['arms']}
        rival = min((a for a in totals if a!='live'),key=totals.get)
        print(panel,totals,rival,flush=True)

        def record(a):
            costs = {'max reads':max(r['arms'][a][0][0] for r in pool),
                     'max operations':max(r['arms'][a][0][1] for r in pool),
                     'max simulation units':max(sum(r['info'].get(a,{}).get('meter',[])[:2])
                                                for r in pool),
                     'history cells':max(r['info'].get(a,{}).get('cells',0) for r in pool)}
            return dict(value=totals[a]/96,costs=costs)
        pairs['rows'][panel] = dict(candidate=record('live'),baseline=record(rival),
             valid=True,uncertainty=0,noise=max(r['noise'] for r in pool),
             signal=max(0,totals['0']-totals['live'])/96)
    return pairs


def main(write):
    wall,cpu = perf_counter(),process_time()
    law = load_law()
    bits = json.loads((HERE/'role_law.json').read_text())['native']['fits'][0]
    learners = dict(live=Student(law,bits),pool=Student(law,bits,pool=True),
                    sham=Student(law,bits,reverse=True))
    path = HERE/'regret_stream.jsonl'
    rows = []
    with path.open('x' if write else 'r') as ledger:
        for panel,t,price,w in stream():
            row = dict(panel=panel,t=t,**episode(w,price,law,learners))
            line = json.dumps(row,sort_keys=True,separators=(',',':'))+'\n'
            if write:
                ledger.write(line)
                ledger.flush()
            else:
                assert ledger.readline()==line
            rows.append(row)
        if not write:
            assert not ledger.read()
    pairs = HERE/'regret_pairs.json'
    text = json.dumps(score(rows),sort_keys=True,indent=2)+'\n'
    if write:
        with pairs.open('x') as out:
            out.write(text)
    else:
        assert text==pairs.read_text()
    print('elapsed CPU peak-KiB',perf_counter()-wall,process_time()-cpu,
          getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['record'],['check'])
    main(sys.argv[1]=='record')
