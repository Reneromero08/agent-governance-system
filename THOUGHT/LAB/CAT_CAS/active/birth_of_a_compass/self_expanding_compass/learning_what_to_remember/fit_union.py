"""Induce a short decision program and choose its order by simulated outcomes.

FRAME: bridge
CONSTRUCTION INPUTS: unknown success bits, search grammar and fresh virtual openings
VERIFICATION INPUTS: policy counterexamples and independently assessed held-out worlds
CARRIER: catalytic_tape
REPRO: python -B run_union.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, combine independent generators by searching for counterexamples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: three supplied proposal procedures and a bounded two-error game
"""
from itertools import product
from evidence import check,ident
from fit_preimage import virtual,evaluate
from combine_queries import inspect_one,Strategy
from capacity_grammar import prices
from build_query import Bank


def compose():
    safe = []
    failures = []
    for code in product(range(3),repeat=5):
        a,b,c,d,e = code
        for good in product((0,1),repeat=3):
            action = b if good[a] else d if good[c] else e
            if any(good) and not good[action]:
                failures.append((code,good))
                break
        else:
            safe.append(code)
    return safe,failures


def learn(reader,wave):
    safe,failures = compose()
    values = {p:[0]*6 for p in safe}
    pool = virtual(reader,143610791,72)[0]
    logs = []
    for n,k,log,rows in pool:
        m = Bank(reader,n,rows)
        used = set(dict(log))
        plans = []
        for arm in range(3):
            failure,cost = inspect_one(reader,wave,m,arm,used,k)
            driver = Strategy(reader,wave,m,arm,k)
            ok,solved,neg,tree = evaluate(driver,m.start,used,k)
            check(ok==(failure is None),'Inconsistent inspection')
            plans.append((ok,solved,neg,cost,ident(tree),failure))
        logs.append(plans)
        mass = sum(w*x.bit_count() for w,x in zip(prices(m.rec,k)[1:],m.start,strict=True))
        for p in safe:
            a,b,c,d,e = p
            bill = [plans[a][3]]
            if plans[a][0]:
                arm = b
            else:
                bill.append(plans[c][3])
                arm = d if plans[c][0] else e
            ok,solved,neg = plans[arm][:3]
            check(ok==max(w[0] for w in plans),'Wrong union')
            item = [ok,1000000*solved//mass,-sum(sum(r[1:3]) for r in bill),
                    -sum(r[0] for r in bill),-len(bill),1000000*neg//mass]
            values[p] = [x+y for x,y in zip(values[p],item,strict=True)]
    best = max(safe,key=values.get)
    print('eligible',len(safe),'winner',best,values[best],flush=True)
    return list(best),dict(model=ident(reader),failures=failures,programs=sorted(values.items()),
                           roots=pool,simulations=logs,value=values[best])
