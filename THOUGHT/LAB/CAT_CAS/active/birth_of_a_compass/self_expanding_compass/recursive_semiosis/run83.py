"""Execute sealed plans on identical fresh machines.

FRAME: bridge
CONSTRUCTION INPUTS: visible rows, inherited calibration, goal, two local readings, supplied law prior
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run83.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, select experiments by attainable repairs after failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from collections import Counter
from hashlib import sha256
import json
import sys
from run82 import HERE, save, scene, check
from reader83 import choose, FAIL

PLAN = HERE.parents[4]/"_research/gates/compass-semiosis/006.plan.json"
BANKS = dict(six83=(782000,256,6),twelve83=(783000,256,12),null83=(795000,64,6))
ARMS = ("teach","endpoint","greedy","inherited","fixed","erased")


def panel(fit,start,size,n,independent):
    c, trace = Counter(), []
    for seed in range(start,start+size):
        world, order = scene(seed)
        x = order[0]
        rows = [(z,world[z]) for z in order if (z^x).bit_count()!=1][:n]
        decisions = list(choose(rows,fit,independent))
        for t,g,scale,plans,first in decisions:
            a,e,m = first[:3]
            A,E,M = plans[a],plans[e],plans[m]
            strict = A.p<M.p and A.pair<E.pair and A.value>E.value
            check(A.value>=E.value and E.pair>=A.pair)
            c.update(goals=1,strict=int(strict),outside=int(A.pair<E.pair),
                     lower=int(A.p<M.p),positive=int(A.value>E.pair),
                     unique=int(sum(z.value==A.value for z in plans)==1),
                     expected_edge=(A.value-E.value)/scale,
                     expected_pair=(A.value-E.pair)/scale)
            def reply(i):
                y = world[x^(1<<i)]
                return 2*(world[x][t]^y[t])+(world[x][g]^y[g])
            results = []
            for k,(arm,i) in enumerate(zip(ARMS,first,strict=True)):
                h = reply(i)
                z = plans[i]
                b = i if h==2 else z.partner if k>=4 else z.follow[FAIL.index(h)]
                check((h==2)==(i==b))
                win = int(reply(b)==2)
                results.append([i,h,b,win])
                c[arm] += win
                c["first_"+arm] += int(h==2)
                c["predicted_"+arm] += (z.pair if k>=4 else z.value)/scale
                c["gain_"+arm] += int(results[0][3]>win)
                c["harm_"+arm] += int(results[0][3]<win)
            if strict:
                _,h,b,win = results[0]
                delta = win-results[1][3]
                c.update(strict_failed=int(h!=2),strict_rescue=int(h!=2 and win),
                         strict_gain=int(delta>0),strict_harm=int(delta<0),
                         strict_rescue_gain=int(h!=2 and delta>0),
                         strict_witness=int(h!=2 and delta>0 and not results[5][3]))
            trace.append([seed,t,g,int(strict),results])
    return c,trace


def record(total, n, inherited=False):
    return dict(value=total,costs={"visible rows":n,"sandbox tests":7680,
                "terminal flips":7680,"inherited training flips":2048 if inherited else 0})


if __name__=="__main__":
    from pathlib import Path
    mode = sys.argv[1]
    raw = (HERE/"fit81.json").read_bytes()
    if mode=="record":
        raw = Path(sys.argv[2]).read_bytes()+b"\n"
        check(raw==(HERE/"fit81.json").read_bytes())
    fit = json.loads(raw)["full"]
    results, logs, pairs = {}, {}, {}
    for name,args in BANKS.items():
        results[name],logs[name] = panel(fit,*args,name=="null83")
        print(name,dict(results[name]),flush=True)
    for name in ("six83","twelve83"):
        v = results[name]
        n = BANKS[name][2]
        check(v["goals"]==7680)
        rival = max(ARMS[1:5],key=v.get)
        pairs[name] = dict(candidate=record(v["teach"],n),
                           baseline=record(v[rival],n,rival=="inherited"),
                           signal=max(0,v["teach"]-v["endpoint"]),
                           noise=results["null83"]["positive"],valid=v["strict"]>0,uncertainty=0)
    save(mode,"traces83.json",logs)
    save(mode,"counts83.json",results)
    save(mode,"pairs83.json",dict(plan_sha256=sha256(PLAN.read_bytes()).hexdigest(),
                                  trials=["frozen83"],rows=pairs))
