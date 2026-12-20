"""Score all precommitted branches on identical reset worlds.

FRAME: bridge
CONSTRUCTION INPUTS: visible rows, inherited calibration, goal, two local readings, supplied law prior
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run82.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise action rankings after a failed experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from grade80 import scene, check
from reader82 import plans

HERE = Path(__file__).resolve().parent
PLAN = HERE.parents[4]/"_research/gates/compass-semiosis/005.plan.json"
BANKS = dict(six82=(780000,256,6,False), twelve82=(781000,256,12,False),
             null82=(794000,64,6,True), stress82=(794000,64,6,False))
ARMS = ("runner","static","binary","detail")


def panel(table, start, size, n, independent):
    totals, log = Counter(), []
    for seed in range(start,start+size):
        world, order = scene(seed)
        x = order[0]
        rows = [(z,world[z]) for z in order if (z^x).bit_count()!=1][:n]
        decisions = list(plans(rows,table,independent))
        for t,g,a,r,s,b,d,gap in decisions:
            def response(i):
                y = world[x ^ (1<<i)]
                return 2*(y[t]^world[x][t]) + (y[g]^world[x][g])
            h = response(a)
            choices = [a]*4 if h==2 else [r,s,b,d[h]]
            check(gap >= 0 and (h==2 or a not in choices))
            wins = [response(i)==2 for i in choices]
            totals.update(goals=1, first=int(h==2), positive=int(gap>0),
                          expected=float(gap), null_changes=int(s!=b or any(i!=s for i in d.values())))
            for arm,i,win in zip(ARMS,choices,wins,strict=True):
                totals[arm] += int(win)
                totals["changed_"+arm] += int(i!=choices[-1])
                totals["gain_"+arm] += int(wins[-1] and not win)
                totals["harm_"+arm] += int(win and not wins[-1])
            log.append([seed,t,g,a,h,r,s,b,*d.values(),int(gap>0),*map(int,wins)])
    return totals,log


def record(value, n):
    return dict(value=value,costs={"visible rows":n,"sandbox tests":7680,
                "terminal flips":7680,"inherited training flips":2048})


def save(mode, name, data):
    path = HERE/name
    raw = (json.dumps(data,sort_keys=True,separators=(",",":"))+"\n").encode()
    if mode=="record" and not path.exists():
        with path.open("xb") as out:
            out.write(raw)
    check(path.read_bytes()==raw)


if __name__=="__main__":
    mode = sys.argv[1]
    fit = (HERE/"fit81.json").read_bytes()
    if mode=="record":
        fit = Path(sys.argv[2]).read_bytes()+b"\n"
        check(fit==(HERE/"fit81.json").read_bytes())
    table = json.loads(fit)["full"]
    results, logs, pairs = {}, {}, {}
    for name, args in BANKS.items():
        results[name],logs[name] = panel(table,*args)
        print(name,dict(results[name]),flush=True)
    for name in ("six82","twelve82"):
        v = results[name]
        n = BANKS[name][2]
        check(v["goals"]==7680)
        pairs[name] = dict(candidate=record(v["detail"],n),
                           baseline=record(max(v[a] for a in ARMS[:-1]),n),
                           signal=max(0,v["detail"]-v["static"]),
                           noise=results["null82"]["null_changes"],valid=True,uncertainty=0)
    save(mode,"traces82.json",logs)
    save(mode,"counts82.json",results)
    save(mode,"pairs82.json",dict(plan_sha256=sha256(PLAN.read_bytes()).hexdigest(),
                                  trials=["frozen82"],rows=pairs))
