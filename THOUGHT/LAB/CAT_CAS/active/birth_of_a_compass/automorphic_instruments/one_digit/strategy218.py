"""Seal two one-fit rescue arms and every selective product choice before comparison.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh strategy218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from functools import partial
from unittest.mock import patch

from band218 import CEILING, check, committed, finish, options, pins, require, routed
from choose188 import blind_map
from curve216 import interval
from rules218 import select
import cost206
import forecast212
import geometry200 as meter
import jump216
import queue216
import score212

PANELS = ("initial", "queue", "midpoint", "vertex")
INPUTS = ("eleven","edges","search","predictions","extension","sparse","selection","queue","policy")
SRC = ("strategy218.py","rules218.py","curve216.py","EdgeGuard.lean","EdgeWindow.lean","cost206.py",
       "score212.py","forecast212.py","geometry200.py",*jump216.SRC,*(k+".json" for k in INPUTS))
WIDTH = Q(1,100)
vertex = jump216.vertex


def location(steps, arm):
    require(arm in PANELS[2:], "Unknown center")
    z = steps[-3:]
    ends = [Q(v["fit"]["wide"]["r"]) for v in z]
    dx = [x-Q(v["fit"]["global_r"]) for x,v in zip(ends,z,strict=True)]
    a,b,c = [Q(v["fit"]["wide"]["defect"]) for v in z]
    D,d,x = a-2*b+c,dx[-1],ends[-1]
    if not (a>b>c and D>0 and all(t*d>0 and abs(abs(t)-WIDTH)<=Q(1,10**7) for t in dx)):
        return None
    h = (b-c)/D-Q(1,2)
    if h<=0:
        return None
    l,u = interval(h,Q(1,40))
    left,right = sorted([x+l*d,x+u*d])
    if arm=="vertex":
        with patch.object(jump216,"CEILING",CEILING):
            original = vertex(steps)
        if not original:
            return None
        center = original["center"]
        require(center==float(x+h*d) and Q(original["step"])==h, "Vertex drift")
    else:
        center = float((left+right)/2)
        if 10*h>=89 or not 8<=center<=CEILING or max(Q(center)-left,right-Q(center))>=WIDTH:
            return None
    return dict(step=str(h),difference=str(D),center=center,dx=str(d),end=str(x),
                low=str(left),high=str(right))


def paths(data,i):
    edge, = (v for v in data["edges"]["trace"] if v["packet"]==i)
    trials, = (v["tries"] for v in data["queue"]["trials"] if v["packet"]==i)
    trace = []
    if edge["start"] is not None:
        parent = data["search"]["logs"][i][1]["tested"][edge["start"]]
        trace.append([parent,*edge["steps"]])
    return trace+[v["steps"] for v in trials]


def rescue(data,args,arm):
    packets = data["eleven"]["packets"]
    jobs = [(i,packets[i],paths(data,i)) for i in data["queue"]["unresolved"]]
    propose = partial(location,arm=arm)
    with routed(jump216),patch.multiple(jump216,routed=routed,vertex=propose):
        trials,add,cost = jump216.generate(jobs,packets,data["policy"]["table"],args)
    for (i,_,records),t in zip(jobs,trials,strict=True):
        j = jump216.exhausted(records)
        exhausted = [k for k,z in enumerate(records) if len(z)==9 and all(
                     r["alarms"]==["edge"] for r in z)]
        eligible = [k for k in exhausted if propose(records[k]) is not None]
        expected = propose(records[j]) if j is not None else None
        require((t["packet"],t["path"],t["proposal"])==(i,j,expected),"Selection changed")
        require(len(t["steps"])==int(expected is not None),"Call count")
        t.update(exhausted=exhausted,eligible_paths=eligible)
    require([v["packet"] for v in add]==[t["packet"] for t in trials if t["accepted"]],"Missing forecast")
    unresolved = [t["packet"] for t in trials if not t["accepted"]]
    return dict(trials=trials,additions=add,unresolved=unresolved,cost=cost)


def costs(data,arms):
    queue = data["queue"]
    require([t["packet"] for t in queue["trials"]]==data["edges"]["remaining"],"Omitted packet")
    with routed(cost206,forecast212,score212,queue216,meter):
        old = score212.cost(data["search"],data["eleven"]["packets"],data["predictions"]["rows"]["fixed"])
        for t in queue["trials"]:
            queue216.verify(t,data["search"]["logs"][t["packet"]])
        rows = [v for t in queue["trials"] for v in t["tries"]]
        def extra(steps):
            zero = {k:0 for k in old["total"]}
            return meter.add([zero,*[meter.bill({20},{"20":t["fit"]["wide"]},[],1) for t in steps]])
        q = extra([z for v in rows for z in v["steps"]])
        total = meter.add([old["total"],q])
        result = dict(sweeps_only=old["before"],initial=old["total"],queue_candidates=len(rows),
                      queue_extra=q,queue=total)
        for arm,record in arms.items():
            cost = extra([z for t in record["trials"] for z in t["steps"]])
            require((cost if cost["fits"] else None)==record["cost"],"Search bill")
            result[arm] = meter.add([total,cost])
    return result


def policies(data,arms,tag):
    bank = list(data["policy"]["rows"])
    if tag=="initial":
        for i in data["edges"]["remaining"]:
            bank[i] = dict(packet=i,abstained=True)
    elif tag in arms:
        for a in arms[tag]["additions"]:
            i = a["packet"]
            require(bank[i]["abstained"],"Replaced output")
            bank[i] = a["policy"]
    else:
        require(tag=="queue","Unknown panel")
    return bank


def choose(row):
    if row["abstained"]:
        return None
    return select(row["original"],row["disks"]["site"]["inside"],row["gap2"])


def run(args):
    committed("edges","search","rules")
    args.workers = 1
    src = pins(*SRC)
    data = {k:check(k+".json") for k in INPUTS}
    arms = {a:rescue(data,args,a) for a in (PANELS[2:] if args.write else PANELS[:1:-1])}
    cost = costs(data,arms)
    selected = {}
    for tag in PANELS:
        items = policies(data,arms,tag)
        selected[tag] = blind_map(choose,items,args)
        print(tag,"emitted",sum(v is not None for v in selected[tag]),"fits",cost[tag]["fits"])
    finish("strategy.json",src,args.write,arms=arms,selective=selected,cost=cost,
           scope="Per-packet choices. Post-queue controls have disjoint continuations. "
                 "One local call per admitted path with no fallbacks. No reference inputs.")


if __name__=="__main__":
    run(options(__doc__))
