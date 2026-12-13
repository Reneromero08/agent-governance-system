"""Condition the wider uncertainty calculation on each additional observed rounding cell.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cells216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q

from band216 import check, committed, finish, options, pins, require
from cover210 import proof as arithmetic
from digitbase import micro
import face216 as face
from face216 import LABELS, J, N, SCALE, mid, minimize, scan, units
from order212 import engine
from prove210 import le
from verify_shift212 import T

SRC = ("cells216.py","CELLS216.md","face216.py","face.json",*face.SRC)
EPS = Q(1,2*10**6)


def restrict(box,packet,ids):
    v = list(box)
    for i in ids:
        m = Q(packet[i],10**6)
        a,b = v[i]
        v[i] = max(a,m-EPS),min(b,m+EPS)
        require(v[i][0]<v[i][1],"Inconsistent rounding")
    return v


def interior(x,box,packet,ids):
    x = list(x)
    for i in ids:
        edge = Q(packet[i],10**6)+EPS
        if x[i]==edge:
            x[i] -= min(Q(1,10**18),(edge-box[i][0])/2)
        require(micro(x[i])==packet[i],"Wrong observation")
    require(all(a<=v<=b for v,(a,b) in zip(x,box,strict=True)),"Outside weight domain")
    return x


def point(w,meshes):
    x = [units(y,y) for y in w]
    z = [[[units(y,y) for y in pair] for pair in mesh] for mesh in meshes]
    res = scan(x,z)
    require(all(r["status"]=="fail" for k,r in res["menu"].items() if k!="163"),"Prior exclusion lost")
    return dict(weights=list(map(str,w)),targets=[[[str(y) for y in pair] for pair in mesh] for mesh in meshes],
                verdict=res["verdict"],last=res["menu"]["163"])


def measure(weights,targets,meshes,packet,ids,padded):
    box = restrict(weights,packet,ids)
    product = scan([units(*v) for v in box],
                   [[[units(*v) for v in t] for t in targets]] if padded else
                   [[[units(y,y) for y in pair] for pair in mesh] for mesh in meshes])
    require(all(r["status"]=="fail" for k,r in product["menu"].items() if k!="163"),"Prefix drift")
    target = [list(map(mid,p)) for p in targets]
    sites = [targets[J]] if padded else [[(x,x) for x in m[J]] for m in meshes]
    center = interior(map(mid,box),box,packet,ids)
    cases = [point(center,[target] if padded else meshes)]
    records = []
    excluded = product["verdict"]=="fail"
    for site in sites:
        end,steps = minimize(box+site)
        records.append(steps)
        excluded |= steps[-1]["loss"][0]>=0
        w = interior(map(mid,end[:N]),box,packet,ids)
        if padded:
            p = list(target)
            p[J] = list(map(mid,end[N:]))
            for pair,bds in zip(p,targets,strict=True):
                require(all(a<=y<=b for y,(a,b) in zip(pair,bds,strict=True)),"Target drift")
            cases.append(point(w,[p]))
        else:
            cases.append(point(w,meshes))
    labels = {v["verdict"] for v in cases}
    require(not (excluded and "pass" in labels),"Point contradicts exclusion")
    state = ("excluded" if excluded else "mixed" if {"pass","fail"}<=labels else
             "admits" if "pass" in labels else "open")
    return dict(primes=[LABELS[i] for i in ids],padded=padded,steps=records,points=cases,
                last=product["menu"]["163"],status=state)


def audit(rows):
    tests = []
    for row in rows:
        for steps in row["steps"]:
            for trial in steps:
                for j,k in trial["fixed"]:
                    a,b = trial["slopes"][j]
                    value = a if k==0 else -b
                    require(value>=0,"Endpoint direction")
                    tests.append(le(Q(0),Q(value,SCALE)))
            lo = steps[-1]["loss"][0]
            tests.append(le(Q(0),Q(abs(lo),SCALE**2),lo<0))
        for p in [row,*row["points"]]:
            low,high = map(Q,p["last"]["worst2"])
            label = p["last"]["status"]
            if label=="pass":
                tests.append(le(high,T*T,True))
            elif label=="fail":
                tests.append(le(T*T,low))
            else:
                require(label=="open","Invalid endpoint")
                tests.extend((le(low,T*T,True),le(T*T,high)))
    return arithmetic({"box"+str(i):tests[i:i+80] for i in range(0,len(tests),80)})


def run(write):
    committed("face")
    src = pins(*SRC)
    before = engine()
    w,t = face.source()
    packet = check("eleven.json")["packets"][32]
    idx = check("weights.json")["rows"][32]["index"]
    raw, = [v["ratios"] for v in check("direct.json")["forms"] if v["index"]==idx]
    meshes = [[list(map(Q,p)) for p in m] for m in raw]
    changes = {k:[LABELS[i] for i,y in enumerate(packet) if micro(Q(v["weights"][i]))!=y]
               for k,v in check("face.json")["trials"].items()}
    jobs = [(ids,pad) for pad in (False,True) for ids in
            [*(list(range(i)) for i in range(12)),*([i] for i in range(1,11))]]
    rows = [measure(w,t,meshes,packet,*j) for j in (jobs if write else reversed(jobs))]
    if not write:
        rows.reverse()
    stats = {}
    for name,pad in (("fixed",False),("padded",True)):
        selected = [r for r in rows if r["padded"]==pad]
        prefixes = [r["status"] for r in selected[:12]]
        singles = {str(r["primes"][0]):r["status"] for r in selected if len(r["primes"])==1}
        require(len(singles)==11,"Singleton coverage")
        stats[name] = dict(prefixes=prefixes,singles=singles,
                           first=next((i for i,k in enumerate(prefixes) if k=="excluded"),None))
    print("Changes",changes,"outcomes",stats,flush=True)
    receipt = audit(rows)
    require(engine()==before,"FormalGen changed")
    finish("cells.json",src,write,engine=before,changes=changes,rows=rows,summary=stats,arithmetic=receipt,
           scope="Independent coordinate boxes conditioned on the recorded rounded observations. "
                 "The closed upper endpoint is used only to bound all admissible weights. "
                 "Python checks strict witness membership and interval propagation. Lean checks supplied comparisons.")


if __name__=="__main__":
    run(options(__doc__).write)
