"""Discover isolated disks and seal refinement decisions before access to the finer archive.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh scout262.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from itertools import combinations

from contour260 import series,contour,proposals,PRICE,Q
from prices261 import Budget,direct
from local260 import retry
from search261 import Reader,Guesses,select,separate,gap,DEGREES
from disk262 import Scaled,RADII,TARGETS,certificate,bill
from grade254 import check,load
from peel227 import lock,digest,need,encoded,mode,save

SRC = ("PLAN262.md","scout262.py","disk262.py","pilot262.py","pilot262.json",
       "contour260.py","local260.py","search261.py","prices261.py","grade254.py",
       "posterior260.py","peel227.py")


def primary(reader,z):
    for r in RADII:
        if r>=gap(z):
            break
        if reader.disk(z,r,1)[2]>0:
            return dict(center=list(z),count=1,radius=r)
    return None


def doubles(reader,candidates,accepted,left):
    if left is not None and left<2:
        return []
    active = [z for z in candidates if all(separate(dict(center=z,radius=0),a)
                                             for a in accepted)]
    points = set(active)
    for (x,y),(a,b) in combinations(active,2):
        if (a-x)**2+(b-y)**2<=(2*max(RADII))**2:
            points.add(((a+x)//2,(b+y)//2))
    pairs = []
    for z in sorted(points):
        for r in RADII:
            item = dict(center=list(z),count=2,radius=r)
            if r>=gap(z) or not all(separate(item,t) for t in accepted):
                break
            if reader.disk(z,r,2)[2]>0:
                pairs.append(item)
                break
    return select(pairs)


def find(p,row,budget):
    full = row["joint"]+direct(0)
    outer = contour(p,full)
    local = retry(p,full) if outer["count"] is None else None
    n = (local or outer)["count"]
    reader = Reader(p,Scaled(budget,row),row["joint"])
    method = Guesses(p)
    trials = {}
    history = []
    baseline = 0
    records = []
    def add(label,z):
        fresh = sorted(set(z)-trials.keys())
        for w in fresh:
            trials[w] = primary(reader,w)
        a = select([t for t in trials.values() if t])
        history.append([label,len(fresh),len(a)])
        return a
    if n:
        for k in DEGREES:
            records = add(str(k),method.propose(n,k))
            if len(records)==n:
                break
        if len(records)<n:
            records = add("subdivide",method.fallback(reader))
    if n is None or len(records)<n:
        points,baseline = proposals(p)
        records = add("grid",points)
    singles = len(records)
    records += doubles(reader,trials,records,None if n is None else n-singles)
    need(all(separate(a,b) for a,b in combinations(records,2)),"Overlap")
    groups = [certificate(reader,t) for t in records]
    total = sum(t["count"] for t in groups)
    cost = dict(**method.bill(),grid=baseline,queries=len(reader.queries),
                expansions=len(reader.expansions),vertices=outer["vertices"]+(local or {}).get("vertices",0))
    return dict(input=row["input"],outer=outer,local=local,count=n,groups=groups,history=history,
                centers=[list(t) for t in sorted(trials)],cost=cost,located=total,
                complete=n==total,singles=singles,plans=bill(row,groups,n))


def summarize(rows):
    all_groups = [g for r in rows for g in r["groups"]]
    totals = dict(counted=sum(r["count"] is not None for r in rows),
                  complete=sum(r["complete"] for r in rows),
                  locations=sum(r["located"] for r in rows),
                  pairs=sum(g["count"]==2 for g in all_groups),
                  circles=sum(len(g["profile"]) for g in all_groups),
                  cost={k:sum(r["cost"][k] for r in rows) for k in rows[0]["cost"]})
    totals["targets"] = []
    for i,h in enumerate(TARGETS):
        accum = {k:sum(r["plans"][i][k] for r in rows)
                 for k in ("now","later","control","extra","complete","upgrade")}
        totals["targets"].append(dict(h=h,**accum))
    return totals


def run():
    data = load("pilot262.json")
    check(data["inputs"])
    need(data["restored"] and data["price"]==PRICE and len(data["rows"])==77,"Inputs")
    budget = Budget(data["axis"])
    polys = series(data["rows"])
    rows = []
    for i,(p,row) in enumerate(zip(polys,data["rows"],strict=True)):
        rows.append(find(p,row,budget))
        if i%20==19:
            print("Searched",i+1,flush=True)
    summary = summarize(rows[:76])
    print(summary,flush=True)
    print("Challenge",[(g["inner"],g.get("future")) for g in rows[-1]["groups"]],flush=True)
    return dict(rows=rows,summary=summary,unit=Q,price=PRICE)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("scout262.json",encoded(dict(inputs=src,**run())),write)
