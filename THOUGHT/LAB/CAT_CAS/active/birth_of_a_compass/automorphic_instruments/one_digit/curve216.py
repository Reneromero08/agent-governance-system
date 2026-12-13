"""Stress a bounded local model on every retained edge-only triple in four panels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh curve216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from unittest.mock import patch

from band216 import check, finish, options, pins, require
import digitbase
import jump216
from score198 import align

BANDS = (210,212,214,216)
SCALE = Q(1,40)
SRC = ("curve216.py","jump216.py","CURVE216.md","EdgeWindow.lean","score198.py","JUMP216.md")


def interval(h,delta):
    # delta is e/D. The lower endpoint is clipped to the forward half-line.
    r = 4*delta
    require(h>0 and 0<=r<1,"Nonpositive curvature possible")
    return max(Q(0),(h-r)/(1+r)),(h+r)/(1-r)


def identify(h,t):
    # Least e/D allowing an ideal quadratic minimized at t.
    if t<0:
        return None
    u = (t-h)/(4*(t+1))
    k = 1-4*u
    require(k>0 and h+Q(1,2)==k*(t+Q(1,2))-2*u,"Alternating witness failed")
    return abs(u)


def paths(logs,edges,queue):
    for x in edges["trace"]:
        if x["start"] is not None:
            i = x["packet"]
            parent = logs[i][-1]["tested"][x["start"]]
            yield i,"initial",[parent,*x["steps"]]
    if queue:
        for v in queue.get("trials",[queue]):
            for trial in v["tries"]:
                yield v["packet"],"s%d_r%d"%(trial["sweep"],trial["rank"]),trial["steps"]


def propose(band,logs,edges,queue):
    seen = []
    for i,key,steps in paths(logs,edges,queue):
        first = True
        for j in range(2,len(steps)):
            triple = steps[j-2:j+1]
            if any(x["alarms"]!=["edge"] for x in triple):
                continue
            require(all(a["fit"]["wide"]["r"]==b["fit"]["global_r"] for a,b in zip(triple,triple[1:])),
                    "Nonconsecutive steps")
            r = dict(band=band,packet=i,path=key,end=j)
            with patch.object(jump216,"CEILING",band+2):
                p = jump216.vertex(triple)
            r["eligible"] = p is not None
            if p is not None:
                h = Q(p["step"])
                l,u = interval(h,SCALE)
                end = Q(triple[-1]["fit"]["wide"]["r"])
                dx = end-Q(triple[-1]["fit"]["global_r"])
                r.update(first=first,endpoint=str(end),dx=str(dx),h=str(h),low=str(l),high=str(u),
                         midpoint=str((l+u)/2),D=p["difference"],vertex=p["center"])
                first = False
            seen.append(r)
    return seen


def grade(row,form):
    h,l,u,end,dx,mid = [Q(row[k]) for k in ("h","low","high","endpoint","dx","midpoint")]
    require(l<=h<=u and 0<u-l<2,"Unexpected uncertainty width")
    centers = dict(incumbent=end,vertex=Q(row["vertex"]),midpoint=Q(float(end+dx*mid)))
    refs = [Q(form[k]) for k in ("r","second_r")]
    offsets = [(p-end)/dx for p in refs]
    costs = [identify(h,t) for t in offsets]
    covers = [l<=t<=u for t in offsets]
    require(covers==[x is not None and x<=SCALE for x in costs],"Interval equivalence")
    errors = {k:max(abs(p-c) for p in refs) for k,c in centers.items()}
    hits = {k:e<Q(1,100) for k,e in errors.items()}
    if all(covers):
        require(hits["midpoint"],"Geometry violated")
    return dict(index=form["index"],offsets=list(map(str,offsets)),covered=all(covers),
                cost=[None if x is None else str(x) for x in costs],forward=min(offsets)>=0,
                errors={k:str(v) for k,v in errors.items()},hits=hits)


def summary(rows):
    def ids(values):
        return len({(x["band"],x["packet"]) for x in values})
    def counts(xs):
        return dict(windows=len(xs),packets=ids(xs),covered=sum(r["covered"] for r in xs),
                    backward=sum(not r["forward"] for r in xs),
                    hits={k:sum(r["hits"][k] for r in xs) for k in ("incumbent","vertex","midpoint")})
    good = [r for r in rows if r["eligible"]]
    first = [r for r in good if r["first"]]
    a,b = counts(good),counts(first)
    return dict(total=len(rows),packets=ids(rows),rejected=len(rows)-len(good),eligible=a,first=b,
                bands={str(k):counts([r for r in good if r["band"]==k]) for k in BANDS},
                tests=dict(improvement=b["hits"]["midpoint"]>b["hits"]["incumbent"],
                           imperfect=a["covered"]<a["windows"]))


def run(write):
    src = pins(*SRC)
    plans = {}
    def names(b):
        return ["search","retry" if b==210 else "edges",*(["queue"] if b>=214 else []),"catalogue","eleven"]
    def file(b,n):
        return "t%d_%s.json"%(b,n)
    src.update(digitbase.pins(*(file(b,n) for b in BANDS for n in names(b))))
    for b in (BANDS if write else reversed(BANDS)):
        data = [digitbase.check(file(b,n)) for n in names(b)[:-2]]
        plans[b] = propose(b,data[0]["logs"],data[1],data[2] if len(data)>2 else None)
    rows = []
    for b in BANDS:
        forms,packets = [digitbase.check(file(b,n)) for n in names(b)[-2:]]
        ordered = align(forms["forms"],packets["packets"],11)
        for row in plans[b]:
            if row["eligible"]:
                row.update(grade(row,ordered[row["packet"]]))
            rows.append(row)
    stats = summary(rows)
    print(stats)
    finish("curve.json",src,write,rows=rows,summary=stats,scale=str(SCALE),
           scope="Retrospective center errors only. Trials can overlap. No new local fits or held-out states.")


if __name__=="__main__":
    run(options(__doc__).write)
