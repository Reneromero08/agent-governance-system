"""Freeze the blind moment and grid localizations, refusals and measured costs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh locate261.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from collections import Counter
from prices261 import AXES,Budget,direct
from search261 import Reader,Guesses,DEGREES,arms,select,gap
from contour260 import series,proposals,contour,PRICE,Q
from local260 import retry
from grade254 import load
from peel227 import need,lock,encoded,save,digest,mode

SRC = ("PLAN261.md","locate261.py","search261.py","prices261.py","budget261.json",
       "posterior260.json","posterior260.py","contour260.py","local260.py",
       "frame257.py","grade254.py")


def inventory(reader,points,total,allow_groups=False):
    trials = [reader.trial(z) for z in sorted(points)]
    results = arms(trials)
    chosen = results[-1]
    left = total-len(chosen)
    need(left>=0,"More accepted disks than zeros")
    groups = reader.grouped(points,chosen,left) if allow_groups and left else []
    remaining = left-sum(g["count"] for g in groups)
    need(remaining>=0,"Excess grouped roots")
    return dict(trials=trials,arms=dict(zip(AXES,results,strict=True)),
                groups=groups,unlocated=remaining,complete=not left)


def grid(poly,budget,joint,total):
    # Old control. Do not pass any of its centers to the new search.
    reader = Reader(poly,budget,joint)
    locations,cost = proposals(poly)
    fixed = []
    for z in locations:
        if gap(z)>10000:
            m = reader.disk(z,10000)[0]
            if m>0:
                fixed.append(dict(center=list(z),radius=10000,count=1,slack=m))
    data = inventory(reader,locations,total)
    return dict(**data,fixed=select(fixed),pairs=cost,proposals=len(locations),
                expansions=len(reader.expansions),checks=len(reader.queries))


def moments(poly,budget,joint,total):
    reader = Reader(poly,budget,joint)
    search = Guesses(poly)
    seen = set()
    passes = []
    for n in DEGREES:
        centers = search.propose(total,n)
        seen |= centers
        primary = inventory(reader,seen,total)
        counts = [len(primary["arms"][a]) for a in AXES]
        passes.append(dict(n=n,offers=[list(z) for z in sorted(centers)],
                           accepted=counts,cost=search.bill()))
        if primary["complete"]:
            break
    used = not primary["complete"]
    effort = search.bill()
    other = set()
    if used:
        other = search.fallback(reader)
        seen |= other
    final = inventory(reader,seen,total,True)
    return dict(**final,history=passes,used=used,moment_cost=effort,cost=search.bill(),
                fallback=[list(z) for z in sorted(other)],expansions=len(reader.expansions),
                checks=len(reader.queries))


def packet(row,poly,budget):
    joint = row["joint"]
    uniform = joint+direct(0)
    first = contour(poly,uniform)
    local = retry(poly,uniform) if first["count"] is None else None
    count = (local or first)["count"]
    out = dict(input=row["input"],outer=first,local=local,total=count)
    if count is None or count==0:
        return dict(**out,reason="no_total" if count is None else "empty")
    new = moments(poly,budget,joint,count)
    prior = grid(poly,budget,joint,count)
    return dict(**out,moments=new,grid=prior)


def summarize(rows):
    z = [r for r in rows if "moments" in r]
    results = dict(searched_packets=len(z),boundaries=sum(r["total"] or 0 for r in rows),
                   corners=sum(r["outer"]["vertices"]+(r["local"] or {}).get("vertices",0)
                               for r in rows))
    for name in ("grid","moments"):
        arm = [r[name] for r in z]
        counts = {}
        for method in AXES:
            sizes = Counter(s["radius"] for p in arm for s in p["arms"][method])
            counts[method] = dict(issued=sum(sizes.values()),
                                  at_milli=sum(a for r,a in sizes.items() if r<=1000),
                                  at_three=sum(a for r,a in sizes.items() if r<=3000),
                                  at_ten=sum(a for r,a in sizes.items() if r<=10000),
                                  max=max(sizes,default=0),histogram=sorted(sizes.items()))
        counts.update(packets=sum(p["complete"] for p in arm),
                      shifts=sum(p["expansions"] for p in arm),
                      checks=sum(p["checks"] for p in arm))
        if name=="moments":
            counts.update(primary=sum(p["history"][-1]["accepted"][-1] for p in arm),
                          all_before_fallback=sum(not p["used"] for p in arm),
                          pairs=sum(p["moment_cost"]["pairs"] for p in arm),
                          all_pairs=sum(p["cost"]["pairs"] for p in arm),
                          groups=sum(len(p["groups"]) for p in arm),
                          unlocated=sum(p["unlocated"] for p in arm))
        else:
            counts.update(pairs=sum(p["pairs"] for p in arm),
                          fixed=sum(len(p["fixed"]) for p in arm))
        results[name] = counts
        print(name,[(m,counts[m]["issued"],counts[m]["at_three"],counts[m]["max"]) for m in AXES],
              {k:w for k,w in counts.items() if k not in AXES},flush=True)
    return results


def run():
    d = load("budget261.json")
    fits = load("posterior260.json")["rows"]
    need(d["unit"]==PRICE and len(fits)==len(d["rows"])==76,"Population")
    polys = series(fits)
    b = Budget(d["axis"])
    out = []
    for i,(r,p,f) in enumerate(zip(d["rows"],polys,fits,strict=True)):
        need(r["input"]==f["input"] and r["joint"]+direct(0)==r["limits"][0][0],
             "Tapes or charges")
        out.append(packet(r,p,b))
        if i%16==15:
            print("sealed search",i+1,flush=True)
    return dict(summary=summarize(out),rows=out,unit=PRICE,xy=Q)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("locate261.json",encoded(dict(inputs=src,**run())),write)
