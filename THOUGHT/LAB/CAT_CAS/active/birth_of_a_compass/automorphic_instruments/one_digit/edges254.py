"""Resolve marginal price brackets with two independent tighter references.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh edges254.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from pathlib import Path
from cosine254 import solve
from sample242 import seeds
from joint254 import references,TARGETS,analyze,choose,load,obs
from peel227 import digest,encoded,mode,lock,need,save


def refine():
    baseline = load("joint254.json")
    old = references()
    unresolved = [(r["level"],int(p)) for r in baseline["rows"] for p,t in r["tests"].items()
                  if t["lower"]!=t["upper"]]
    need(len(unresolved)==2,"Expected two original brackets")
    refined = []
    # Compute both reference sets first. No parameter search using errors.
    for i,p in unresolved:
        a,b = obs.TARGETS[p]
        def reduce_dir(x,y):
            return tuple(sorted([abs(x),abs(y)],reverse=True))
        modes = ((2,1),(4,3),(a,b),reduce_dir(2*a-b,a+2*b),reduce_dir(2*a+b,a-2*b))
        first = old[i][p]
        independent = solve(seeds()[i],modes=modes)
        pair = []
        for (u,v),(x,y) in zip(first,independent["weights"],strict=True):
            lo,hi = max(u,x),min(v,y)
            need(lo<=hi,"Inconsistent reference")
            pair.append([lo,hi])
        refined.append(dict(level=i,target=p,modes=modes,original=first,
                            reference=independent,intersection=pair))
    saved = obs.projection
    price = {p:0 for p in TARGETS}
    obs.rows.cache_clear()
    try:
        obs.projection = lambda p:choose(p)[0]
        for item in refined:
            i,p = item["level"],item["target"]
            tape = list(map(int,lock("dense251.txt").splitlines()[i].split()))
            initial = baseline["rows"][i]["tests"][str(p)]
            need(choose(p)[1]["chosen"]==baseline["design"][str(p)],"Re-tuning")
            t = analyze(tape,item["intersection"],p)
            need(initial["lower"]<=t["lower"]<=t["upper"]<=initial["upper"],"Changed bracket")
            need(t["prices"]==initial["prices"],"Repricing")
            item["result"] = t
            print(i,p,t["lower"],t["upper"],t["safe_error"],flush=True)
    finally:
        obs.projection = saved
        obs.rows.cache_clear()
    by_key = {(r["level"],r["target"]):r["result"] for r in refined}
    for r in baseline["rows"]:
        choices = []
        for p in TARGETS:
            t = by_key.get((r["level"],p),r["tests"][str(p)])
            need(t["lower"]==t["upper"] and t["safe_error"]<=30000000000,"Open tier")
            need(not t["lower"] or t["prior_failure"]["lower"]>30000000000,"No attack")
            price[p] += t["lower"]
            choices.append(t["lower"])
        need(max(choices)==r["upper"]==r["lower"],"Joint price altered")
    return dict(refinements=refined,separate=price,joint=baseline["summary"]["joint"]["upper"])


if __name__=="__main__":
    wr = mode()
    out = refine()
    print(out["separate"],sum(out["separate"].values()),out["joint"])
    out["inputs"] = {k:digest(lock(k)) for k in ("joint254.json","joint254.py","cosine254.py",
                     "guard254.py","sample242.py","grade254.py","observer254.py","cube254.py")}
    out["inputs"]["edges254.py"] = digest(Path(__file__).read_bytes())
    save("edges254.json",encoded(out),wr)
