"""Check bounded reflection optima, all intermediate column counts and within-packet ordering.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh normal220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from statistics import median
import subprocess

from band220 import check, committed, finish, options, pins, require
from box220 import solve, summary
from order212 import engine
from theory194 import proof
from verify188 import find_lean_binary

SRC = ("normal220.py","box220.py","rank220.py","rank.json","box.json","BoundedFit.lean",
       "theory194.py","verify188.py","order212.py")
LAWS = ("term","linear","noise","bound","optimal")
K = range(1,7)


def read(mx,d,k):
    # Reconstruct the residuals and the projection from the raw rows
    # with no determinant search, scaling or matrix inversion.
    b = [[Q(q) for q in row[:k+1]] for row in mx[:5]]
    x = [Q(t) for t in d["weights"]]
    w = d["normal"]
    require(len(x)==k and max(map(abs,x))<=2 and len(w)==5 and any(w),"Shape or bounds")
    error = max(abs(r[0]+sum(r[j+1]*x[j] for j in range(k))) for r in b)
    scale = max(abs(r[0]) for r in b)
    c = [sum(b[i][j]*w[i] for i in range(5)) for j in range(k+1)]
    require(error==Q(d["relative"])*scale and
            c[0]==2*sum(map(abs,c[1:]))+error*sum(map(abs,w)),"Missing equality")
    single = max([Q(0)]+[abs(r[0])-2*sum(map(abs,r[1:])) for r in b])
    require(single==Q(d["single"])*scale,"Bad one-row bound")
    return error


def inventory(rows,k):
    stats = summary(rows,k)
    primary = stats["relative"]
    def costs(name):
        return [[Q(t[str(k)][name]) for t in row["trials"]] for row in rows]
    def compared(scores):
        result = []
        for v in scores:
            other = min(v[:3]+v[4:])
            result.append((v[3],other))
        return result
    pairs = compared(costs("relative"))
    require(all(x>0 for x,_ in pairs),"Exact center fit requires another ratio convention")
    ratios = [y/x for x,y in pairs]
    # If each entry moves by at most epsilon times this trial's original
    # max signal, each raw optimum moves by at most (1+2k) times that.
    # Permit the normalization to move as well.
    guards = [(y-x)/(2*(1+2*k)+x+y) for x,y in pairs]
    raw = compared(costs("absolute"))
    primary.update(smallest_ratio=str(min(ratios)),median_ratio=str(median(ratios)),
                   noise_guard=str(min(guards)),stable=sum(z>Q(1,10**12) for z in guards),
                   lost=[j for j,(a,b) in enumerate(pairs) if a>=b])
    stats.update(absolute=dict(wins=sum(x<y for x,y in raw),
                               common_threshold=max(x for x,_ in raw)<min(y for _,y in raw)))
    return stats


def run(write):
    committed("box","rank")
    src = pins(*SRC)
    before = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Lean version")
    law = proof("BoundedFit",LAWS)
    rank,base = (check(k+".json") for k in ("rank","box"))
    require(rank["far"]==[128,160,192] and rank["offsets"]==[0,-.01,.01,-.0001,.0001],"Probe order")
    jobs = list(enumerate(zip(rank["rows"],base["rows"],strict=True)))
    rows = []
    for i,(data,prior) in jobs if write else reversed(jobs):
        require(data["packet"]==i==prior["packet"] and len(data["rows"])==8,"Order")
        out = []
        for t,(r,rec) in enumerate(zip(data["rows"],prior["trials"],strict=True)):
            require(r["trial"]==t,"Trial")
            additions = {}
            for k in K:
                key = str(k)
                v = rec[key] if key in rec else solve(r["controls"],k)
                raw = read(r["controls"],v,k)
                additions[key] = dict(v,absolute=str(raw))
            require(all(Q(additions[str(j)]["absolute"])>=Q(additions[str(j+1)]["absolute"])
                        for j in range(1,6)),"Nested boxes")
            out.append(additions)
        rows.append(dict(packet=i,trials=out))
    if not write:
        rows.reverse()
    stats = {str(k):inventory(rows,k) for k in K}
    for k,d in stats.items():
        v = d["relative"]
        print(k,v["center_wins"],d["single"]["center_wins"],d["absolute"]["wins"],
              v["common_threshold"],d["absolute"]["common_threshold"],float(Q(v["smallest_ratio"])),
              float(Q(v["median_ratio"])),float(Q(v["noise_guard"])),flush=True)
    require(before==engine(),"FormalGen drift")
    finish("normal.json",src,write,rows=rows,summary=stats,law=law,engine=before,version=version,
           scope="Development only. Ratios compare center with seven supplied alternatives. "
                 "FormalGen certifies the rational theorem. Python checks the individual witnesses. "
                 "The perturbation test is conditional and covers the stored matrices only.")


if __name__=="__main__":
    run(options(__doc__).write)
