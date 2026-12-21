"""Independent access proof using the graph of disjoint blind sets.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit283.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify access that separates synchronized injection from source
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: synthetic signed coefficient access with public phase commands and optional monitor paths
"""
import json
from pathlib import Path
from itertools import combinations
from design282 import Q,check,pin,save
from verify281 import RAW,NEW


def placement():
    plan = json.loads(Path("access283.json").read_bytes())
    design = plan["design"]["answer"]
    # A public stage added anywhere before a monitored injection and
    # copied by the injector preserves the ambiguity in every output.
    for c,line in enumerate(plan["calibration"]):
        p,q,r = [(-1)**((c>>bit)&1) for bit in range(3)]
        check(line==[[p*q*r,p*q*r],[p*r,p*r],[1,0],[p,0],[-p*q*r,-p*q*r]],"paths")
    # Validate every deletion without the designer's enumeration code.
    valid = []
    for signs,zs in zip(design["tags"],design["contrasts"],strict=True):
        for i,j in combinations(range(6),2):
            def win(z):
                return (not z[i] and not z[j] and sum(z)==0 and sum(t*x for t,x in enumerate(z))==0
                        and 3*abs(sum(x*y for x,y in zip(z,signs)))>=2*sum(map(abs,z))>0)
            check(any(map(win,zs)),"uncovered time pair")
        err = max(abs(Q(5-2*t,3)-signs[t]) for t in (0,2,3,4))
        check(err==Q(2,3),"tight obstruction")
        valid.append(str(err))
    # A local change of six epsilon can be hidden by opposite
    # amplitude changes on two paths. Use epsilon as the unit.
    for stage in (-1,1):
        for t,sgn in enumerate(design["tags"][0]):
            # Genuine amplitude zero, alternative amplitudes +/-3.
            rival = stage*(3*sgn-(5-2*t))
            obs = rival if t==1 else 0 if t==5 else Q(rival,2)
            check(t==1 or abs(obs)<=1,"genuine")
            check(t==5 or abs(obs-rival)<=1,"injected")
    return valid


def graph():
    bank = {}
    for path in NEW:
        d = json.loads(Path(path).read_bytes())
        for row in d["rows"]:
            obs = dict(zip(map(tuple,d["targets"]),row["coeff"],strict=True))
            obs[(1,0)] = [d["scale"]]*2
            bank[row["id"]] = [obs[x] for x in RAW]
    check(len(bank)==76 and d["scale"]==10**16,"bank")
    blind = [set() for _ in RAW]
    chosen = json.loads(Path("choice283.json").read_bytes())["subset"]
    weakest = []
    for i,j in combinations(range(76),2):
        gaps = []
        for k,((a,b),(c,e)) in enumerate(zip(bank[i],bank[j],strict=True)):
            gap = max(0,abs((a+b)-(c+e))-(b-a)-(e-c))
            if 50*gap<=6*d["scale"]:
                blind[k].add((i,j))
            if k in chosen:
                gaps.append(Q(gap,2*d["scale"]))
        weakest.append((sorted(gaps)[-3],i,j))
    # A quartet succeeds iff every pair has disjoint blind sets.
    edges = {(i,j) for i,j in combinations(range(len(RAW)),2) if not blind[i]&blind[j]}
    def complete(v):
        return all(x in edges for x in combinations(v,2))
    triangles = [t for t in combinations(range(len(RAW)),3) if complete(t)]
    check(not any(complete((*t,v)) for t in triangles for v in range(t[-1]+1,len(RAW))),"quartet")
    check(all(not (blind[i]&blind[j]&blind[k]) for i,j,k in combinations(chosen,3)),"five")
    g,i,j = min(weakest)
    check(g>Q(6,100),"threshold")
    # Without a signal prior, even one lost nonunit address can hide
    # one of only three changed coordinates. Exhibit two indistinguishable worlds.
    omit = next(k for k,m in enumerate(RAW) if m!=(1,0) and k not in chosen)
    a,b = chosen[:2]
    genuine = [0]*len(RAW)
    injected = [int(k in (omit,a,b)) for k in range(len(RAW))]
    genuine[a] = 1
    injected[b] = 0
    check(all(genuine[k]==injected[k] for k in range(len(RAW)) if k!=omit),"outside archive")
    return dict(edges=len(edges),triangles=len(triangles),quartets=0,blind_counts=list(map(len,blind)),
                weakest=[str(g),i,j],omitted=[omit,a,b])


if __name__=="__main__":
    info = dict(geometry=graph(),margins=placement(),
                inputs={p:pin(p) for p in ("audit283.py","choice283.json","access283.json","score283.json",*NEW)})
    print(info["geometry"])
    save("audit283.json",info)
