"""Rebuild every choice using projected observation extensions and union counts.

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
from itertools import permutations
import json
from audit82 import extension
from run83 import HERE, BANKS, ARMS, scene, check


def audit(name, args, trace, ledger):
    start,size,n = args
    records = iter(trace)
    c = Counter()
    for seed in range(start,start+size):
        w,order = scene(seed)
        x = order[0]
        neighbors = [x^(1<<i) for i in range(8)]
        seen = [z for z in order if z not in neighbors][:n]
        mass, scale = extension(w,seen,name=="null83")
        for t,g in permutations(range(6),2):
            key,j,k,strict,results = next(records)
            check((key,j,k)==(seed,t,g))
            den = scale(t)*scale(g)
            opts = {}
            for a in range(8):
                # Constrain the first row twice with matching labels for its marginal.
                p = mass(t,a,1,a,1)*mass(g,a,0,a,0)
                rows = {h:{} for h in (0,1,3)}
                union = {}
                for b in range(8):
                    if a==b:
                        continue
                    pb = mass(t,b,1,b,1)*mass(g,b,0,b,0)
                    both = mass(t,a,1,b,1)*mass(g,a,0,b,0)
                    union[b] = p+pb-both
                    for h,r in rows.items():
                        r[b] = mass(t,a,h//2,b,1)*mass(g,a,h%2,b,0)
                    check(union[b]==p+sum(r[b] for r in rows.values()))
                opts[a] = (p,max(union.values()),p+sum(max(r.values()) for r in rows.values()),
                           max(union,key=union.get),{h:max(r,key=r.get) for h,r in rows.items()})
            a = max(opts,key=lambda i:opts[i][2::-1])
            e = max(opts,key=lambda i:(opts[i][1],opts[i][2],opts[i][0]))
            m = max(opts,key=lambda i:opts[i][0])
            check([z[0] for z in results]==[a,e,m,results[3][0],e,a])
            check(strict==(opts[a][0]<opts[m][0] and opts[a][1]<opts[e][1] and opts[a][2]>opts[e][2]))
            c.update(strict=strict,expected_edge=(opts[a][2]-opts[e][2])/den,
                     expected_pair=(opts[a][2]-opts[e][1])/den)
            replies = [2*(w[y][t]!=w[x][t])+(w[y][g]!=w[x][g]) for y in neighbors]
            for arm,(i,h,b,win) in zip(ARMS,results,strict=True):
                check(h==replies[i] and win==(replies[b]==2))
                check(b==(i if h==2 else opts[i][3] if arm in ("fixed","erased") else opts[i][4][h]))
                c[arm] += win
            if strict and results[0][1]!=2 and results[0][3] and not results[1][3] and not results[5][3]:
                c["strict_witness"] += 1
                if seed==782071:
                    print("witness",seed,t,g,replies,den,opts,flush=True)
        mass.cache_clear()
    check(next(records,None) is None)
    check(all(ledger[k]==v for k,v in c.items()))
    print(name,c,flush=True)


if __name__=="__main__":
    logs = json.loads((HERE/"traces83.json").read_text())
    counts = json.loads((HERE/"counts83.json").read_text())
    for name,args in BANKS.items():
        audit(name,args,logs[name],counts[name])
