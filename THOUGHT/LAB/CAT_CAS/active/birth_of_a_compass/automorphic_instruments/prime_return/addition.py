"""All two-prime partitions and an adversarial precision audit.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an arithmetic field and recover the prime actions missing from one nonprincipal theta wave
OFF-FRAME: quadratic ideals, Fourier-shell access, a fixed real angular normalization and an odd order at two
"""
from base import *
from itertools import combinations
def test(d,t):
    a=[[R(x) for x in y[:97]] for y in t["waves"]]
    ps=t["operators"]
    r=len(a)
    def part(v):
        blocks={tuple(i for i,x in enumerate(v) if x.overlaps(z)) for z in v}
        need(sorted(sum([list(q) for q in blocks],[]))==list(range(r)),"ambiguous component")
        return blocks
    alone={p:part([v[p-1] for v in a]) for p in ps}
    simple=0
    worst=None
    loss=R(1)
    closest=R(100)
    for x,y in combinations(ps,2):
        expected={tuple(sorted(set(b)&set(c))) for b,c in product(alone[x],alone[y]) if set(b)&set(c)}
        s=[v[x-1]+v[y-1] for v in a]
        need(part(s)==expected,"cancellation")
        simple+=int(len(expected)==r)
        for i,j in combinations(range(r),2):
            step=abs(s[i]-s[j])
            if step.contains(0):
                continue
            resolution=max(abs(a[i][t-1]-a[j][t-1]).lower() for t in (x,y))
            factor=resolution/step.upper()
            closest=min(closest,step.lower())
            if factor>loss:
                loss=factor
                worst=dict(primes=[x,y],waves=[i,j],separate=pack(resolution),combined=pack(step),factor=pack(factor),
                           deltas=[pack(a[i][p-1]-a[j][p-1]) for p in (x,y)])
    all_sum=[sum(v[p-1] for p in ps) for v in a]
    need(len(part(all_sum))==r,"full-panel alias")
    return dict(D=d,pairs=len(list(combinations(ps,2))),simple=simple,small=pack(closest),stress=worst,
                full_min=pack(min(abs(x-y).lower() for x,y in combinations(all_sum,2))))
rows=[test(d,m) for (d,h),m in zip(load("secret"),load("trace"),strict=True)]
rows.append(test(4027,load("odd_reference")["matrix"]))
print("pairs",sum(v["pairs"] for v in rows),"simple",sum(v["simple"] for v in rows))
print(max((x for x in rows if x["stress"]),key=lambda x:R(x["stress"]["factor"])))
save("addition",rows)
