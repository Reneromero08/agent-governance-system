"""Check independently reconstructed spectra, partitions and scalar alternatives.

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
from collections import Counter
f=load("odd_forecast")
bank=load("odd_reference")
m=bank["matrix"]
need(f["D"]==4027 and f["q"]==17 and f["h"]==1 and len(f["forms"])==9,"prediction")
need(m["rank2"]==3 and len(m["S"])==9 and m["prime"]==0,"ranks")
w=[[R(x) for x in row] for row in m["waves"]]
F={int(p):list(map(R,v)) for p,v in f["primes"].items()}
S=list(range(9))
order=[]
for i in S:
    j,=[j for j in S if all(w[j][p-1].overlaps(F[p][i]) for p in [13,17])]
    order.append(j)
need(sorted(order)==S,"bijection")
w=[w[j] for j in order]
s=[bank["measurements"][j] for j in order]
def diff(x,y):
    need(x.overlaps(y),"disjoint")
    return abs(x-y).upper()
def stats(z):
    return dict(n=len(z),within=sum(x<R("1e-8") for x in z),upper=max(z).str(7))
def sections(xs):
    b={tuple(j for j in S if xs[i].overlaps(xs[j])) for i in S}
    need(sorted(sum([list(x) for x in b],[]))==S,"partition")
    return tuple(sorted(b))
errs=[]
match=[]
kinds={}
for p in m["operators"]:
    row=[a[p-1] for a in w]
    for i in S:
        (match if p in (13,17) else errs).append(diff(row[i],F[p][i]))
    k=sections(row)
    need(k==sections(F[p]) and len(k) in (1,3),"prime split")
    kinds.setdefault(k,[]).append(p)
planes={k[0:]:v for k,v in kinds.items() if len(k)==3}
need(len(planes)==4,"directions")
for a,b in combinations(planes,2):
    need(all(len(set(u)&set(v))==1 for u in a for v in b),"transverse")
cnt=Counter(x for a in planes for u in a for x in combinations(u,2))
need(len(cnt)==36 and max(cnt.values())==1,"unique shared line")
joint=[a[12]+a[16] for a in w]
need(len(sections(joint))==9,"sum simplicity")
L=stats([diff(C(*f["targets"][i]["L"][j]),C(*s[i]["L"][j])) for i in S for j in range(2)])
bad=[abs(C(*f["targets"][i//3*3+(i+1)%3]["L"][j])-C(*s[i]["L"][j])).lower() for i in S for j in range(2)]
out=dict(order=order,prime=stats(errs),aligned=stats(match),L=L,rotation_rejected=sum(x>R("1e-8") for x in bad),
         low=stats([diff(R(f["targets"][i]["half"]),R(s[i]["half"])) for i in S]),
         partitions=[dict(lines=list(map(list,k)),probes=v) for k,v in kinds.items()],
         gap=min(abs(a-b).lower() for a,b in combinations(joint,2)).str(6))
print(out)
save("odd_grade",out)
