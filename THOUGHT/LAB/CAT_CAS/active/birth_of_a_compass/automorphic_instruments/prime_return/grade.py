"""Open all score banks. A predicted label cannot score its own choice.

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
def measure(xs):
    return dict(n=len(xs),maximum=max(xs).str(6),within=sum(z<R("1e-8") for z in xs))
def diff(x,y):
    need(x.overlaps(y),"disjoint predicted and measured enclosures "+x.str(7)+" "+y.str(7))
    return abs(x-y).upper()
def separate(points):
    return all(not x.overlaps(y) for x,y in combinations(points,2))
def check(key,t,f,m,sp):
    d,h=key
    need((d,h)==(t["D"],t["h"])==(f["D"],f["h"]),"labels")
    r=len(m["S"])
    e=f["e"]
    q=f["q"]
    need(m["rank2"]==t["H"]==f["H"] and len(f["forms"])==r==e*t["H"],"rank")
    ps=m["operators"]
    need(ps==list(map(int,f["primes"])),"operator roster")
    anchors=[2]+([q] if q>1 else [])
    w=[[R(v) for v in row] for row in m["waves"]]
    table={int(p):list(map(R,v)) for p,v in f["primes"].items()}
    rank1=[p for p in ps if separate([a[p-1] for a in w])]
    need(rank1 and f["first_solo"]==rank1[0],"prior-free single prime")
    order=[]
    for i in range(r):
        j,=[j for j,row in enumerate(w) if all(row[p-1].overlaps(table[p][i]) for p in anchors)]
        order.append(j)
    need(sorted(order)==list(range(r)),"bijection")
    w=[w[j] for j in order]
    sp=[sp[j] for j in order]
    for i in range(r):
        need([j for j in range(r) if w[i][1].overlaps(w[j][1])]==f["groups"][i//e],"2 fibers")
    odd=[]
    ar=[]
    L=[]
    low=[]
    mean=[]
    rolled=[]
    badL=[]
    meanL=[]
    gaps=[]
    for i in range(r):
        target=f["targets"][i]
        grp=f["groups"][i//e]
        nxt=grp[(i+1)%e]
        if e>1:
            gaps.extend(abs(w[i][q-1]-w[j][q-1]).lower() for j in grp if j!=i)
        for p in ps:
            err=diff(table[p][i],w[i][p-1])
            (ar if p in anchors else odd).append(err)
            if e>1 and p not in anchors:
                rolled.append(abs(table[p][nxt]-w[i][p-1]).lower())
                mean.append(abs(sum(table[p][j] for j in grp)/e-w[i][p-1]).lower())
        low.append(diff(R(target["half"]),R(sp[i]["half"])))
        for l in range(2):
            z=C(*sp[i]["L"][l])
            L.append(diff(C(*target["L"][l]),z))
            if e>1:
                badL.append(abs(C(*f["targets"][nxt]["L"][l])-z).lower())
                average=sum(C(*f["targets"][j]["L"][l]) for j in grp)/e
                meanL.append(abs(average-z).lower())
    def fails(v):
        return [sum(x>R("1e-8") for x in v),len(v)]
    return dict(D=d,rank=r,anchors=anchors,ordering=order,single=rank1,
        min_gap=min(gaps).str(7) if gaps else None,matching=measure(ar),unseen=measure(odd),
        values=measure(L),theta=measure(low),wrong_prime=fails(rolled),mean_prime=fails(mean),
        wrong_L=fails(badL),mean_L=fails(meanL))
results=[check(*x) for x in zip(load("secret"),load("decision10")["laws"],load("forecast"),
                               load("trace"),load("spatial"),strict=True)]
for row in results:
    print(row["D"],row["rank"],row["single"][:3],row["min_gap"],row["values"],row["wrong_prime"],row["mean_prime"],row["wrong_L"],row["mean_L"])
solo=sorted(set.intersection(*(set(z["single"]) for z in results)))
print("universal solo",solo)
save("grade",dict(results=results,solo=solo))
