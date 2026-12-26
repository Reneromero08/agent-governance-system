"""Independent primal and mixed heat sums, with a uniform separation certificate.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: discover global lattice ambiguity hidden by every local quadratic measurement
OFF-FRAME: binary integral positive forms, unlabelled congruence counts, one minimum and binary spatial cutoffs
"""
from source import *
from itertools import combinations
from collections import defaultdict


def heat(f):
    a,b,c=f
    H=R(4*a*c-b*b).sqrt()/(2*a)
    x=R.pi()*b/a
    q=(-R.pi()*H).exp()
    need(q<R(".1"),"strip")
    u,v,w=skew(f)
    scale=-R.pi()/(a*H)
    primal=sum((scale*(i*(u*i+v*j)+w*j*j)).exp()
                for i in range(-30,31) for j in range(-20,21))
    primal+=R(0,"1e-45")
    axis=1+4*sum(q**(j*j) for j in range(1,11))
    joint=4*sum(q**(i*i+j*j)*(x*i*j).cos()
                for i in range(1,11) for j in range(1,11))
    mixed=H.sqrt()*(axis+joint)+R(0,"1e-45")
    need(primal.overlaps(mixed),"Poisson")
    return H,q,primal,mixed,H.sqrt()*axis


def main():
    keys=load("secret")
    vals=[heat(f) for f in keys]
    buckets=defaultdict(list)
    for i,(a,b,c) in enumerate(keys):
        buckets[a,4*a*c-b*b].append(i)
    z=R(".001")
    need(2-((1+z)/(1-z)**3)**2>R(".99"),"uniform tail")
    out=[]
    for (a,d),members in sorted(buckets.items()):
        ids=sorted(members,key=lambda j:keys[j][1])
        pairs=[]
        for i,j in combinations(ids,2):
            H,q,F,G,L=vals[i]
            b=keys[i][1]
            e=keys[j][1]
            need(L.overlaps(vals[j][-1]),"axis blind")
            gap=F-vals[j][2]
            dc=(R.pi()*b/a).cos()-(R.pi()*e/a).cos()
            lower=R("3.96")*H.sqrt()*q*q*dc
            floor=R("7.92")*H.sqrt()*q*q*(R.pi()/a).sin()**2
            need(gap>lower and gap>floor and lower>0,"margin")
            pairs.append(dict(ids=[i,j],gap=gap.str(32,more=True),
                              lower=lower.str(32,more=True),floor=floor.str(32,more=True)))
        out.append(dict(a=a,d=d,ids=ids,pairs=pairs))
    cases=[p for g in out for p in g["pairs"]]
    worst=min(cases,key=lambda p:float(R(p["gap"]).mid()))
    w=R(worst["gap"])
    need(all(p==worst or R(p["gap"])>w for p in cases),"minimum")
    n=next(k for k in range(1,200) if w>R(2)/2**k)
    need(w<R(2)/2**(n-1),"failure at previous bit")
    bound=min(R(p["floor"]).lower() for p in cases)
    print("pairs",len(cases),"min",worst,"floor",bound,"bits",n)
    return dict(groups=out,minimum=worst,bits=n,lower=bound.str(28,more=True),
                heat=[x[2].str(40,more=True) for x in vals],
                axis=[x[-1].str(40,more=True) for x in vals])


if __name__=="__main__":
    save("heat",main())
