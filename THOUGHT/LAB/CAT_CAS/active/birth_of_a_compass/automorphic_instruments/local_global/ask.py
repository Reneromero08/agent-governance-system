"""Infer signed discriminant from the zero fibres. Derive a balanced shell policy.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: discover global lattice ambiguity hidden by every local quadratic measurement
OFF-FRAME: binary integral positive forms, unlabelled congruence counts, one minimum and binary spatial cutoffs
"""
from base import *
from functools import lru_cache


def signature(d,p):
    x=pow(-d,(p-1)//2,p)
    return p if not x else 2*p-1 if x==1 else 1


def tree(rows):
    if len(rows)==1:
        return dict(form=rows[0])
    h=len(rows)//2
    return dict(at=rows[h-1][2],yes=tree(rows[:h]),no=tree(rows[h:]))


@lru_cache(None)
def infer(a,z):
    domain=[d for d in range(3,524289,4) if gcd(d,a)==1 and d>4*a*a-a*a]
    sizes=[]
    for p,v in zip(probes,z,strict=True):
        allowed={j for j in range(p) if signature(j,p)==v}
        domain=[d for d in domain if d%p in allowed]
        sizes.append(len(domain))
    options=[]
    for d in domain:
        for b in range(1,a,2):
            c,r=divmod(b*b+d,4*a)
            if not r and c>a:
                options.append([a,b,c])
    need(options and len({4*a*c-b*b for _,b,c in options})==1,"unresolved discriminant")
    d=4*a*options[0][2]-options[0][1]**2
    return dict(a=a,d=d,counts=sizes,options=options,tree=tree(options),
                predicted=[signature(d,p) for p in held])


if __name__=="__main__":
    guard(["local"],"policy")
    plans=[infer(r["minimum"],tuple(r["zeros"])) for r in load("local")]
    save("policy",plans)
    print(sorted({(p["a"],p["d"],len(p["options"])) for p in plans}))
