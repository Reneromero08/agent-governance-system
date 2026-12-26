"""Physical side. Anonymous congruence counts and a one-bit theta shell oracle.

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
from random import SystemRandom


def census():
    for a in [6,10,15,30,42,105,210]:
        used=0
        for D in range(5*a*a,10*a*a):
            if D%4!=3 or not prime(D):
                continue
            options=[b for b in range(1,a,2) if (b*b+D)%(4*a)==0]
            if not options:
                continue
            for b in options:
                yield [a,b,(D+b*b)//(4*a)]
            used+=1
            if used==2:
                break
        need(used==2,"cohort")


def skew(form):
    a,b,c=form
    # X=x+y, Y=x+2y
    return a+b+c,2*a+3*b+4*c,a+2*b+4*c


def zeros(form,p):
    u,v,w=form
    return sum((x*(u*x+v*y)+w*y*y)%p==0 for x in range(p) for y in range(p))


def counts(form,limit):
    # Inverse images x=2X-Y, y=Y-X. Q >= a/2*(X^2+Y^2).
    u,v,w=skew(form)
    m=isqrt((2*limit)//form[0])
    out=Counter()
    for x in range(-3*m,3*m+1):
        for y in range(-2*m,2*m+1):
            n=x*(u*x+v*y)+w*y*y
            if 0<n<=limit:
                out[n]+=1
    return out


def record(form):
    u=counts(form,512)
    return dict(minimum=min(u),zeros=[zeros(skew(form),p) for p in probes])


def reply(form,plan):
    bits=[]
    tree=plan["tree"]
    while "at" in tree:
        L=tree["at"]
        count=sum(counts(form,L).values())
        bit=int(count>2*isqrt(L//plan["a"]))
        bits.append(bit)
        tree=tree["yes" if bit else "no"]
    return bits


if __name__=="__main__":
    if sys.argv[1]=="initial":
        key=list(census())
        if "--check" in sys.argv:
            old=load("secret")
            need(sorted(key)==sorted(old),"key")
            key=old
        else:
            SystemRandom().shuffle(key)
        save("secret",key)
        save("local",[record(f) for f in key])
        print(len(key),"lattices")
    else:
        need(Path("policy.sha256").exists(),"policy missing")
        save("bits",[reply(f,t) for f,t in zip(load("secret"),load("policy"),strict=True)])
