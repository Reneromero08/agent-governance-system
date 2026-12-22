"""Local structure after the isolated scale decisions. Never read a holdout.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error observe.py 3 --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite recovery of a common scale from complementary prime erasures
OFF-FRAME: scalar reflection grammar, integer parameter bounds, critical-line access
"""
import sys
from itertools import product
from flint import arb,acb,arb_mat,ctx
from observe import read,save,guard,height,signal,phasor,gamma,need

U=10**13


def box(x):
    def lo(z):
        return int((z*U).lower().floor().unique_fmpz())
    return [lo(x),-lo(-x)]


def phase(t,q):
    return acb(0,t*arb(q).log()).exp()


def fit(p,r,d,packet):
    eq=[]
    for k,x in zip((0,3,4),packet,strict=True):
        t=height(p,k)
        v=phase(t,d)*phasor(gamma(p,r,k)*signal(x))
        z=phase(-t,p)/arb(p).sqrt()
        eq.append((z,v))
    valid=[]
    for eta in (-1,1):
        lines=[]
        for z,v in eq:
            c=[z**j-eta*v*z.conjugate()**j for j in range(3)]
            lines.extend([[u.real for u in c],[u.imag for u in c]])
        a=arb_mat([line[1:] for line in lines])
        b=arb_mat([[-line[0]] for line in lines])
        at=a.mid().transpose()
        g=at*a
        need(not g.det().contains(0),"singular projected equations")
        ans=g.solve(at*b)
        if all(t.contains(0) for t in (a*ans-b).entries()):
            valid.append((eta,ans[0,0],ans[1,0]))
    return valid


def candidates(p,d):
    if d%p:
        return [0]
    need(d%(p*p)!=0,"copy grammar")
    return [-1,1]


def decide(law,packets):
    if len(law)!=1:
        return dict(reason="scale")
    r,d=law[0]
    factors={}
    for p in (3,5):
        base=d//p if d%p==0 else d
        options=fit(p,r,base,packets[p])
        if len(options)!=1:
            return dict(reason="factor")
        factors[p]=options[0]
    eta3,c3,b3=factors[3]
    eta5,c5,b5=factors[5]
    signs=[(u,v,e) for u,v,e in product(candidates(3,d),candidates(5,d),[-1,1])
           if eta3==e*(v or 1) and eta5==e*(u or 1)]
    prior=len(signs)
    if prior>1:
        # The common frequency is already in both clocks. For a tie,
        # compare absolute amplitudes, without matching complex phases.
        def restored(p,sign):
            _,a,b=factors[p]
            t=height(p,0)
            z=phase(-t,p)
            return abs(signal(packets[p][0])*(1+sign*z)/(1+a*z/arb(p).sqrt()+b*z*z/p))
        signs=[(u,v,e) for u,v,e in signs if (restored(3,u)-restored(5,v)).contains(0)]
    if len(signs)!=1:
        return dict(reason="sign",prior=prior)
    u,v,e=signs[0]
    return dict(r=r,d=d,factors=[[h,box(a),box(b)] for h,a,b in (factors[3],factors[5])],
                prior=prior,copy=[u,v],base_sign=e,sign=e*(u or 1)*(v or 1))


if __name__=="__main__":
    ctx.prec=192
    check=sys.argv[1:]==["--check"]
    need(check or not sys.argv[1:],"args")
    guard(["common","clock3","clock5","local3","local5"]+(["factors"] if check else []),"factors")
    records=read("common")
    panel={p:[a[:1]+b for a,b in zip(read("clock"+str(p)),read("local"+str(p)),strict=True)]
           for p in (3,5)}
    result=[decide(v["first"],{p:w[i] for p,w in panel.items()}) for i,v in enumerate(records)]
    save("factors",result,check)
    print("resolved",len([v for v in result if "sign" in v]),"ties before amplitudes",
          sum(v.get("prior",0)>1 for v in result))
