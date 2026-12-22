"""Response diameters from the discrete law. Never read the observed amplitudes.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error reader.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the reflection law with no trusted list of clean masks
OFF-FRAME: integer scale ceiling, scalar completion, local independence outside the scale
"""
from functools import cache
from collections import Counter
import sys
from flint import arb,acb,arb_mat,ctx
from infer import base,coeff,free,wave
from observe import guard,height,read,save,need
ctx.prec=208
eps=arb("1e-18")


@cache
def reference(k,i,p,j,d):
    t=height(p,j) if j<5 else arb(2*j-9)*arb.pi()/(2*arb(d).log())
    u=acb(p)**acb(arb("-0.5"),-t)
    return t,base(k,i,"0.5",t)*(1-coeff(k,i,p)*u+u*u)


def norms(left,output):
    # A real equation for each retained scalar component.
    def row_norms(a):
        return [sum(abs(a[r,j]) for j in range(a.ncols())) for r in range(a.nrows())]
    raw=row_norms(left)
    tr=row_norms(output*left)
    def combine(r):
        return (r[0]**2+r[1]**2).sqrt()
    return [max(raw,key=float),combine(tr[:2]),combine(tr[2:])]


def bounds(values):
    return [float((v*2*eps).upper())*1.000000001 for v in values]


@cache
def certify(k,i,p,d,sign):
    hs=free(d,sign)
    m=len(hs)
    if not m:
        return dict(initial=[0]*3,angles=[0]*3)
    def pairs(f):
        return [f(h)+(sign*f(d//h) if h*h!=d else 0) for h in hs]
    def realrows(zs):
        return [[v.real for v in zs],[v.imag for v in zs]]
    z=acb(arb("0.19"),1)/arb(d).sqrt()
    s=acb(arb("0.37"),arb("1.91"))
    L=base(k,i,"0.37",s.imag)
    out=arb_mat(realrows(pairs(lambda h:L*acb(h)**(arb("0.5")-s)))+
                realrows(pairs(lambda h:(h*z.imag)**(k//2)*wave(k,i,z*h))))
    rows=[]
    for q in (2,3,5,7,11):
        for j in range(5 if q==p else 3):
            t,y=reference(k,i,q,j,1)
            rows.extend(realrows(pairs(lambda h:y*acb(h)**acb(0,-t) if h%q else acb(0))))
    A=arb_mat(rows)
    T=A.mid().transpose()
    initial=None
    if not (T*A).det().contains(0):
        B=(T*A).solve(T)
        initial=bounds(norms(B,out))
    # The fresh subsystem is one-dimensional over R per complex row.
    angular=[]
    for j in range(m):
        t,y=reference(k,i,p,j+5,d)
        def at(h):
            phi=t*(arb(d).log()/2-arb(h).log())
            trig=phi.cos() if sign==1 else phi.sin()
            return abs(y)*trig*(1 if h*h==d else 2)
        angular.append([at(h) for h in hs])
    C=arb_mat(angular)
    inv=C.inv()
    gain=norms(inv,out)
    # A signed vector in response coordinates realizes the row sum
    # for one hidden parameter, even with circular complex noise.
    u=max(range(m),key=lambda h:float(sum(abs(inv[h,j]) for j in range(m))))
    vector=[1 if inv[u,j].mid()>0 else -1 for j in range(m)]
    x=inv*arb_mat([[a] for a in vector])
    witness=eps*abs(x[u,0])
    need(abs(witness-eps*gain[0])<arb("1e-29"),"row norm witness")
    return dict(initial=initial,angles=bounds(gain),coordinate=hs[u],directions=vector,
                radius_lower=float(witness.lower())*0.999999999)


if __name__=="__main__":
    check=sys.argv[1:]==["--check"]
    need(check or not sys.argv[1:],"args")
    guard(["local"]+(["diameters"] if check else []),"diameters")
    states=Counter(tuple(v[q] for q in ("k","i","p","d","sign")) for v in read("local"))
    report=[]
    for state,n in sorted(states.items()):
        entry=certify(*state)
        report.append(dict(state=list(state),count=n,**entry))
    for key in ("initial","angles"):
        vals=[row[key] for row in report for _ in range(row["count"]) if row[key] is not None]
        print(key,len(vals),[max(z) for z in zip(*vals)],
              [sum(a<tol for a in z) for z,tol in zip(zip(*vals),(1e-8,1e-7,1e-7))])
    print("angle witnesses",sum(z["count"] for z in report if z.get("radius_lower",0)>1e-8))
    save("diameters",report,check)
