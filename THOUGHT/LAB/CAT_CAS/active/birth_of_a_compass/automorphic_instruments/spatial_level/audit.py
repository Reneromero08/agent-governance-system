"""Grade the sealed readings, recompute with Poisson and the old short prefix.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test level descent and separate committed dilation rivals with spatial measurements
OFF-FRAME: holomorphic weight-one congruence cusp forms, common prefix and spatial access
"""
from shared import *
from flint import arb_mat
from math import isqrt
ctx.prec=290
PI=R.pi()
V=[R(0)]+[a+b*(R(5).sqrt()-1)/2 for a,b in load("../outside_inventory/signal")["coefficients"]]


def independent(z):
    # Use the original wave's inversion law separately for each copy.
    inv=-1/(D*z)
    pref=C(1)
    if inv.imag>z.imag:
        pref=C(0,1)/(R(D).sqrt()*z)
        z=inv
    logq=C(-z.imag,z.real)*2*PI
    m=min(4096,int(float(110/(-logq.real)))+1)
    u=logq.real.exp()
    err=R(0,((m+1)*u**(m+1)/(1-u)**2).upper())
    w=isqrt(m)+1
    small=[(j*logq).exp() for j in range(w)]
    large=[(j*w*logq).exp() for j in range(w)]
    return pref*(C(err,err)+sum(V[j]*small[j%w]*large[j//w] for j in range(1,m+1) if V[j]))


def column(p,z):
    r=R(p)
    mid=-2*(R(5)*r.log()/4).cos()/(r*r*r.sqrt())
    return independent(p*z)+mid*independent(p*p*z)+independent(p**3*z)/p**5


def design(H,t):
    p=C(-1,t)/H
    u=C(1,1/t)/H
    return [p,u]+([(pow(3,-1,D)-1/C(2,t))/D] if H==D else [])


def grade():
    c=load("committed")
    data=load("raw")
    v=load("verdict")
    t=height(load("coin")["seed"])
    fixed=R(39)/20
    F=[[column(p,z) for p in c["spoof"]] for z in design(D,fixed)]
    B=[[f(x) for x in row] for row in F for f in (lambda a:a.real,lambda a:a.imag)]
    # Normalize to -1 for the last coefficient and solve instead of cofactors.
    sol=arb_mat([r[:-1] for r in B]).solve(arb_mat([[r[-1]] for r in B]))
    coeff=[sol[i,0] for i in range(6)]+[R(-1)]
    need(all(abs(x)<1 for x in coeff[:-1]),"normalization")
    count=0
    worst=0
    for H,h,rows in [(D,fixed,data["announced"])]+list(zip(SCALE,[t]*9,data["fresh"],strict=True)):
        pts=design(H,h)
        first=independent(pts[0])
        for i,z in enumerate(pts):
            base=independent(z) if i<2 else -(2+C(0,h))*first
            expected=[base]+[base+column(p,z) for p in c["single"]]
            expected.append(base+sum(a*column(p,z) for a,p in zip(coeff,c["spoof"])))
            for k,j in enumerate(c["order"]):
                delta=abs(expected[j]-value(rows[k][i]))
                need(delta<R("1e-17"),"independent spatial comparison")
                worst=max(worst,float(delta.upper()))
                count+=1
    order=[v[c["order"].index(j)] for j in range(len(v))]
    control=order[0]
    combo=order[-1]
    need(not control["announced"]["reject"] and control["first"] is None,"control")
    need(not combo["announced"]["reject"] and combo["first"]==0,"spoof")
    matches=[r["fresh"][max(0,j-1)]["gap"][0] for j,r in enumerate(order[1:-1])]
    need(min(matches)>.0003 and order[-2]["first"]>0,"scale")
    need(len({pow(3,i,D) for i in range(D-1)})==D-1,"generator")
    need(3*int(c["max_level"]).bit_length()<=894,"height grid")
    # Uniform lower bound for the ranges in LAW.md.
    b=R("0.356")
    need((-PI*4097/D).exp()<b and (-4*PI/R("1.9")).exp()>R(".00134"),"main")
    need(b**3*(4-3*b)/(1-b)**2<R(".32"),"tail")
    need((-2*PI*4097/D*(R("1.9")-1/R("1.9"))).exp()<R(".059"),"attenuation")
    need(R(".00134")*(R(".68")/2-R(".059")/(1-b*R(".059"))**2)>R(".00037"),"lower")
    return dict(height_display=float(t),checked=count,worst_upper_display=worst,
                announced=sum(r["announced"]["reject"] for r in order),
                fresh=sum(r["first"]==0 for r in order),
                schedule=sum(r["first"] is not None for r in order),
                first=[r["first"] for r in order],smallest_matching=min(matches),
                cofactor_gap=combo["fresh"][0]["gap"],remote_gap=order[-2]["fresh"][0]["gap"])


if __name__=="__main__":
    result=grade()
    print(result)
    save("checked",result)
