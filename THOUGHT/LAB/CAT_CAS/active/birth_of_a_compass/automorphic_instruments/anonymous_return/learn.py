"""Recover a polynomial shift and the remaining periodic part, without labels.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer partner, center, shift polynomial and periodic remainder from two anonymous banks of complex values
OFF-FRAME: finite reflection search, bounded polynomial and Fourier families, canonical gamma interpolator, high precision
"""
from wire import *
from flint import acb_poly as Poly, acb_mat as M
import math
pi=R.pi()
def progression(values,step):
    return [b/a for a,b in zip(values,values[step:])]
def fit(rows,h):
    trial=progression(rows[0],h)
    for degree in range(7):
        trial=[y-x for x,y in zip(trial,trial[1:])]
        if any(not z.contains(0) for z in trial):
            continue
        pts=[pos(x,levels[0]) for x in high[:degree+1]]
        p=Poly.interpolate(pts,progression(rows[0],h)[:degree+1],algorithm="newton")
        if p[degree].contains(0):
            continue
        if all((p(pos(x,t))-v).contains(0) for t,row in zip(levels,rows)
               for x,v in zip(high,progression(row,h))):
            return p
    return None
def general(p,h):
    # Universal interpolation of P(s) = a times product(s-r). No factor roster.
    n=p.degree()
    a=p[n]*h**n
    loga=(-a).log()+C(0,pi) if a.real<0 else a.log()
    roots=p.roots(tol=1e-32,maxprec=512)
    def f(z):
        return (loga*z/h).exp()*math.prod(((z-r)/h).gamma() for r in roots)
    return f,roots
def wave(z,h,j):
    return (C(0,2*j*pi)*z/h).exp()
def unpack_law(model):
    p=Poly([dec(a) for a in model["poly"]])
    h=model["step"]
    f,_=general(p,h)
    return f,h,[(i,dec(a)) for i,a in model["terms"]]
def learn_period(rows,p,h):
    f,roots=general(p,h)
    pts=[pos(3,t) for t in levels]
    vals=[row[0]/f(z) for row,z in zip(rows,pts)]
    grid=[(pos(x,t),r/f(pos(x,t))) for t,row in zip(levels,rows) for x,r in zip(high,row)]
    for count in range(1,6):
        js=[0,-1,1,-2,2][:count]
        v=M([[wave(z,h,j) for j in js] for z in pts[:count]]).solve(M([[x] for x in vals[:count]]))
        coeff=[(j,v[i,0]) for i,j in enumerate(js)]
        if all((r-sum(a*wave(z,h,j) for j,a in coeff)).contains(0) for z,r in grid):
            need(all(a.is_finite() for _,a in coeff),"period singular")
            return dict(step=h,poly=[enc(x) for x in p.coeffs()],
                roots=[enc(z) for z in sorted(roots,key=lambda x:(float(x.real),float(x.imag)))],
                terms=[[j,enc(a)] for j,a in coeff],base=enc(vals[0]))
    return None
def run():
    guard(["banks"],"fit")
    bank=load("banks")
    a,b=[[[[unpack(z) for z in row] for row in sheet] for sheet in bank[k]] for k in "ab"]
    answer=[]
    for highrows in a:
        options=[]
        for j,lowrows in enumerate(b):
            for center in range(3):
                ratios=[[lo[low.index(center-x)]/y for x,y in zip(high,hi)]
                        for hi,lo in zip(highrows,lowrows)]
                need(all(z.is_finite() and not z.contains(0) for row in ratios for z in row),"singular input")
                for h in (1,2):
                    p=fit(ratios,h)
                    if p is not None:
                        model=learn_period(ratios,p,h)
                        options.append(dict(j=j,b=center,h=h,degree=p.degree(),model=model))
        pairs={(o["j"],o["b"]) for o in options if o["model"] is not None}
        answer.append(dict(options=options,selected=next((i for i,o in enumerate(options)
                             if o["model"] is not None),None) if len(pairs)==1 else None))
    save("fit",answer)
    for i,row in enumerate(answer):
        print(i,row["selected"],[(o["j"],o["b"],o["h"],o["degree"],len(o["model"]["terms"]) if o["model"] else 0) for o in row["options"]])
if __name__=="__main__":
    run()
