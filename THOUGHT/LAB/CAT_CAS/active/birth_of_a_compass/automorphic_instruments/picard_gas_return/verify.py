"""Second arithmetic check on the frozen equations, including raw sensor fees.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error read.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer both missing orientations from depleted Picard gas
OFF-FRAME: supplied full-level reflection, coprime products and spectrum
"""
from pathlib import Path
from hashlib import sha256
from flint import arb,acb,ctx,fmpq_mat as Mat,fmpq as Q
from functools import lru_cache
import json,sys
from gas import gamma,PI,R,tail,need

S = 10**16
U = 10**12


def control():
    for n in (0,4):
        with ctx.workprec(512):
            v = (PI()*arb(R)/2).exp()*acb(2*PI()).bessel_k(acb(0,arb(R))).real
        g = gamma(n)
        z = sum((2 if j else 1)*t.real for j,t in enumerate(g))
        bad = sum((2 if j else 1)*(t*acb(0,j*PI().log()/4).exp()).real for j,t in enumerate(g))
        need(abs(z-v)<arb("1e-25") and abs(bad-v)>arb("0.1"),"unit transform")
    # Analytic bounds in the proof, uniform over both harmonics.
    L = 8*PI()
    need(2*arb("1e56")*(-9*L).exp()<arb("1e-30"),"lower aliases")
    theta = arb(5)/4
    factor = (33*PI()).exp()*5040**2/theta.cos()**16
    need(2*50000*factor*16*(-theta*192).exp()/(1-(-theta/4).exp())<arb("1e-30"),"frequency tail")


@lru_cache(None)
def fee(p,j,k,n):
    # A user given only point disks at R0 can charge for the entire
    # spectral interval without knowing any individual coefficients.
    y = (arb(k)/32).exp()*arb(p**j).sqrt()
    g = gamma(n)
    cost = arb("1e-25")+arb("1e-24")*y**-11*(2*sum(map(abs,g)))
    cost += 2*tail(22,y,n)
    for a in range(1,23):
        for b in range(23):
            m = a*a+b*b
            if m>484 or m%p==0:
                continue
            rho = arb(m).sqrt()
            r = []
            for h in (2,6,16,38,70,95,120,140):
                v = arb(h)/100
                t = 2*PI()*rho*y*v.sin()
                r.append(((66*v-t).exp()*(v*(PI()/(2*t)).sqrt()+1/t)).upper())
            cost += 650*rho**(n+1)*y**(n+1)*min(r)/10**10
    return int((cost*S).upper().ceil().unique_fmpz())


def absolute(x):
    return Mat([[abs(t) for t in row] for row in x.tolist()])


def solve(d,mode):
    p,J = d["p"],d["J"]
    n = 4 if mode else 0
    D = J*(2 if mode else 1)
    entries = {}
    for t in d["samples"]:
        j,k = t["j"],t["k"]
        e = 2*fee(p,j,k,n)
        for c,(a,b) in enumerate(t["v"]):
            sign = mode if c==2 else 1
            entries[j,k,c] = (sign*Q(a+b,2*S),Q(b-a+2*e,2*S))
    rows,radii = [],[]
    for k in range(8):
        for imag in ([0,1] if mode else [0]):
            if not k and not imag:
                continue
            line,width = [],[]
            for j in range(J+1):
                for i in ([0,1] if j and mode else [0]):
                    c = (1+(i^imag)) if mode else 0
                    a,r = entries[j,k,c]
                    b,s = entries[j,-k,c]
                    sign = (-1 if not j else 1)*(-1 if i>imag else 1)
                    line.append(sign*(a+(1 if imag else -1)*b))
                    width.append(r+s+(0 if j else Q(2*d["tail"][int(bool(mode))],S)))
            rows.append(line)
            radii.append(width)
    a,E = [Mat([v[1:] for v in group]) for group in (rows,radii)]
    b,e = [Mat([[v[0]] for v in group]) for group in (rows,radii)]
    at = a.transpose()
    left = (at*a).solve(at)
    eye = Mat([[int(i==j) for j in range(D)] for i in range(D)])
    need(left*a==eye,"left inverse")
    x = left*b
    t = absolute(left)*E
    need(all(sum(r)<1 for r in t.tolist()),"contraction")
    bound = (eye-t).inv()
    need(all(v>=0 for v in bound.entries()),"monotone inverse")
    rad = bound*absolute(left)*(e+E*absolute(x))
    need(all(v>=0 for v in (e+E*(absolute(x)+rad)+absolute(a)*rad-absolute(a*x-b)).entries()),"residual")
    return [arb(x[i,0],rad[i,0]) for i in range(D)]


def box(v):
    def lo(z):
        return int((z*U).lower().floor().unique_fmpz())
    return [lo(v),-lo(-v)]


def certify():
    ctx.prec=224
    control()
    raw = Path("panel.json").read_bytes()
    need(sha256(raw).hexdigest()=="045638267f9345d3feead6c8d06f1d65060035854a57953471c74291cb31a5d9","panel")
    data = json.loads(raw)
    need(data["scale"]==S,"scale")
    out = []
    for d in data["masks"]:
        p = d["p"]
        root = arb(p).sqrt()
        angle = (arb(1)/2 if p==5 else arb(2)/3).atan()*4
        radial = solve(d,0)
        sums = [box(v*root**(j+1)) for j,v in enumerate(radial)]
        for mode in (1,-1):
            a,b,c,h = solve(d,mode)[:4]
            add = root*a/angle.cos()
            sub = -root*b/angle.sin()
            X = [(add+t*sub)/2 for t in (1,-1)]
            add2 = (p*c-X[0]*X[1])/(2*angle).cos()
            sub2 = -p*h/(2*angle).sin()
            Y = [(add2+t*sub2)/2 for t in (1,-1)]
            out.append(dict(norm=p,branch=mode,radial=sums,prime=list(map(box,X)),
                            square=list(map(box,Y)),determinant=[box(x*x-y) for x,y in zip(X,Y)]))
    return dict(scale=U,rows=out)


if __name__=="__main__":
    v = certify()
    path = Path("enclosure.json")
    if sys.argv[1:]==["--check"]:
        need(v==json.loads(path.read_text()),"enclosure")
    else:
        need(not sys.argv[1:],"arguments")
        path.write_text(json.dumps(v,indent=1)+"\n")
    print(v)
