"""Compile measurements using only discriminant, grid and error law.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: d, normalization, completed-wave symmetry, coefficient envelope and tolerances.
VERIFICATION INPUTS: none. No character model, wave column, response or label table.
"""
from functools import lru_cache
from base26 import R,C,EPS,U,JMAX,ctx,need,save,read,pin,up,dot
ctx.prec=256
STEP=R(1)/2
PER=2*R.pi()/STEP
SHIFT=R(5)/4


def scale(d):
    return R(d).sqrt()/(2*R.pi())


@lru_cache(None)
def gamma(d,j):
    s=C(R(1)/2,STEP*j)
    return C(scale(d))**s*s.gamma()


@lru_cache(None)
def scale_node(d,k,i):
    A=scale(d)
    x=R(k)/2-i*R(2).log()
    if not x*A>1:
        return None
    u=(A*x).log()
    if not 2*u<PER:
        return None
    z=(-x).exp()
    # For |u+mP| >= P-u each successive absolute image is at least P
    # farther from the origin in the two bounding sequences.
    v=PER-u
    h=v.exp()/A
    q=(-h).exp()
    ratio=(PER/2-h*(PER.exp()-1)).exp()
    need(ratio<1 and h>1,"alias monotonicity")
    alias=2*(v/2).exp()*q/(1-q)**2/(1-ratio)
    amp=(-u/2).exp()/z**2/2
    return z,u,amp,alias


@lru_cache(None)
def high(d,j):
    A=scale(d)
    c=SHIFT.cos()
    q=(-c/A).exp()
    bound=2*A*q/(c*(1-q)**2)
    return (2*bound/PER)*(-SHIFT*STEP*(j+1)).exp()/(1-(-SHIFT*STEP).exp())


def lagrange(zs):
    w=[]
    for a in zs:
        v=R(1)
        for b in zs:
            if b is not a:
                v*=b/(b-a)
        w.append(v)
    for k in range(len(zs)):
        need(abs(dot(w,[z**k for z in zs])-int(k==0))<R(2)**-160,"interpolation")
    return w


def model(d,k,r):
    nodes=[scale_node(d,k,i) for i in range(r)]
    if None in nodes:
        return None
    zs,us,amps,aliases=zip(*nodes)
    weights=lagrange(zs)
    factors=[a*b for a,b in zip(weights,amps,strict=True)]
    ratios=[z/(1-z) for z in zs]
    rem=(r+2+sum(ratios))/2
    for z in ratios:
        rem*=z
    offset=-sum(w/(2*z) for w,z in zip(weights,zs,strict=True))
    alias=dot(list(map(abs,factors)),aliases)
    norm=sum(map(abs,factors))
    filt=[]
    noise=[]
    gain=R(0)
    for j in range(JMAX+1):
        # The completed value is real. Combine node projections before
        # charging the two componentwise input errors of this one height.
        h=gamma(d,j)*dot(factors,[(STEP*j*u).cos() for u in us])*(1 if j==0 else 2)/PER
        filt.append((h.real,-h.imag))
        gain+=abs(h.real)+abs(h.imag)
        noise.append(gain)
    return rem,alias,norm,offset,filt,noise


def radius(d,k,r,part,bits,j):
    rem,alias,norm,_,_,noise=part
    terms=[up(x) for x in (rem,alias,norm*high(d,j),noise[j]/(2**bits))]
    return dict(k=k,r=r,J=j,terms=terms,bound=sum(terms))


def choose(d,bits):
    candidates=[]
    for r in range(1,7):
        for k in range(4,37):
            part=model(d,k,r)
            if part is not None:
                candidates.append((k,r,part))
    def options(j):
        return [radius(d,k,r,part,bits,j) for k,r,part in candidates]
    def order(c):
        return c["bound"],c["r"],c["k"]
    curve=[]
    pick=None
    for j in range(JMAX+1):
        row=options(j)
        best=min(row,key=order)
        curve.append([min(t["bound"] for t in row if t["r"]==r) for r in range(1,7)])
        if pick is None and 100*best["bound"]<=99*EPS:
            pick=best
    arms=[]
    for j in [pick["J"] if pick else JMAX,JMAX]:
        row=options(j)
        arms.append([min([c for c in row if c["r"]==r],key=order) for r in range(1,7)])
    return dict(bits=bits,chosen=pick,arms=arms,curve=curve,menu=len(candidates))


def main():
    entries=[]
    need(read("routes")["protocol"]==pin("PLAN.md"),"protocol")
    for panel in read("routes")["panels"]:
        d=panel["d"]
        designs=[choose(d,k) for k in (24,36,68)]
        for result in designs:
            print(d,result["bits"],result["chosen"],[round(a["bound"]/EPS,5)
                    for a in result["arms"][0][:2]],flush=True)
        entries.append(dict(d=d,designs=designs))
    save("design",dict(panels=entries,reader=pin("design26.py"),routes=pin("routes.json"),
                       units=pin("base26.py"),unit=U,tolerance=EPS))


if __name__=="__main__":
    main()
