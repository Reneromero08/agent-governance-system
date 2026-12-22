"""Post-forecast interpretation of two learned signatures. No source access.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer partner, center, shift polynomial and periodic remainder from two anonymous banks of complex values
OFF-FRAME: finite reflection search, bounded polynomial and Fourier families, canonical gamma interpolator, high precision
"""
from learn import *
guard(["fit"],"signatures")
def nearest(v):
    n=int((v+R("0.5")).floor().unique_fmpz())
    need(abs(v-n)<R("1e-16"),"integer fit")
    return n
def parse(o):
    m=o["model"]
    h=m["step"]
    degree=len(m["poly"])-1
    a=abs(dec(m["poly"][-1]))
    delta=R(1-o["b"])/2
    roots=[dec(z) for z in m["roots"]]
    if h==1:
        need(degree==2,"simple complex factor")
        k=nearest(abs(roots[0]-roots[1])+1)
        return dict(weight=k,scale=nearest(a*(2*pi)**2))
    d=degree//2
    conductor=nearest(a.sqrt()*(2*pi)**d)
    # With w=exp(-pi*i*s), clear negative powers. Only nonzero roots matter.
    terms={-j:dec(v) for j,v in m["terms"]}
    poly=Poly([terms[j] for j in range(min(terms),max(terms)+1)])
    need(poly.degree()==d,"period degree")
    slots=[]
    for r in poly.roots(tol=1e-22,maxprec=512):
        signed=r*C(0,-pi*delta).exp()
        need(signed.imag.contains(0) and not signed.real.contains(0),"not real orientation")
        shift=-abs(r).log()/pi
        need(all(any((x+delta+j+C(0,shift)).contains(0) for x in roots) for j in (0,1)),"pairing")
        slots.append([enc(C(shift))[0],int(signed.real>0)])
    return dict(conductor=conductor,slots=sorted(slots,key=lambda v:float(R(v[0]))))
answer=[None if r["selected"] is None else parse(r["options"][r["selected"]]) for r in load("fit")]
save("signatures",answer)
print([x and x.get("conductor",x.get("weight")) for x in answer])
