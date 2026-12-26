"""Choose a filter from a target row before any wave is sampled.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: shell identities, field, grid, precision and the E26 wave envelope.
VERIFICATION INPUTS: none. No template, grading weights or samples.
"""
from functools import lru_cache
import sys
from base27 import R,ctx,HERE,JMAX,EPS,read,save,need,pin,dot,up
sys.path.insert(0,str(HERE.parent/"amplitude"))
from design26 import STEP,PER,scale,gamma,high
ctx.prec=416
BITS=(36,68,112)


@lru_cache(None)
def node(d,b,i):
    z=R(i)/(2**b)
    u=(-z.log()*scale(d)).log()
    need(u>0 and 2*u<PER,"scale")
    v=PER-u
    h=v.exp()/scale(d)
    rate=(PER/2-h*(PER.exp()-1)).exp()
    need(h>1 and rate<1,"alias")
    q=(-h).exp()
    alias=2*(v/2).exp()*q/(1-q)**2/(1-rate)
    kernel=[(j*STEP*u).cos() for j in range(JMAX+1)]
    return z,(-u/2).exp()/(2*z**2),alias,kernel


@lru_cache(None)
def lagrange(r,i):
    # Coefficients of the Lagrange polynomial in the integer variable 2^b z.
    poly=[1]
    den=1
    for j in range(1,r+1):
        if j!=i:
            den*=i-j
            poly=[x-j*y for x,y in zip([0]+poly,poly+[0],strict=True)]
    return poly,den


def interpolate(formula,b,r):
    denom,offset,*row=formula
    need(not any(row[r:]),"degree")
    weights=[]
    for i in range(1,r+1):
        poly,den=lagrange(r,i)
        weights.append(R(sum(c*poly[k]*(1<<(b*k)) for k,c in enumerate(row[:r])))/(denom*den))
    for k in range(r):
        target=R(row[k] if k<len(row) else 0)/denom
        reproduced=dot(weights,[(R(i)/2**b)**k for i in range(1,r+1)])
        need(abs(reproduced-target)<R(2)**-180,"polynomial reproduction")
    return R(offset)/denom,weights


def envelope(formula,d,b,r):
    base,weights=interpolate(formula,b,r)
    zs,amp,aliases,kern=zip(*(node(d,b,i) for i in range(1,r+1)))
    # Charge each unknown coefficient once across all nodes. Bound the
    # remaining absolute tail by the geometric derivative at each node.
    term=[w*z**r for w,z in zip(weights,zs,strict=True)]
    rem=R(0)
    for m in range(r,r+32):
        rem+=(m+2)*abs(sum(term))/2
        term=[v*z for v,z in zip(term,zs,strict=True)]
    K=r+32
    rem+=sum(abs(v)*((K+2)-(K+1)*z)/(2*(1-z)**2) for v,z in zip(term,zs,strict=True))
    offset=base-sum(w/(2*z) for w,z in zip(weights,zs,strict=True))
    factors=[a*w for a,w in zip(amp,weights,strict=True)]
    alias=dot(list(map(abs,factors)),aliases)
    norm=sum(map(abs,factors))
    filt=[]
    noise=[]
    gain=R(0)
    for j,row in enumerate(zip(*kern,strict=True)):
        h=gamma(d,j)*dot(row,factors)*(2 if j else 1)/PER
        filt.append((h.real,-h.imag))
        gain+=abs(h.real)+abs(h.imag)
        noise.append(gain)
    return rem,alias,norm,noise,offset,filt


def budget(part,d,b,r,j,bits):
    rem,alias,norm,noise,_,_=part
    terms=[up(x) for x in (rem,alias,norm*high(d,j),noise[j]/2**bits)]
    return dict(b=b,r=r,J=j,terms=terms,bound=sum(terms))


def design(formula,d):
    if not formula:
        return None
    min_r=max(i+1 for i,v in enumerate(formula[2:]) if v)
    baseline=[]
    winners={str(bits):None for bits in BITS}
    best={str(bits):None for bits in BITS}
    def key(e):
        return (e["J"],e["bound"],e["r"],e["b"])
    for r in [min_r]+list(range(8,25,2)):
        for b in range(5,12):
            part=envelope(formula,d,b,r)
            if r==min_r:
                baseline.append(budget(part,d,b,r,JMAX,112))
                continue
            for bits in BITS:
                k=str(bits)
                for j in range(JMAX+1):
                    v=budget(part,d,b,r,j,bits)
                    if best[k] is None or v["bound"]<best[k]["bound"]:
                        best[k]=v
                    if 100*v["bound"]<=99*EPS:
                        if winners[k] is None or key(v)<key(winners[k]):
                            winners[k]=v
                        break
    return dict(first=winners,best_if_failed={k:best[k] for k in winners if not winners[k]},
                baseline=min(baseline,key=key))


def main():
    fields=read("geometry")
    need(fields["plan"]==pin("PLAN.md") and fields["compiler"]==pin("geometry27.py"),"plan")
    out=[]
    for p in fields["panels"]:
        d=p["d"]
        specs={}
        for name,task in p["tasks"].items():
            specs[name]=e=design(task["shell"]["formula"],d)
            print(d,name,[(v["J"]+1,v["b"],v["r"]) if v else None for v in e["first"].values()]
                  if e else "off span",flush=True)
        out.append(dict(d=d,specs=specs))
    save("design",dict(panels=out,geometry=pin("geometry.json"),program=pin("design27.py"),
                       units=pin("base27.py")))


if __name__=="__main__":
    main()
