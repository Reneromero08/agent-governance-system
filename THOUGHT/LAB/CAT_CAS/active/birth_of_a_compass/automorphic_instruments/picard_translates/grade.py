"""Score independently checked full amplitudes and the frozen free fit.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: single-channel Picard direction from spatial translation and modular inversion
OFF-FRAME: occupied full-level Gaussian waves, registered order four, bounded degree and frequency search
"""
from reader import *
def grade(data):
    results=[]
    for (i,j),r,d in zip(get("key"),data,get("direct"),strict=True):
        if j<0:
            need(r["intact"] and len(r["models"])==18 and not d,"intact")
            need(all(unrect(b).contains(0) and unrect(c).contains(0) for _,b,c in r["models"]),"zero")
            continue
        a=split[j]
        n=norm(a)
        w=phase(a)
        lam=unpack(refs[i]["traces"][j])
        need(not r["intact"],"unmasked")
        need(len(d)==1 and d[0][0]==j and unpack(d[0][1]).overlaps(lam),"direct")
        u,v=next((unrect(h),unrect(b)) for q,h,b in r["models"] if n==q)
        y=-u*w.conjugate()*arb(n).sqrt()
        z=v*w.conjugate()**2*n
        need(y.overlaps(acb(lam)) and z.contains(1),"physical fit")
        one=len(r["models"])==1
        sign=not v.imag.contains(0)
        need(not sign or v.imag*(w*w).imag>0,"sign")
        delta=up(abs(z-1))
        results.append(dict(i=i,j=j,n=n,candidates=[q for q,*_ in r["models"]],
                            unique=one,sign=sign,ray=one and sign,
                            determinant=delta,precise=one and sign and delta<=3*Z//100,
                            real=up(abs(z.real-1)),trace=box(y.real),
                            center=rect(v*n),usable=r["count"]))
    return sorted(results,key=lambda x:(x["j"],x["i"]))
def stats(rows):
    return [len(rows)]+[sum(r[k] for r in rows) for k in ("unique","sign","ray","precise")]+[
        max(r["determinant"] for r in rows)/Z]
if __name__=="__main__":
    refs=get("reference")
    out=list(map(grade,get("free")))
    for r in out:
        print(stats(r),[stats([v for v in r if v["n"]==n]) for n in (5,13,17)])
        print("extra",[(v["i"],v["j"],v["candidates"]) for v in r if not v["ray"]])
    for n in (5,13,17):
        k,dt=step(n)
        print("n,k,end",n,k,ceil(4/dt))
    record("grade",out)
