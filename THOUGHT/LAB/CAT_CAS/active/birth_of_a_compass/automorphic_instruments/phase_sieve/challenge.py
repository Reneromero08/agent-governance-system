"""Choose an unseen phase after certifying the drift, traces and determinants.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: read simultaneous good-prime losses in a noisy critical-line phase
OFF-FRAME: known gamma family, bounded conductor and erasures, unit local roots with real sum and determinant
"""
from units import *
from functools import lru_cache
catalog=[(i,1) for i in range(-2,3)]+[(0,-1)]
@lru_cache(None)
def local(b,a,d,j):
    x=acb(b)**acb(-arb(1)/2,-arb(j)/32)
    z=1-a*x+d*x*x
    return z/z.conjugate()
def signal(n,items,eps,j):
    z=eps*acb(0,-arb(n).log()*j/32).exp()
    for b,a,d in items:
        z*=local(b,a,d,j)
    return z
def alternatives(items,bases):
    if not items:
        return [[[b,a,d]] for b in bases for a,d in catalog]
    rows=[]
    for i,(b,a,d) in enumerate(items):
        other=items[:i]+items[i+1:]
        rows.append(other)
        for u,v in catalog:
            if (a,d)!=(u,v):
                rows.append(other+[[b,u,v]])
    return rows
def one(row,tape):
    items=[]
    for x in row["bases"]:
        if len(x["d"])>1 or len(x["a"])>1:
            return None
        if x["d"][0]:
            items.append([x["b"],x["a"][0],x["d"][0]])
    if len(row["level"])!=1:
        return None
    n=row["level"][0]
    eps=None
    for j,z in zip(ticks,tape,strict=True):
        if z is None:
            continue
        u=acb(0,arb(z)/10000).exp()
        w=signal(n,items,1,j)
        s=1 if abs(u-w)<1 else -1
        need(abs(u-s*w)<arb(".000201") and eps in (None,s),"forward check")
        eps=s
    rivals=alternatives(items,[x["b"] for x in row["bases"]])
    def distance(k):
        j=(129*8+k)*4
        z=signal(n,items,eps,j)
        return min(abs(z-signal(n,t,eps,j)).lower() for t in rivals)
    margins=[distance(k) for k in range(65)]
    ask=max(range(65),key=lambda k:margins[k])
    return dict(n=n,items=items,eps=eps,ask=ask,rivals=len(rivals),
                margins=[box(x) for x in [margins[0],margins[ask]]],
                prediction=[rect(signal(n,items,eps,(129*8+k)*4)) for k in (0,ask)])
if __name__=="__main__":
    protect(["harmonics","angles"],"sealed")
    data=[one(r,t) for r,t in zip(get("harmonics"),get("angles"),strict=True)]
    print("abstentions",data.count(None))
    record("sealed",data)
