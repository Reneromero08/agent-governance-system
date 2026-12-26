"""Retrospective independent enclosure over every real tempered weight-one trace.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the missing local response, completion and channel matching from complex gas measurements
OFF-FRAME: bounded gamma and reflection search, entire prime erasure, scalar global transport, calibrated complex values
"""
from cube_grid import *
from faces import product


def proof(p,sigma):
    mask=15 if p not in PRIMES else 15^(1<<PRIMES.index(p))
    sites=list(places())
    where=[0,16,8,4,12,2,6,10,14,1,3,5,7,9,11,13,15]
    limit=R("1e-10")
    pairs=[]
    for j in where:
        blocks=[]
        for m in range(16):
            if m&~mask:
                continue
            z=C(sigma,sites[17*m+j])
            x=(-z*R(p).log()).exp()
            y=1/(p*x)
            # (1-t X+X^2) = X (X+1/X-t). Keep constants separate.
            if m.bit_count()%2:
                x,y=y,x
            blocks.append((x,y))
        pairs.append(blocks)
    def factors(d):
        return [(prod(x/y for x,y in block),[(1/x+d*x,1/y+d*y) for x,y in block]) for block in pairs]
    def separated(table,t):
        for j,(v,block) in enumerate(table):
            a,b=v,C(1)
            for x,y in block:
                a*=x-t
                b*=y-t
            if abs(a-b)>limit*abs(b):
                return where[j]
        return None
    minus=separated(factors(-1),R(0))
    need(minus is not None,"negative sign")
    data=factors(1)
    pending=[(0,0)]
    count=0
    maxdepth=0
    used=set()
    while pending:
        depth,i=pending.pop()
        width=R(4)/2**depth
        t=R(-2)+(R(i)+R(1)/2)*width+R(0,width/2)
        index=separated(data,t)
        if index is None:
            need(depth<18,"inconclusive interval")
            pending.extend([(depth+1,2*i),(depth+1,2*i+1)])
        else:
            used.add(index)
            count+=1
            maxdepth=max(maxdepth,depth)
    return dict(p=p,sigma=sigma,leaves=count,depth=maxdepth,used=sorted(used),minus=minus)


if __name__=="__main__":
    guard([],"cover")
    rows=[]
    for p in [*PRIMES,13]:
        for sigma in (".5","1.75"):
            rows.append(proof(p,sigma))
            print(rows[-1],flush=True)
    save("cover",rows)
