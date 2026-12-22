"""Direct winding with local denominators, no series truncation at known primes.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: decide joint equality of two infinite angular gases at a common complex argument
OFF-FRAME: occupied full-level Gaussian windows, normalized Hecke branches, supplied angular laws and reciprocal root bounds
"""
from pathlib import Path
import json,sys
from math import isqrt
from flint import arb as R,acb as C,ctx
ctx.prec=156
ctx.threads=1
def must(ok,key):
    if not ok:
        raise ValueError(key)
def read(name):
    record=json.loads(Path("../picard_unpaired/"+name+".json").read_text())
    must(record["center"]=="64.64224840134801","center")
    return {(i,j):R(l).union(R(h))/record["scale"] for i,j,l,h in record["rows"]}
E=read("cosine")
W=read("odd")
d=(E[4,1]**2-E[17,0]).sqrt()
table=[]
for i,j in W:
    p=i*i+j*j
    if not (p<=484 and p%4==1 and all(p%k for k in range(2,isqrt(p)+1))):
        continue
    z=(C(i,-j)/R(p).sqrt())**4
    m=E[i,j]
    b=d*W[i,j]
    table.append((R(p).log()/2,m+b,m-b,2*b,(z,z*z)))
must(len(table)==44 and len({float(a[0].mid()) for a in table})==44,"prime set")
def arc(w,coeffs,tail):
    total=C(0)
    for rate,c,e,delta,phases in table:
        x=(-w*rate).exp()
        for alpha,z in zip(coeffs,phases,strict=True):
            if alpha==0:
                continue
            a,b=x*z,x*z.conjugate()
            denom=(1-c*a+a*a)*(1-e*b+b*b)
            v=delta*(a-b)*(1-x*x)/denom
            must(abs(v)<R(".1"),"local log")
            total+=alpha*v.log1p()
    return total+C(R(0,tail),R(0,tail))
def point(a,b):
    def common(x,y):
        z=x.intersection(y).mid()
        must(x.contains(z) and y.contains(z),"vertex")
        return z.fmpq()
    return common(a.real,b.real),common(a.imag,b.imag)
def winding(poly):
    v=0
    for (x,y),(u,w) in zip(poly,poly[1:]+poly[:1],strict=True):
        if y<=0<w and x*w>u*y:
            v+=1
        if w<=0<y and x*w<u*y:
            v-=1
    return v
segments=128
r=R("0.02")
grid=[r*C(0,(2*j+R(0,1))*R.pi()/segments).exp() for j in range(segments)]
def audit(row):
    h=row["name"]
    w=C(*map(R,row["center"]))
    a,b={"4":(1,0),"8":(0,1),"complex":(1,C(0,1))}[h]
    s=(w.real-r-1)/2
    tail=(abs(a)+abs(b))*4*(1+R(1)/484)*R(484)**(1-s)/((1-R(484)**(-s))*(s-1))
    boxes=[arc(w+z,(a,b),tail) for z in grid]
    fails=sum(z.contains(0) for z in boxes)
    count=None
    if not fails:
        count=int(winding([point(boxes[j-1],boxes[j]) for j in range(segments)]))
        must(count==1,"winding disagrees")
    print(h,row["k"],"undecided arcs",fails,"index",count)
    return dict(name=h,k=row["k"],undecided=fails,index=count)
rows=json.loads(Path("disks.json").read_text())
out=[audit(row) for row in rows if row["passed"]]
must(len(out)==11,"panel")
p=Path("audit.json")
if "--check" in sys.argv:
    must(json.loads(p.read_text())==out,"audit drift")
else:
    with p.open("x") as f:
        f.write(json.dumps(out,indent=1)+"\n")
