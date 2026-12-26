"""Independent registration, archived trace and held-out projective prediction checks.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the hidden geometry of an anonymous Picard experiment and test its arithmetic
OFF-FRAME: one occupied branch, synchronized anonymous sites, projective angles, recurrence and separate prime calibration
"""
from core import *
from itertools import combinations
from math import prod


def traces():
    w=load("../picard_transport/odd")
    c=load("../picard_pair/even")
    t=load("../picard_transport/transport")
    def field(g,a,b):
        [u]=[x for x in g["rows"] if x[:2]==[a,b]]
        return R(u[2]).union(R(u[3]))/g["scale"]
    x,y=t["local"]["squared"]
    d=(R(x).union(R(y))/t["scale"]).sqrt()
    return [field(c,a,b)+i*d*field(w,a,b) for a,b in [(2,1),(3,2),(4,1),(5,2)] for i in [1,-1]]


def project(pair):
    if pair is None:
        return [0,0]
    z=C(*map(R,pair))
    m=z.mid()
    if not abs(m)>z.rad():
        return FULL
    u=(m*m).arg()/(2*R.pi())
    if not u.is_finite() or u.rad()>R(".01"):
        return FULL
    a=int((u*U+R(1)/2).floor().unique_fmpz())%U
    r=int(((z.rad()/abs(m)).asin()*U/R.pi()).upper().ceil().unique_fmpz())+1
    return [a,r]


def verify(idx):
    ids,cols=load("maps")[idx]
    graph=load("graph"+str(idx))
    need(cols[graph["real"][0]]==0,"reference wrong")
    codes=[r for r in load("inferred"+str(idx))["winners"]]
    right=[r for r in codes if r["codes"]==ids and [a["ideal"]+1 for a in r["channels"]]==cols]
    need(len(right)==1,"calibration miss")
    need(len(codes)==1,"calibration ambiguous")
    g=graph["systems"][0]
    need(graph["partition"] and g["counts"]==[1]*4 and g["commuting"][0]["regular"],"geometry")
    seen=set()
    for pair,shift in zip(g["groups"],g["commuting"][0]["shifts"],strict=True):
        a,b=sorted(cols[i]-1 for i in pair)
        need(b==a+1 and a%2==0,"crossed pair")
        for i,j in enumerate(shift):
            need(ids[i]^ids[j]==1<<(a//2),"edge")
            seen.add(tuple(sorted([ids[i],ids[j]])))
    need(len(seen)==32,"incomplete")
    observed=[[measure(z) for z in row] for row in load("fresh")]
    expected=[None]*9
    coeff=traces()
    widths=[]
    for law in right[0]["channels"]:
        j=law["ideal"]
        if j==-1:
            expected[0]=[[0,0]]*3
        else:
            c=R(law["trace"])
            need(c.overlaps(coeff[j]),"trace mismatch")
            widths.append(float(2*c.rad()))
            expected[j+1]=list(map(project,law["tests"]))
    count=matched=blank=wrong=excluded=0
    fit=[]
    for i,row in enumerate(expected):
        possible=[]
        for j,data in enumerate(observed):
            reject=False
            for x,y in zip(row,data,strict=True):
                if i==j:
                    count+=1
                    if x==FULL or y==FULL:
                        blank+=1
                    else:
                        matched+=int(intersects(x,y))
                else:
                    wrong+=1
                    excluded+=int(not intersects(x,y))
                reject|=not intersects(x,y)
            if not reject:
                possible.append(j)
        fit.append(possible)
    radii=[z[1] for row in expected[1:] for z in row]
    return dict(edges=len(seen),max_trace_width=max(widths),positions=count,
                overlapping=matched,blank=blank,alternative_tests=wrong,excluded=excluded,
                max_half_turn_radius=max(radii)/U,compatible_rows=fit,expected=expected,observed=observed)


if __name__=="__main__":
    need(Path("observed.sha256").exists(),"holdout not frozen")
    out=[verify(i) for i in (0,1)]
    for r in out:
        print({k:v for k,v in r.items() if k not in ["expected","observed"]})
    # BEGIN panel envelope
    from hashlib import sha256
    inputs = ("inferred0.json", "inferred1.json", "fresh.json")
    hashes = {k: sha256(Path(k).read_bytes()).hexdigest() for k in inputs}
    save("results", dict(hashes=hashes, panels=out))
    # END panel envelope
