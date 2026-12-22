"""Compare sealed designs with blind spatial projections; verify exact coverage logic separately.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify304.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover measurements that break square-free branch ambiguity
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new repeated-prime shells on the 18 Study 302 locations
OFF-FRAME: finite Hecke mixture identifiability and numerical Picard transfer
"""
from itertools import combinations,product
from math import cos,sin,atan2,fsum,prod
from pathlib import Path
from hashlib import sha256
import json,sys

OLD=Path("../picard_gas302")
PREV=Path("../picard_four303")
P=(5,13,17,29)
ANGLE=[atan2(b,a) for a,b in [(2,1),(3,2),(4,1),(5,2)]]
EPS=1e-4
CYCLE=((0,2),(1,2),(1,3),(0,3))
H=list(combinations(range(9),2))


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def load(p):
    return json.loads(Path(p).read_bytes())


def pin(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def signatures(prior,indices,m):
    # Independent expansion for square and double-square words only.
    parts=[]
    for i in indices:
        u,v=prior["mu"][i],prior["d"][i]
        t=2*m*ANGLE[i]
        c=2*cos(t)
        parts.append(complex((c+1)*u*u+(c-1)*v*v-c,-4*u*v*sin(t)))
    base=prod(parts).real
    vals=[base]*9
    for j,i in enumerate(indices):
        for k,direction in enumerate((1,-1)):
            other=1 if len(parts)==1 else parts[1-j].real
            vals[1+2*i+k]+=(2*cos(2*m*ANGLE[i])+direction)*other/64
    return vals


def audit_menu(design):
    # Any two winners must each repeat two primes. Enumerate every possible covering.
    groups=[x for x in combinations(range(4),2) if prod(P[i] for i in x)<=221]
    plans=[g for g in combinations(groups,2) if len(set(g[0]+g[1]))==4]
    passing=[]
    for x,y in plans:
        for m,n in product(range(0,25,4),repeat=2):
            low=float("inf")
            for z in design["prior"]:
                a,b=signatures(z,x,m),signatures(z,y,n)
                low=min(low,min(max(abs(a[i]-a[j]),abs(b[i]-b[j])) for i,j in H))
            if low>2*EPS:
                passing.append(dict(m=[m,n],pairs=[x,y],margin=low))
    passing.sort(key=lambda t:-t["margin"])
    s=design["search"]
    check(len(passing)==s["passing"] and len(passing)>0,"exhaustion")
    check(abs(passing[0]["margin"]-s["best"])<1e-10,"optimality")
    discrepancy=0.
    for item in design["readings"]:
        indices=[i for i,e in enumerate(item["powers"]) if e]
        check(all(e in (0,2) for e in item["powers"]) and len(indices) in (1,2),"word")
        check(item["norm"]==prod(P[i]**2 for i in indices),"norm")
        for row,model in zip(item["table"],design["prior"],strict=True):
            direct=signatures(model,indices,item["m"])
            discrepancy=max(discrepancy,max(abs(x-y) for x,y in zip(direct,row,strict=True)))
    check(discrepancy<1e-10 and s["off"]<1e-10 and s["squareDelta"]<1e-10,"algebra")
    return dict(admissible=plans,passing=passing,check=discrepancy)


def scalar(meta,record,m):
    check(meta["norm"]==record["norm"],"misbinding")
    return fsum((1 if b==0 or a==b else 2)*cos(m*atan2(b,a))*v
                for (a,b),v in zip(meta["modes"],record["coeff"],strict=True))


def decode(rows,values,idx):
    table=[r["table"][idx] for r in rows]
    errors=[max(abs(v-r[j]) for r,vs in zip(table,values,strict=True) for v in vs)
            for j in range(9)]
    return dict(matches=[j for j,e in enumerate(errors) if e<=EPS],base=errors[0],
                closestSplit=min(errors[1:]))


def witness(prior,channels,actual):
    # Retrospective check with only measured edges; the learned 17*29 is never used.
    a=prior["d"]
    mu=prior["mu"]
    edges=[]
    for i,j in CYCLE:
        k=list(combinations(range(4),2)).index((i,j))
        z=[]
        for r in channels:
            t=r["m"]
            z.append([cos(t*ANGLE[i])*cos(t*ANGLE[j]),-sin(t*ANGLE[i])*sin(t*ANGLE[j]),r["pairs"][k]/4])
        (c,d,f),(u,v,h)=z
        det=c*v-d*u
        check(abs(det)>1e-8,"singular")
        edges.append(dict(i=i,j=j,det=det,scaled=(c*h-u*f)/det/(a[i]*a[j])))
    vals=[]
    for g in (0,1):
        # W = 3 * normalized mean variances + half the sum of cycle difference energies.
        vals.append(fsum((actual[i][g]+2-3*mu[i]**2)/a[i]**2 for i in range(4))
                    -fsum(x["scaled"] for x in edges))
    return dict(edges=edges,value=vals,radius=EPS*fsum(1/x**2 for x in a))


def run():
    design=load("design304.json")
    data=load("measure304.json")
    check(pin("design304.json")=="449ca9eb870b99ad7e85224ab7080b8f05e2cdb87f2157cb7dfaaaa29c5bd755","design")
    check(pin("measure304.json")=="e5d84f238f794f2329641720009a9b59c58db6924f49d5c35290e52eff5f44db","samples")
    for r in (design,data):
        check(all(pin(Path("..")/k)==v for k,v in r["inputs"].items()),"inputs")
    check({"audit302.json","truth302.json","measure304.json","centers303.json"}<=set(design["denied"]),"design traps")
    check({"audit302.json","design304.json","pred302.json","score304.json","fixed303.json"}<=set(data["denied"]),"measurement traps")
    check(pin(OLD/"audit302.json")=="3331c7af8b4d216f9753a70c29b690d4a38b6e4df0941a3c530c6d3c266455bc","binding")
    audit=audit_menu(design)
    n=design["chosen"]
    request=load("request304.json")
    check(n==2 and request==design["request"] and len(request)==6,"menu")
    targets=design["readings"]
    order=load(OLD/"audit302.json")["order"]
    gas=load(OLD/"pred302.json")["calls"]
    key=[z["packet"] for z in design["prior"]]
    loc=load(PREV/"centers303.json")
    check(len(key)==len(loc)==18 and sorted(order)==list(range(36)),"coverage")
    grids=data["grids"]
    for g in grids:
        check([v["norm"] for v in g]==request,"measurement set")
        for v in g:
            modes=[[a,b] for a in range(1,222) for b in range(a+1) if a*a+b*b==v["norm"]]
            check(modes==v["modes"],"orbit completeness")
    allMeta=grids[0]+grids[1]
    peak=dict(basis=max(max(v["basis"],v["blank"] or 0) for v in allMeta),raw=0.,angular=0.,
              kernel=0.,res=0.,fast=0.)
    cases=[]
    for i,(row,rr) in enumerate(zip(data["rows"],loc,strict=True)):
        check([v["r"] for v in row]==rr,"coordinates")
        for v in row:
            for k in ("kernel","res"):
                peak[k]=max(peak[k],v[k])
            peak["fast"]=max(peak["fast"],max(z["fast"] for z in v["readings"]))
        channels=[gas[order.index(2*i+j)] for j in range(2)]
        check([v["m"] for v in channels]==[4,12],"channels")
        idx=key.index(order.index(2*i))
        shifted=key.index(order.index((2*i+2)%36))
        actual=[]
        for r in targets:
            j=request.index(r["norm"])
            a,b=(v["readings"][j]["coeff"] for v in row)
            peak["raw"]=max(peak["raw"],max(abs(x-y) for x,y in zip(a,b,strict=True)))
            ys=[scalar(g[j],v["readings"][j],r["m"]) for g,v in zip(grids,row,strict=True)]
            peak["angular"]=max(peak["angular"],abs(ys[0]-ys[1]))
            actual.append(ys)
        cases.append(dict(r=rr[0],index=idx,actual=actual,selected=decode(targets[:n],actual[:n],idx),
                          direct=decode(targets[n:],actual[n:],idx),shifted=decode(targets[:n],actual[:n],shifted),
                          single=[decode([targets[t]],[actual[t]],idx) for t in range(n)],
                          witness=witness(design["prior"][idx],channels,actual[n:])))
    primary=sum(len(x["selected"]["matches"])==1 for x in cases)
    joint=sum(len(x["selected"]["matches"])==1 and x["direct"]["matches"]==x["selected"]["matches"] for x in cases)
    shift=sum(bool(x["shifted"]["matches"]) for x in cases)
    valid=(max(peak["raw"],peak["angular"])<EPS and max(peak["basis"],peak["fast"])<1e-9
           and peak["kernel"]<1e-7 and peak["res"]<1e-6)
    s=dict(valid=valid,peak=peak,unique=primary,agree=joint,shifted=shift,
           singles=[sum(len(x["single"][j]["matches"])==1 for x in cases) for j in range(n)],
           counts=[sum(x["selected"]["matches"]==[h] for x in cases) for h in range(9)],
           success=valid and primary>=17 and joint==primary and shift<=9 and design["search"]["best"]>2*EPS)
    print(s)
    print(audit)
    return dict(summary=s,audit=audit,cases=cases,pins={str(k):pin(k) for k in
               ["design304.json","measure304.json","verify304.py",OLD/"audit302.json",OLD/"pred302.json"]})


if __name__=="__main__":
    raw=(json.dumps(run(),indent=1,sort_keys=True,allow_nan=False)+"\n").encode("ascii")
    path=Path("score304.json")
    if sys.argv[1:]==["--write"]:
        with path.open("xb") as f:
            f.write(raw)
    check(sys.argv[1:] in (["--write"],["--check"]) and path.read_bytes()==raw,"replay")
