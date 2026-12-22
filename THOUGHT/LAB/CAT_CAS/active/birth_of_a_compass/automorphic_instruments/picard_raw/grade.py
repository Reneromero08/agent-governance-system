"""Grade against independently read direct Fourier targets.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: rank certificate from unfiltered complex gas values with full infinite tails
OFF-FRAME: Gaussian unit symmetry, real weights, spectral enclosures and supplied Hecke laws
"""
from codec import *

def direct(key,mask,case):
    n=key["n"]
    out=[]
    modes=[(1,0),(1,1),(2,0),(2,2),(4,0),(2,1)]
    tags=[]
    for i,base in enumerate(["../picard_pair/even","../picard_mixture/second","../picard_unpaired/cosine"]):
        if not mask>>i&1:
            continue
        data=get(base)
        C={(x,y):arb(a).union(arb(b))/data["scale"] for x,y,a,b in data["rows"]}
        tags.append(C[1,1])
        vals=[acb(C[x,y]*(-1)**(n//4 if x==y else 0)) for x,y in modes[:-1]]
        file=["../picard_transport/odd","../picard_mixture/odd","../picard_unpaired/odd"][i]
        raw=get(file)
        W={(x,y):arb(a).union(arb(b))/raw["scale"] for x,y,a,b in raw["rows"]}
        # Independent local contrast from the direct square at 5.
        d=(C[2,1]**2-C[5,0]).sqrt()
        need(W[2,1]>0 or W[2,1]<0,"orientation")
        sign=key["sign"][i]*(1 if W[2,1]>0 else -1)
        if case in (8,9) and i==0:
            d=-d/3
        arg=n*(arb(1)/2).atan()
        vals.append(2*acb(C[2,1]*arg.cos(),-sign*d*arg.sin()))
        out.append((vals,key["masses"][i]))
    need(all(not x.overlaps(y) for j,x in enumerate(tags) for y in tags[:j]),"distinct")
    return [sum(v[k]*w for v,w in out)/sum(w for v,w in out) for k in range(len(modes))]

if __name__=="__main__":
    key=get("secret")
    rows=get("floors")["rows"]
    records=[]
    for case,row in zip(key["ids"],rows,strict=True):
        mask={8:1,9:7}.get(case,case)
        truth=direct(key,mask,case)
        hits=[unrect(r).overlaps(x) for r,x in zip(row["shells"],truth,strict=True)]
        need(row["floor"]<=mask.bit_count(),"false floor")
        records.append(dict(case=case,actual=mask.bit_count()+int(case>=8),tags=mask.bit_count(),
                            hits=hits,floor=row["floor"],gap=row.get("gap")))
    compare=[]
    for old,new in [(1,8),(7,9)]:
        a,b=[rows[key["ids"].index(i)] for i in (old,new)]
        compare.append([not unrect(x).overlaps(unrect(y)) for x,y in zip(a["shells"],b["shells"])])
    record("results",dict(rows=records,disjoint=compare))
    print(records,compare,flush=True)
