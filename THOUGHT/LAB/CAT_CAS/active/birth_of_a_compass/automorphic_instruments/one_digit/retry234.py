"""Reobserve the unresolved group and old controls on disjoint four-pair filters.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh retry234.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 align two anonymous Gaussian catalogues and transfer other split-prime signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-way communication in the Gaussian prime model
OFF-FRAME: calibrates orientation and resolves signs from supplied branch magnitudes
"""

import json
from flint import arb,ctx

from blind234 import both,read_bob
from grade234 import order,rho,identities
from instrument233 import budget
from lattice229 import parameters
from panel233 import lattice
from panel234 import cases,hide
from peel227 import HERE,need,digest,lock,mode,encoded,save

# Follow-up only. Fixed after observing the one unresolved four-row group.
ROWS = ([(23,-39659470313851),(55,29568544387286),(106,53231696660425),(116,6895633845762)],
        [(6,-42366727183674),(11,31046321445154),(150,40881062396302),(155,-13117730702511)])
TEMP = 48993
UNIT = 10**12
EA,EB = 2523*10**6,2369*10**6
SRC = ("grade234.py","grade234.json","panel234.py","panel234.json","blind234.py",
       "blind234.json","bound234.json","instrument233.json","instrument233.py",
       "panel233.json","grade233.json","panel233.py","lattice229.py","peel227.py")


def certify():
    a,b = [{i for i,q in r} for r in ROWS]
    forbidden = {i for d in json.loads(lock("instrument233.json"))["bob"][5:] for i,q in d["row"]}
    need(not a&b and not a&forbidden and not (a|b)&{4,16,128},"Reused calibration angles")
    rows = []
    for r,c in zip(ROWS,(EA,EB),strict=True):
        info = budget(TEMP,(2,1),r)
        need(info["radius"]+2*10**6<c*10**6,"Ceiling")
        rows.append(dict(height=TEMP,row=r,bounds=info))
    return rows


def one(seed,tag,logs,truth,filters):
    def project(k,sign):
        nums = [m*s for m,q in ROWS[k] for s in (-1,1)]
        data = hide(seed,tag+(".a" if k==0 else ".b"),[r[8*k:8*k+8] for r in logs])
        ids = order(tag+(".a" if k==0 else ".b"),len(logs))
        vals = []
        worst = 0
        for i,row in zip(ids,data,strict=True):
            y = {(TEMP,sign*m):v for m,v in zip(nums,row,strict=True)}
            x = read_bob(y,filters[k])[0]
            lo,hi = truth[i]
            worst = max(worst,hi-sign*x,sign*x-lo)
            vals.append(x)
        return vals,worst
    x,ax = project(0,1)
    y,by = project(1,1)
    v,_ = project(1,-1)
    need(v==[-z for z in y],"Reflection")
    t = EA+EB
    arms = both(x,y,t)
    k = max(range(len(truth)),key=lambda j:max(map(abs,truth[j])))
    a,b = truth[k]
    winner = max(a,-b,0)
    lead = winner-max(max(map(abs,h)) for j,h in enumerate(truth) if j!=k)
    # If the two largest true magnitudes have this much clearance, Bob's
    # observed leader is separated by more than twice the joint budget.
    return dict(rho=rho(truth),lead=lead,top_floor=2*(t+EB),price=[ax,by],
                arms=arms,paired=identities(tag,len(truth),arms),
                observations=digest(encoded(logs)))


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {k:digest((HERE/k).read_bytes()) for k in SRC}
    src["retry234.py"] = digest((HERE/"retry234.py").read_bytes())
    grade = json.loads((HERE/"grade234.json").read_bytes())
    seed = json.loads(lock("panel234.json"))["seed"]
    old = json.loads(lock("panel233.json"))
    filters = certify()
    sites = [(4*m*s,arb(TEMP)/1000) for r in ROWS for m,q in r for s in (-1,1)]
    ids = [i for i,g in enumerate(json.loads(lock("blind234.json"))["groups"][:84])
           if not g["high"]["clean"][0]["collective"]]
    need(len(ids)==1,"Unexpected unresolved set")
    j = ids[0]
    truth = grade["references"][j]
    start = sum(len(r) for r in grade["references"][:j])
    fresh = lattice(cases(seed,start,len(truth)),sites)
    result = {"unresolved":one(seed,"group."+str(j),fresh,truth,filters)}
    archive = [a["gaps"][0] for a in json.loads(lock("grade233.json"))["refs"]["fresh"]]
    oldlogs = lattice([(l+576,m,g) for l,m,g in parameters(old["seed"])],sites)
    result["original"] = one(seed,"old",oldlogs,archive,filters)
    twin = [[r[i^1] for i in range(16)] for r in oldlogs]
    result["twins"] = one(seed,"old",oldlogs+twin,archive+[[-b,-a] for a,b in archive],filters)
    for name,r in result.items():
        print(name,r["lead"],r["top_floor"],r["price"],r["arms"][1],r["paired"])
    save("retry234.json",encoded(dict(inputs=src,unit=UNIT,filters=filters,group=j,
                                     cost=2*(EA+EB)+EB,results=result)),write)


if __name__=="__main__":
    run(mode())
