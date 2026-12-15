"""Grade all transmitted points against the full nonlinear waves and root disks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh judge267.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from random import Random
from geom267 import disk3,root_up,norm2
from direct266 import independent,Frame,E,ball,distance,RADIUS,X,Y
from pick263 import moment,DEN,UNIT
from grade254 import load,check
from peel227 import mode,need,encoded,lock,digest,save

SRC = tuple("""
TEST267.md judge267.py aim267.json off267.py off267.json pick267.py pick267.json
shape267.json device267.json same266.json pin266.json off266.json shared266.json
direct266.py direct265.py pick263.py grade261.py worlds261.py sites262.py
grade254.py peel227.py
""".split())


def proposals(f):
    def fresh(seed,g):
        rng = Random(seed)
        return [[DEN*rng.choice([-4,-3,3,4])//4 for _ in f.ps],g]
    def first(seed,other,g,h):
        return [[fresh(seed,g)],[fresh(seed,g+F(1,2))],[fresh(other,h)]]
    out = first(267019,267037,F(-3,8),F(1,4))
    a = load("aim267.json")
    need(a["unit"]==DEN,"Scale")
    out.append([(row[:-1],E*F(row[-1],DEN)) for row in a["worlds"]])
    out.extend(first(266127,266143,F(-5,8),F(1,8)))
    p = load("pin266.json")
    t = p["arms"][p["summary"]["case"]]
    opt = t["choices"][t["selected"]]
    need(a["ids"]==t["ids"]==load("same266.json")["ids"],"Lists")
    for shift in (opt["mean"],[0]*139):
        out.append([([x+s*y for x,y in zip(shift,opt["half"],strict=True)],s*E*F(opt["gain"],DEN))
                    for s in (1,-1)])
    out.append([(load("same266.json")["selected"]["shift"],F(1))])
    return a["ids"],out


def run():
    f = Frame()
    ids,worlds = proposals(f)
    p = load("pick267.json")
    check(p["inputs"])
    cols = load("off267.json")["columns"]
    need(load("shape267.json")["ids"]==digest(encoded(ids)),"Order")
    rows = []
    checks = passed = direct = refusals = 0
    for i,(record,tape,sets) in enumerate(zip(p["records"],cols,worlds,strict=True)):
        need(record["key"]==digest(encoded(tape)),"Tape")
        z = record["result"]
        if z["ok"]:
            reply = [int(z["code"][k:k+40],2)-2**39 for k in (1,41)]
            need(z["code"][0]=="1" and z["estimate"]["offset"]==reply,"Format")
        else:
            need(z["code"]=="0"*81,"Refusal")
            refusals += 1
        logs = []
        for wave,g in sets:
            checks += 1
            need(all(abs(v)<=DEN for v in wave),"Coordinates")
            m = moment(f,wave)
            ref = {k:ball(E*F(x,DEN)) for k,x in zip(f.ps,wave,strict=True)}
            # independent checks every reading first. Only a failure
            # to resolve the reference *pair* can be a recorded refusal.
            try:
                rr,s = independent(f,ref,g,ids,tape)
                need(distance([2*v for v in m],s)<=2*(RADIUS+2),"Root mismatch")
                direct += 1
            except ValueError as exc:
                if str(exc)!="Pair":
                    raise
                rr = None
            item = dict(moment=m,roots=rr)
            if z["ok"]:
                for k in ("plain","estimate"):
                    item[k] = distance(m,z[k]["offset"])+3
                item["pass"] = (item["plain"]<=z["plain"]["bound"] and
                                item["estimate"]<=z["estimate"]["bound"]<=31967171)
                passed += item["pass"]
            logs.append(item)
        rows.append(logs)
    tri = [tuple(map(F,t["moment"])) for t in rows[3]]
    sq,_,contacts = disk3(*tri)
    hi = root_up(sq)
    low = hi-(hi*hi!=sq)
    price = dict(lower=max(0,low-2),upper=hi+2,contacts=contacts,
                 edges=[root_up(norm2(x,y)) for x,y in zip(tri,tri[1:]+tri[:1])])
    result = [t["result"] for t in p["records"]]
    costs = p["summary"]
    summary = dict(checks=checks,passed=passed,disks=direct,refusals=refusals,
                   translated=result[0]==result[1] and result[4]==result[5],
                   worst=max((v["estimate"] for r in rows for v in r if "estimate" in v),default=None),
                   triple=price,visits=costs["visits"],bits=costs["total"])
    print("Actual worlds",summary,flush=True)
    return dict(summary=summary,rows=rows)


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("judge267.json",encoded(dict(inputs=src,**run())),write)
