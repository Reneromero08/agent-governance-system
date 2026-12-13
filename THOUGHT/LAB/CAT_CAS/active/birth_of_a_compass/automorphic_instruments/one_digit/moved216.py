"""Grade the fixed placement intervention, holding the wave and thresholds constant.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh moved216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q

from band216 import check, committed, finish, options, pins, require
import grade214
import grade216
import judge216
from move216 import P, products, product, select, policy216

SRC = ("moved216.py","move216.py","move.json","judgment.json",*judge216.SRC)


def measure(f,s,r,pol,w,targets,table):
    i = r["packet"]
    require(i==s["packet"]==f["packet"] and r["index"]==w["index"],"Identity")
    if r["abstained"]:
        return dict(packet=i,abstained=True)
    require(not f["abstained"] and pol["budget"]==f["policy"]["budget"] and
            pol["disks"]["radii"]==f["policy"]["disks"]["radii"],"Changed wave budget")
    point = f["fit"]["weights"]
    bank = products(point)
    n = P.index(163)
    last = product(s["fit"]["weights"][:n]+[point[n]])
    require(bank==f["products"] and last==f["last"],"Product drift")
    v = dict(s,products=bank)
    sel = select(dict(v,fit=f["fit"]),v["forecasts"]["primary"])
    require(sel==f["selection"] and policy216.forecast((v,dict(primary=sel),table))==f["policy"],
            "Unreproducible decision")
    coeff = {k:grade214.score(point[P.index(int(k))],values) for k,values in w["values"].items()}
    missed = [int(k) for k,c in coeff.items() if "standard" not in c["within"]]
    metrics = {p:grade214.compare(z,targets) for p,z in bank.items()}
    passed = sorted(int(k) for k,vv in metrics.items() if not any(vv["lost"]))
    modified = dict(r,passed=passed,missed=missed,faults=r["faults"]+f["fit"]["faults"],
                    decisions=dict(primary=sel))
    result = judge216.grade(modified,v,f["policy"],targets)
    final = grade214.compare(last,targets)
    radius = sum(map(Q,f["fit"]["box"]["163"]))
    result.update(coeff=coeff,box=str(radius),box_accept=radius<=Q(3,100),
                  covered=all(abs(Q(point[n])-Q(x))<=radius for x in w["values"]["163"]),
                  before=163 in r["passed"],only=not any(final["lost"]),all_new=163 in passed,
                  error=dict(old=r["products"]["163"]["maximum"],only=final["maximum"],
                             all_new=metrics["163"]["maximum"]),faults=f["fit"]["faults"])
    return result


def summary(rows):
    base = judge216.summarize(rows)
    active = [r for r in rows if not r["abstained"]]
    valid = [r for r in active if r["eligible"]]
    def ids(test):
        return [r["packet"] for r in valid if test(r)]
    transfers = {}
    for key in ("only","all_new"):
        transfers[key] = dict(gains=ids(lambda r:r[key] and not r["before"]),
                              losses=ids(lambda r:not r[key] and r["before"]),
                              passed=ids(lambda r:r[key]))
    coeff = {k:dict(maximum=max(r["coeff"][k]["worst"] for r in active),
                    lost=[r["packet"] for r in active if int(k) in r["missed"]]) for k in active[0]["coeff"]}
    return dict(scores=base,coeff=coeff,transfers=transfers,old=ids(lambda r:r["before"]),
                accepted=ids(lambda r:r["box_accept"]),uncovered=ids(lambda r:not r["covered"]),
                alarmed=[r["packet"] for r in active if r["faults"]])


def run(write):
    committed("move","results","judgment")
    src = pins(*SRC)
    data = {k:check(k+".json") for k in (*grade216.DATA,"results","judgment","move")}
    refs = {v["index"]:v["ratios"] for v in data["direct"]["forms"]}
    report = {}
    for tag in ("primary","augmented"):
        _,sparse,_,policies = grade216.panel(data,tag)
        orig = data["results"]["report"][tag]
        jobs = zip(data["move"]["rows"],sparse,orig["rows"],policies,data["weights"]["rows"],strict=True)
        rows = [measure(f,s,r,p,w,refs[r["index"]],data["policy"]["table"]) for f,s,r,p,w in jobs]
        stats = summary(rows)
        old = data["judgment"]["report"][tag]["rows"]
        require(all(r["abstained"]==o["abstained"] and (r["abstained"] or r["before"]==(163 in o["passed"]))
                    for r,o in zip(rows,old,strict=True)),"Budget changed")
        stats["tests"] = dict(complete=len(stats["scores"]["through163"])==len(rows),
                              emitted=len(stats["scores"]["through163"])==stats["scores"]["emitted"],
                              improved=stats["coeff"]["163"]["maximum"]<orig["summary"]["primes"]["163"]["maximum"],
                              changed=any(t["gains"] or t["losses"] for t in stats["transfers"].values()))
        print(tag,stats["tests"],stats["coeff"]["163"],stats["transfers"],flush=True)
        report[tag] = dict(rows=rows,summary=stats)
    finish("moved.json",src,write,report=report,
           scope="Known panel. Refitted products against the same old wave and references. No primary credit.")


if __name__=="__main__":
    run(options(__doc__).write)
