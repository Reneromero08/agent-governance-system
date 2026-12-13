"""Check the gas decisions and all disclosure witnesses independently with complex interval arithmetic.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cross220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q

import mpmath as mp
from band220 import check, committed, finish, options, pins, require
from cross218 import (ACC, TAU, PRIMES, TOL, inside, loss, polynomials, powers, real, validate,
                      vector, verify_questions)
from radius220 import bank, ARMS
from stress_score220 import SRC as BASE

DATA = ("eleven","catalogue","direct","weights","reach","evaluation","stress",
        "stress_decisions_proposal","stress_decisions_high")
SRC = ("cross220.py","cross218.py","cross216.py","stress_score220.py",*BASE,*(k+".json" for k in DATA))
BOX = Q(-2),Q(2)


def verify_levels(record,bank,z,targets,meshes,center,r,qs,counts,decisions):
    scale = record["level"]
    radii = [scale*u for u in r]
    valid = all(abs(t-w)<=real(b)*abs(w) for m in targets for t,w,b in zip(m,center[0],radii,strict=True))
    require(valid==record["valid"],"Stress radius")
    if not valid:
        counts["queries"]["invalid"]+=1
        return
    verify_questions(dict(record,meshes=meshes),bank,z,targets,center,radii,qs,counts["queries"])
    if record["match"]:
        for a in ARMS:
            outcome = record["out"][a]
            test = decisions[a]
            require(test["status"]==outcome["status"],"Disclosure label")
            sign = -1 if test["status"]=="pass" else 1
            guide = polynomials(bank,z,center,[TAU+sign*(1+TAU)*b for b in radii])
            mix = [q if outcome["mask"]&(1<<(j%7)) else guide[j%7] for j,q in enumerate(qs)]
            validate(mix,BOX,dict(test,certificate=outcome["certificate"]),counts[a])
            if test["status"]=="pass":
                require(all(loss(q,Q(test["value"]))<0 for q in qs),"Disclosed witness")


def verify(s,pol,evaluation,prior,weights,meshes,z,counts,extra):
    values = list(map(Q,s["fit"]["weights"][:len(PRIMES)]))
    targets = vector(meshes)
    center = vector([s["forecasts"]["primary"]])
    r = list(map(Q,pol["disks"]["radii"]))
    valid = all(abs(t-w)<=real(b)*abs(w) for m in targets for t,w,b in zip(m,center[0],r,strict=True))
    require(valid==evaluation["valid"],"Radius label")
    bank = [TOL.mpc(1) for _ in range(8)]
    accurate = True
    for p,x,u in zip(PRIMES,values,z,strict=True):
        k = str(p)
        if p>31:
            refs = list(map(Q,weights["values"][k]))
        if p>=109:
            item = evaluation["menu"][k]
            qs = polynomials(bank,u,targets,[TAU]*7)
            validate(qs,BOX,dict(item["answer"],certificate=item["certificate"]),counts["gas"])
            require(all(loss(q,x)<0 for q in qs) if item["original"] else any(loss(q,x)>0 for q in qs),
                    "Wrong comparison of the unchanged product")
            if accurate:
                box = max(BOX[0],max(refs)-ACC),min(BOX[1],min(refs)+ACC)
                validate(qs,box,evaluation["joint"][k],counts["joint"])
            else:
                require(evaluation["joint"][k].get("reason")=="earlier","Missed early fault")
                counts["joint"]["earlier"]+=1
            f = prior["menu"][k]
            sign = -1 if f["status"]=="pass" else 1
            guide = polynomials(bank,u,center,[TAU+sign*(1+TAU)*b for b in r])
            validate(guide,BOX,dict(f,certificate=item["frozen"]),counts["guide"])
            if f["status"]=="pass":
                v = Q(f["value"])
                hit = all(loss(q,v)<0 for q in qs)
                require((hit or any(loss(q,v)>0 for q in qs)) and hit==item["offer"]["passes"],"Offer")
                require(item["offer"]["joint"]==(hit and accurate and all(abs(v-y)<=ACC for y in refs)),
                        "Accurate offer")
            key = s["packet"],p
            if key in extra:
                rec,dec = extra[key]
                verify_levels(rec,bank,u,targets,meshes,center,r,qs,counts,dec)
        if p>31:
            accurate &= all(abs(x-v)<=ACC for v in refs)
        bank = [d*(1-real(x)*t+t*t) for d,t in zip(bank,u,strict=True)]


def run(write):
    committed(*DATA)
    src = pins(*SRC)
    TOL.dps = 75
    z = powers()
    d = {k:check(k+".json") for k in DATA}
    refs = {t["index"]:t["ratios"] for t in d["direct"]["forms"]}
    forms = d["catalogue"]["forms"]
    choices = d["stress"]["rows"]
    extra = {(r["packet"],r["p"]):(r,{a:d["stress_decisions_"+a]["rows"][j] for a in ARMS})
             for j,r in enumerate(choices)}
    counts = {k:Counter() for k in ("gas","joint","guide","queries",*ARMS)}
    cases = list(enumerate(zip(bank(),d["evaluation"]["rows"],d["reach"]["rows"],
                               d["weights"]["rows"],d["eleven"]["packets"],strict=True)))
    n = 0
    secondary = []
    for i,((s,pol),ev,f,w,packet) in cases if write else reversed(cases):
        require(i==s["packet"]==ev["packet"]==f["packet"] and
                s["abstained"]==ev["abstained"]==f["abstained"],"Inventory")
        if ev["abstained"]:
            continue
        # The packets were rounded on grid one. Two second-grid values
        # cross a cell edge. Preserve those misses and check the nearest
        # second-grid vector separately, with no tolerance for a wrong ID.
        state, = [v for v in forms if len(inside([Q(v["first"][p-1]) for p in PRIMES[:11]],packet))==11]
        def error(v):
            return max(abs(10**6*Q(v["second"][p-1])-m) for p,m in zip(PRIMES[:11],packet,strict=True))
        ranking = sorted((error(v),v["index"]) for v in forms)
        require(ranking[0][0]<ranking[1][0] and
                ranking[0][1]==state["index"]==ev["index"]==w["index"],"Independent assignment")
        exact = inside([Q(state["second"][p-1]) for p in PRIMES[:11]],packet)
        if len(exact)!=11:
            secondary.append(dict(packet=i,index=state["index"],lost=[p for j,p in enumerate(PRIMES[:11])
                            if j not in exact],nearest=str(ranking[0][0]),next=str(ranking[1][0])))
        verify(s,pol,ev,f,w,refs[state["index"]],z,counts,extra)
        n+=1
    for key in ("gas","joint","guide"):
        require(sum(counts[key].values())==10*n,"Missing product")
    require(len(extra)==len(choices) and
            counts["queries"]["subsets"]==128*sum(v["valid"] for v in choices),"Missing subset")
    print("Independent checks",n,counts,flush=True)
    finish("cross.json",src,write,counts=counts,digits=TOL.dps,emissions=n,mpmath=mp.__version__,
           secondary_cell_misses=sorted(secondary,key=lambda v:v["packet"]),
           scope="Separate interval implementation, common recorded inputs. No disclosure claim for "
                 "invalid disks. Earlier coefficient errors preclude a joint pass.")


if __name__=="__main__":
    run(options(__doc__).write)
