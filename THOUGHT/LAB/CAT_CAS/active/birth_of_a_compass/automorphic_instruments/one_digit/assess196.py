"""Evaluate both reference grids against the frozen communication rules.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score196.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as F

from band196 import P,TARGETS,require
from questions196 import interval
from joint_uncertainty194 import rat,audit
from mixed196 import read,GOAL
from score194 import direct_bin

KEYS = ("none","two","fixed","adaptive","full","reduced","combined")


def policy(row,j,fixed,z):
    lo,hi = interval(row["boxes"][2])
    if hi-lo<=GOAL:
        return [],"center",(lo+hi)/2
    single,mixed = row["single"],row["mixed"]
    choices = single["choices"]
    if j in ("full","reduced") or (j=="combined" and not choices):
        code = mixed.get("full" if j=="full" else "reduced")
        if not code or F(code["width"])>GOAL:
            return None
        side,estimate = read(code,z)
        return code["primes"],side,estimate
    if j=="none" or not choices:
        return None
    p = {"fixed":fixed,"two":2}.get(j,choices[0])
    if p not in choices:
        return None
    code = single["rows"][str(p)]
    low = code["orientation"]*(z[p]-F(code["cut"]))<=0
    return [p],("low" if low else "high"),(lo+GOAL/2 if low else hi-GOAL/2)


def simulate(row,fixed,packet,form,side):
    values = form[side]
    z = {p:2*(10**6*rat(values[p-1])-x) for p,x in zip(P,packet,strict=True)}
    errors = []
    for box,p in zip(row["boxes"],TARGETS,strict=True):
        lo,hi = interval(box)
        actual = rat(values[p-1])
        errors.append(dict(inside=lo<=actual<=hi,center_error=float((lo+hi)/2-actual)))
    answers = {}
    for j in KEYS:
        answer = policy(row,j,fixed,z)
        if answer is not None:
            primes,reply,estimate = answer
            error = estimate-rat(values[46])
            answers[j] = dict(primes=primes,reply=reply,estimate=float(estimate),error=float(error),
                              failed=2*abs(error)>GOAL)
    return dict(readings_in_range=max(map(abs,z.values()))<=1,intervals=errors,answers=answers,
                signs=[values[p-1]>=0 for p in (41,43)],bin=direct_bin(values[40]))


def score(public,forms,predictions,questions):
    counts = {p:sum(p in row["single"]["choices"] for row in questions if row["single"]) for p in P}
    best = max(P,key=counts.get)
    records = []
    for i,(packet,f,r,base,fit) in enumerate(zip(public["packets"],forms,questions,
                    predictions["rows"]["moving"],predictions["fits"],strict=True)):
        sides = {k:simulate(r,best,packet,f,k) for k in ("first","second")}
        initial = base["fit"]["wide"]
        joint = audit(packet,f,initial["r"],initial["raw"],fit["values"]["shared"])
        records.append(dict(index=f["index"],packet=i,joint=joint,**sides))
    n = len(records)
    summary = {}
    for side in ("first","second"):
        policies = {}
        for j in KEYS:
            outcomes = {r["index"]:r[side]["answers"][j] for r in records if j in r[side]["answers"]}
            cost = [len(q["primes"]) for q in outcomes.values()]
            policies[j] = dict(covered=len(cost),bits=sum(k>0 for k in cost),access=sum(cost),
                               largest=max(cost,default=0),
                               failed=sorted(k for k,q in outcomes.items() if q["failed"]),
                               maximum=max((abs(q["error"]) for q in outcomes.values()),default=None))
        inside = [[r["index"] for r in records if not r[side]["intervals"][k]["inside"]]
                  for k in range(3)]
        outside = [r["index"] for r in records if not r["joint"][side]["box"]]
        sign = sum(q["gas"]["signs"]==r[side]["signs"] for q,r in zip(questions,records,strict=True))
        bins = sum(q["gas"]["bins"]==[r[side]["bin"]] for q,r in zip(questions,records,strict=True))
        summary[side] = dict(policies=policies,outside=inside,box_exceptions=outside,signs=sign,bins=bins,
            ball=sum(r["joint"][side]["inside"] for r in records),
            packet_mismatch=[r["index"] for r in records if not r[side]["readings_in_range"]],
            center_max=[max(abs(r[side]["intervals"][j]["center_error"]) for r in records)
                        for j in range(3)])
    changes = {j:[r["index"] for r in records if j in r["first"]["answers"] and
                     r["first"]["answers"][j]["reply"]!=r["second"]["answers"][j]["reply"]]
               for j in KEYS}
    p = summary["second"]["policies"]
    require(all(summary["first"]["policies"][j]["covered"]==p[j]["covered"] for j in KEYS),
            "Outcome-dependent buying")
    require(p["fixed"]["covered"]==p["none"]["covered"]+counts[best],"Wrong fixed cost")
    gas = sum(q["gas"]["qualifies"] for q in questions)
    ball = sum(r["joint"]["possible"] for r in records)
    tests = dict(inside=all(not any(a["outside"]) for a in summary.values()),
                 box=all(not a["box_exceptions"] for a in summary.values()),
                 ball=ball<n,ambiguous=0<p["none"]["covered"]<n,gas=gas==n,
                 signs=all(r["signs"]==n for r in summary.values()),
                 widths=all(hi-lo<=F(1,50) for t in questions for lo,hi in map(interval,t["boxes"])),
                 adaptive=p["adaptive"]["covered"]>p["fixed"]["covered"],
                 mixed=p["full"]["covered"]>p["adaptive"]["covered"],
                 replies=all(not res["failed"] for s in summary.values() for res in s["policies"].values()))
    return dict(records=records,grids=summary,tests=tests,fixed=best,extra_by_prime={str(k):v for k,v in counts.items()},
                gas=gas,ambiguous_bin=[i for i,r in enumerate(questions) if len(r["gas"]["bins"])!=1],
                changed=changes,ball=ball)
