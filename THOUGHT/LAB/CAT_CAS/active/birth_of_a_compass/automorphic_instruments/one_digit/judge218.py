"""Measure every cutoff and every case of the selective policy loss condition.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh judge218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q
from math import sqrt
from unittest.mock import patch

from band218 import check, committed, finish, options, pins, require
from grade218 import DATA, SRC as BASE, panel
import judge216 as prior
from strategy218 import PANELS, choose
from verify_shift212 import T, relative

METHODS = (*prior.METHODS,"selective")
SRC = ("judge218.py","judge216.py","results.json","t218_rules.json","SelectivePrefix.lean",*BASE)


def score(row,s,pol,selected,targets):
    r = prior.grade(row,s,pol,targets)
    if row["abstained"]:
        require(selected is None,"Decision on abstention")
        return r
    require(selected==choose(pol),"Selective decision changed")
    methods = r["results"]
    b,e,p = methods["baseline"]["p"],methods["site"]["p"],selected
    safe = pol["disks"]["site"]["inside"]
    require(e<=p<=b<=163 and ((p<b)==(b==163 and e<b)) and (p==b or p in safe),"Trigger")
    require(p==b or all((Q(pol["gap2"][str(p)]),p)<=(Q(pol["gap2"][str(a)]),a)
                        for a in safe if a<b),"Selective tie-break")
    def worst(k):
        return max(relative(x,t) for mesh in targets for x,t in zip(s["products"][str(k)],mesh,strict=True))
    err = worst(p)
    gas = p in r["passed"]
    require(gas==(err<T*T),"Gas comparison")
    joint = p in r["available"]
    d = r["disks"]["site"]
    decision = prior.classify(pol["disks"]["site"],p)
    methods["selective"] = dict(p=p,gas=gas,joint=joint,full=gas and not r["missed"],
             ppm=1e6*sqrt(float(err)),increased=err>worst(b),changed=p!=b,
             used_misses=[j for j in r["missed"] if j<=p],decision=decision,
             certified=d["valid"] and decision=="pass")
    if d["valid"]:
        require((not methods["baseline"]["gas"] or gas) and
                (not methods["baseline"]["joint"] or joint) and
                (not joint or methods["site"]["joint"]),"Preservation")
    premise = d["valid"] and not any(x<163 for x in r["missed"])
    actual = methods["site"]["joint"] and not joint
    cause = e<b<163 and not methods["baseline"]["gas"]
    require(not premise or actual==cause,"SelectivePrefix.gap")
    r["gap"] = dict(premise=premise,actual=actual,cause=cause,at_risk=e<b<163,
                    unresolved_at_risk=e<b<163 and d["original"]=="open")
    return r


def summarize(rows):
    with patch.object(prior,"METHODS",METHODS):
        s = prior.summarize(rows)
    active = [r for r in rows if not r["abstained"]]
    method = lambda r:r["results"]["selective"]
    s["gap"] = {k:[r["packet"] for r in active if r["gap"][k]]
                for k in ("premise","actual","cause","at_risk","unresolved_at_risk")}
    d = s["methods"]["selective"]
    d["chosen"] = dict(Counter(method(r)["decision"] for r in active))
    d["certified"] = [r["packet"] for r in active if r["eligible"] and method(r)["certified"]]
    s["dense"] = [r["packet"] for r in active if r["eligible"] and r["dense"]]
    return s


def tests(s,data):
    health = data["results"]["health"]
    w = data["results"]["windows"]["midpoint"]
    n = s["admissions"]
    methods = s["methods"]
    sel,site = methods["selective"],methods["site"]
    return dict(paired_covers_scalar=health["catalogue"],equal_catalogues=health["equal_sets"],
           references=not health["faults"],coverage=s["eligible"]==n,
           dense=len(s["dense"])==n,through157=len(s["through157"])==n,miss163=bool(s["miss163"]),
           quarter_emitted=not s["quarter_misses"],interval=not w["missed"] if w["tested"] else None,
           accepted=not w["wrong"] if w["accepted"] else None,
           valid_radii=not site["misses"] and not methods["uniform"]["misses"],
           preserved=not sel["gas_losses"],joint_tie=sel["credited"]["joint"]==site["credited"]["joint"],
           fewer_increases=len(sel["increases"])<len(site["increases"]))


def run(write):
    committed("results")
    src = pins(*SRC)
    data = {k:check(k+".json") for k in (*DATA,"results")}
    reference = {v["index"]:v["ratios"] for v in data["direct"]["forms"]}
    report = {}
    for tag in PANELS if write else reversed(PANELS):
        _,sparse,_,policies = panel(data,tag)
        values = data["results"]["report"][tag]
        chosen = data["strategy"]["selective"][tag]
        rows = [score(r,s,p,y,reference[r["index"]])
                for r,s,p,y in zip(values["rows"],sparse,policies,chosen,strict=True)]
        if tag=="midpoint":
            for r,d in zip(rows,values["diagnostic"]["rows"],strict=True):
                if not r["abstained"]:
                    require(all(d["checks"][k]["valid"]==r["disks"][k]["valid"] for k in prior.ARMS),
                            "Disk premise mismatch")
        stats = summarize(rows)
        report[tag] = dict(rows=rows,summary=stats)
        print(tag,stats["emitted"],{k:t["credited"] for k,t in stats["methods"].items()},stats["oracle"])
    outcomes = tests(report["midpoint"]["summary"],data)
    print("Tests",outcomes)
    finish("judgment.json",src,write,report=report,tests=outcomes,
           scope="Gas and joint accuracy are scored on all admissions and on all emissions. Credited "
                 "answers require all identity checks and valid references. Null denotes an untested claim. "
                 "Scalar coverage and literal catalogue equality are reported separately.")


if __name__=="__main__":
    run(options(__doc__).write)
