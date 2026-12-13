"""Bind both reciprocal comparisons to the frozen policy before opening any fourth zeros.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh observe216.py match --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

import band216
from band216 import SEALED, check, committed, finish, options, pins, require, routed
import forecast194
import guard200
import reader208
import weights214
from queue216 import merge
import fold214

STAGES = ("wave","match","fourth","direct","weights","fold")
SRC = ("observe216.py","queue216.py","policy216.py","policy.json","queue.json","selection.json","sparse.json")


def apply_queue(bank,q):
    for a in q["additions"]:
        i = a["packet"]
        require(bank["rows"]["fixed"][i]["abstained"],"Replaced original prediction")
        bank["rows"]["fixed"][i],bank["details"][i] = a["wave"],a["detail"]
    require([i for i,r in enumerate(bank["rows"]["fixed"]) if r["abstained"]]==q["unresolved"],
            "Changed availability")
    return bank


def primary(n):
    if n in ("matches.json","fourths.json"):
        return check("primary_"+n)
    if n=="predictions.json":
        return apply_queue(check(n),check("queue.json"))
    return check(n)


def compare(args):
    def save(name,src,write,**values):
        require(name in ("matches.json","fourths.json"),"Unexpected output")
        finish("primary_"+name,src,write,**values)
    def sources(*ns):
        return pins(*SRC,*("primary_"+n if n=="matches.json" else n for n in ns))
    mod = forecast194 if args.stage=="match" else guard200
    with patch.multiple(mod,ARMS=("fixed",),LINKS=reader208.LINKS,check=primary,finish=save,pins=sources):
        getattr(mod,args.stage)(args.write)


def fold(args):
    src = pins(*SRC,*(k for k in fold214.SRC if k!="budget.json"))
    rows,_ = merge(check("queue.json"),check("sparse.json")["rows"],check("selection.json")["rows"])
    contour = fold214.BoundedContour.build(1.50,1216)
    items = []
    for v in rows if args.write else rows[::-1]:
        if not v["abstained"]:
            items.append(fold214.measure(v,contour))
    if not args.write:
        items.reverse()
    report = {k:max((x[k] for x in items),default=None) for k in ("closure","discrepancy","relative_size")}
    print("Fold",len(items),report)
    finish("fold.json",src,args.write,rows=items,maximum=report,
           scope="Fivefold diagnostics after freezing all policy outputs.")


def run(args):
    committed(*SEALED)
    if args.stage in ("fourth","direct"):
        committed("waves","matches","primary_matches")
    if args.stage=="direct":
        committed("fourths","primary_fourths")
    if args.stage=="weights":
        with routed(weights214,extra=SRC),patch.object(weights214,"committed",committed):
            weights214.run(args)
    elif args.stage=="fold":
        fold(args)
    else:
        band216.run(args)
        if args.stage in ("match","fourth"):
            compare(args)


if __name__=="__main__":
    run(options(__doc__,STAGES))
