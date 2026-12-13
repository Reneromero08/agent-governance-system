"""Open references only after all four search arms and decisions are committed.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh observe218.py match --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from copy import deepcopy
from unittest.mock import patch

import band218
from band218 import SEALED, check, committed, finish, options, pins, require, routed
import fold214
import forecast194
import guard200
from observe216 import apply_queue
import pencil216
from queue216 import merge
import reader208
from strategy218 import PANELS
import weights214

STAGES = ("wave","match","fourth","weights","fold","direct","pencil")
SRC = ("observe218.py","strategy218.py","observe216.py","queue216.py","strategy.json",
       "policy.json","queue.json","selection.json","sparse.json")


def key(tag,name):
    require(tag in PANELS,"Unknown panel")
    return ("" if tag=="initial" else tag+"_")+name


def expanded(data,tag):
    require(tag in PANELS,"Unknown panel")
    dense = deepcopy(data["predictions"])
    s,c = data["sparse"]["rows"],data["selection"]["rows"]
    stages = [] if tag=="initial" else [data["queue"]]
    if tag in PANELS[2:]:
        stages.append(data["strategy"]["arms"][tag])
    for extra in stages:
        dense = apply_queue(dense,extra)
        s,c = merge(extra,s,c)
    return dense,s,c


def compare(args):
    data = {n:check(n+".json") for n in ("predictions","queue","sparse","selection","strategy")}
    for tag in (PANELS if args.write else reversed(PANELS)):
        dense,_,_ = expanded(data,tag)
        def load(name):
            if name=="predictions.json":
                return dense
            return check(key(tag,name) if name=="matches.json" else name)
        def store(name,src,write,**payload):
            require(name in ("matches.json","fourths.json"),"Unexpected output")
            if name=="matches.json":
                print(tag,"pairs",len(payload["matches"]["fixed"]["pairs"]),flush=True)
            finish(key(tag,name),src,write,**payload)
        def sources(*names):
            return pins(*SRC,*(key(tag,n) if n=="matches.json" else n for n in names))
        module = forecast194 if args.stage=="match" else guard200
        with patch.multiple(module,ARMS=("fixed",),LINKS=reader208.LINKS,check=load,finish=store,pins=sources):
            getattr(module,args.stage)(args.write)


def fold(args):
    src = pins(*SRC,*(k for k in fold214.SRC if k!="budget.json"))
    data = {n:check(n+".json") for n in ("predictions","queue","sparse","selection","strategy")}
    _,rows,_ = expanded(data,"midpoint")
    contour = fold214.BoundedContour.build(1.50,1216)
    items = [fold214.measure(r,contour) for r in (rows if args.write else reversed(rows))
             if not r["abstained"]]
    if not args.write:
        items.reverse()
    maximum = {k:max((r[k] for r in items),default=None) for k in ("closure","discrepancy","relative_size")}
    print("Fivefold",len(items),maximum)
    finish("fold.json",src,args.write,rows=items,maximum=maximum,
           scope="Primary midpoint arm. No new decisions from the finer grid.")


def run(args):
    committed(*SEALED)
    if args.stage in ("fourth","direct"):
        committed("waves",*(key(tag,"matches") for tag in PANELS))
    if args.stage=="direct":
        committed(*(key(tag,"fourths") for tag in PANELS))
    if args.stage in ("match","fourth"):
        compare(args)
    elif args.stage=="weights":
        with routed(weights214,extra=SRC),patch.object(weights214,"committed",committed):
            weights214.run(args)
    elif args.stage=="fold":
        fold(args)
    elif args.stage=="pencil":
        require(check("survey.json")["pairing"]["left_unpaired"],"No transfer needed")
        with routed(pencil216,extra=SRC),patch.multiple(pencil216,committed=committed,SEALED=SEALED):
            pencil216.run(args)
    else:
        band218.run(args)


if __name__=="__main__":
    run(options(__doc__,STAGES))
