"""Keep the original and supplemental matches distinct before predicting fourth zeros.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh observe214.py match --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

import band214
from band214 import FROZEN, check, committed, finish, options, pins, require
import forecast194
import guard200
import reader208

SEALED = (*FROZEN,"selection","queue")
SRC = ("observe214.py","queue214.py","queue.json","selection.json","sparse.json","predictions.json")


def extra(name):
    if name in ("matches.json","fourths.json"):
        return check("extra_"+name)
    d = check(name)
    if name=="predictions.json":
        supplement = check("queue.json")
        q = supplement["addition"]
        if q:
            i = supplement["packet"]
            require(d["rows"]["fixed"][i]["abstained"] and q["packet"]==i,"Can't replace an accepted case")
            d["rows"]["fixed"][i],d["details"][i] = q["wave"],q["detail"]
    return d


def run(args):
    committed(*SEALED)
    if args.stage in ("fourth","direct"):
        committed("matches","extra_matches")
    if args.stage=="direct":
        committed("fourths","extra_fourths")
    band214.run(args)
    if args.stage not in ("match","fourth"):
        return

    def save(n,src,write,**values):
        require(n in ("matches.json","fourths.json"),"Supplement output")
        finish("extra_"+n,src,write,**values)

    def sources(*ns):
        return pins(*SRC,*("extra_"+n if n=="matches.json" else n for n in ns))

    module = forecast194 if args.stage=="match" else guard200
    with patch.multiple(module,ARMS=("fixed",),LINKS=reader208.LINKS,check=extra,finish=save,pins=sources):
        getattr(module,args.stage)(args.write)


if __name__=="__main__":
    run(options(__doc__,("wave","match","fourth","direct")))
