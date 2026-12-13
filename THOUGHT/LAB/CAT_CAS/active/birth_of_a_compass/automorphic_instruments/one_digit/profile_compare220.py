"""Match the separate profile forecasts, then isolate their fourth roots only after the assignments are committed.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh profile_compare220.py match --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

from band220 import SEALED, check, committed, finish, options, pins, require
import forecast194
import guard200
from observe218 import expanded
import reader208

PARTS = ("predictions","queue","sparse","selection","strategy","profile")
SRC = ("profile_compare220.py","profile220.py","PROFILE220.md","observe218.py","observe216.py",
       "guard200.py","forecast194.py",*(k+".json" for k in PARTS))


def merged(data):
    bank,ss,_ = expanded(data,"midpoint")
    out = bank["rows"]["fixed"]
    applied = data["profile"]
    ids = [v["packet"] for v in applied["rows"]]
    extra = {v["packet"]:v for v in applied["additions"]}
    require(ids==[i for i,s in enumerate(ss) if s["abstained"] or set(s["fit"]["faults"]) & {"dr","rank"}]
            and sorted(extra)==[v["packet"] for v in applied["rows"] if v["profile"]["accepted"]],
            "Changed profile inventory")
    for trial in applied["rows"]:
        i = trial["packet"]
        if i in extra:
            v = extra[i]
            out[i],bank["details"][i],ss[i] = v["wave"],v["detail"],v["sparse"]
        else:
            product = bank["details"][i]["product"]
            out[i] = guard200.abstain(trial["receipt"])
            bank["details"][i] = dict(product=product,estimates=None)
            ss[i] = dict(packet=i,abstained=True)
    return bank,ss


def run(args):
    committed(*SEALED,"profile")
    if args.stage=="fourth":
        committed("waves","profile_matches")
    predictions,_ = merged({k:check(k+".json") for k in PARTS})
    def translate(k):
        return "profile_matches.json" if k=="matches.json" else k
    def read(k):
        return predictions if k=="predictions.json" else check(translate(k))
    def sources(*names):
        return pins(*SRC,*(translate(n) for n in names))
    def save(k,src,write,**payload):
        require(k in ("matches.json","fourths.json"),"Wrong output")
        finish("profile_"+k,src,write,**payload)
    mod = forecast194 if args.stage=="match" else guard200
    with patch.multiple(mod,ARMS=("fixed",),LINKS=reader208.LINKS,check=read,finish=save,pins=sources):
        getattr(mod,args.stage)(args.write)


if __name__=="__main__":
    run(options(__doc__,("match","fourth")))
