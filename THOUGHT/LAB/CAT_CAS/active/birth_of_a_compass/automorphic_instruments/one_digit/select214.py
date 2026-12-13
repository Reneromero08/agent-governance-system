"""Choose the earlier minimizer of the worst gas error for each guide before grading.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh select214.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
import json

from band214 import HERE, finish, options, path, pins, require
from choose188 import blind_map
from gas_gap208 import ratios, numbers
from shift212 import PROBES
from verify_shift212 import EPS, wave_box, decide

ARMS = ("primary","dense","raw","short","unit","reverse","step5","step6","step7")
SRC = ("select214.py","sparse214.py","choose188.py","gas_gap208.py","score198.py","gas196.py",
       "shift212.py","verify_shift212.py","WaveGuide.lean","gas_boxes208.py","predictions.json","sparse.json")


def select(row,guide):
    target = [numbers(guide)]
    point = {str(p):ratios(row["products"][str(p)],target)["maximum"] for p in PROBES}
    choice = min(PROBES,key=lambda p:point[str(p)])
    box = wave_box(guide,row["fit"]["weights"])
    lo,hi = box[choice]
    runner = min(x for p,(x,y) in box.items() if p!=choice)
    unresolved = hi>=runner
    report = {k:("open" if unresolved else decide(lo,hi,e)[0]) for k,e in EPS.items()}
    return dict(choice=choice,loss=point,unresolved=unresolved,bracket=list(map(str,(lo,hi,runner))),answers=report)


def choose(job):
    i,x,r = job
    require(x["abstained"]==r["abstained"] and i==x["packet"],"Lost state")
    if x["abstained"]:
        return None
    guides = dict(x["forecasts"],dense=r["ratios"])
    require(set(guides)==set(ARMS),"Control")
    return {k:select(x,guides[k]) for k in ARMS}


def run(args):
    src = pins(*SRC)
    def raw(s):
        return json.loads((HERE/path(s+".json")).read_bytes())
    jobs = [(i,t,w) for i,(t,w) in enumerate(zip(raw("sparse")["rows"],raw("predictions")["rows"]["fixed"],strict=True))]
    args.workers = 1
    rows = blind_map(choose,jobs,args)
    for k in ("primary","dense","raw"):
        print(k,Counter(v[k]["answers"]["quarter"] for v in rows if v),
              "unresolved",sum(v[k]["unresolved"] for v in rows if v))
    finish("selection.json",src,args.write,rows=rows,arms=ARMS,eps={k:str(e) for k,e in EPS.items()},menu=PROBES,
           scope="Frozen choices. Compare exact squared gap enclosures on stored guide and fitted weights.")


if __name__=="__main__":
    run(options(__doc__))
