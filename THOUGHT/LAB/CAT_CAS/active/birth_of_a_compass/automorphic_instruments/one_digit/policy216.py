"""Seal both disk policies and the full list of switches without access to comparison values.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh policy216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter

from band216 import finish, options, pins, require
from budget214 import budget, charges, LIMIT, RHO
from choose188 import blind_map
from disc214 import decide
from prefer214 import prefer
from queue216 import load, merge
from shift212 import P, PROBES
from verify_shift212 import relative

ARMS = ("uniform","site")
SRC = ("policy216.py","queue216.py","prefer214.py","SafePrefix.lean","FoldBudget.lean",
       "budget214.py","FOLD214.md","disc214.py","DISC214.md","select214.py","sparse214.py",
       "shift212.py","choose188.py","verify_shift212.py","sparse.json","selection.json","queue.json")


def forecast(job):
    s,selection,table = job
    i = s["packet"]
    require(s["abstained"]==(selection is None),"Selection mismatch")
    if s["abstained"]:
        return dict(packet=i,abstained=True)
    bank,w = s["products"],s["forecasts"]["primary"]
    gaps = {p:max(relative(x,y) for x,y in zip(bank[str(p)],w,strict=True)) for p in PROBES}
    original = min(PROBES,key=gaps.get)
    require(original==selection["primary"]["choice"],"Stored minimizer differs from exact choice")
    b = budget(s,table)
    disks = decide(s,selection,b)
    outputs = {k:prefer(original,disks[k]["inside"]) for k in ARMS}
    require(all(p<=original and (p==original or p in disks[k]["inside"]) for k,p in outputs.items()),
            "Unsafe prefix decision")
    return dict(packet=i,abstained=False,budget=b,disks=disks,original=original,outputs=outputs,
                gap2={str(k):str(v) for k,v in gaps.items()})


def run(args):
    src = pins(*SRC)
    table = charges()
    sparse,choices = merge(load("queue"),load("sparse")["rows"],load("selection")["rows"])
    jobs = [(s,c,table) for s,c in zip(sparse,choices,strict=True)]
    args.workers = 1
    rows = blind_map(forecast,jobs,args)
    require([v["packet"] for v in rows]==list(range(len(rows))),"Packet order")
    active = [r for r in rows if not r["abstained"]]
    for k in ARMS:
        print(k,Counter(r["disks"][k]["menu"] for r in active),"switches",
              [(r["packet"],r["original"],r["outputs"][k]) for r in active if r["original"]!=r["outputs"][k]])
    print("Correction cutoffs",Counter(r["budget"]["chosen"] for r in active))
    finish("policy.json",src,args.write,rows=rows,table=table,uniform=str(LIMIT),first_six=str(RHO),
           expect=dict(all_accurate=[p for p in P if 37<=p<=157],some_miss=163,at_least_one_gain=True,
                       max_regret=1,coverage=len(rows)),
           scope="Policy sees one fitted packet and the charge table. All outputs precede comparisons.")


if __name__=="__main__":
    run(options(__doc__))
