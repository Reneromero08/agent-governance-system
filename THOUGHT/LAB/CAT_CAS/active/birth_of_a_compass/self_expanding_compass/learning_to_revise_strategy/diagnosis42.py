"""Post-hoc breakdown of completed trials, using only the sealed audit.

FRAME: calibration
CONSTRUCTION INPUTS: none, this script cannot change any actions
VERIFICATION INPUTS: scored decisions and the predeclared two-branch continuations
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, detect and repair a limitation of an inherited learning rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from run import HERE, TRANSFER


def analyze():
    raw = (HERE/"transfer42.holo").read_bytes()
    if sha256(raw).hexdigest()!=TRANSFER:
        raise ValueError("transfer changed")
    data = json.loads(raw)["geometry"]["coordinates"]
    stats = data["stats"]["combined"]
    counts = defaultdict(Counter)
    for bag in data["bags"]:
        for name in ("extended","changes"):
            agent = bag[name]["learner"]
            probes = {t:(k,x,y) for t,k,x,y in agent["probes"]}
            for e in agent["events"]:
                if e["kind"]=="propose":
                    continue
                ok = e["score"]>20 and 0<e["new"]<e["n"]
                if e["kind"]=="install":
                    tag = "installed"
                elif ok and e["n"]<6:
                    tag = "count alone"
                elif e["n"]<6:
                    tag = "few and failed another test"
                elif e["new"] in (0,e["n"]):
                    tag = "one sided"
                else:
                    tag = "score"
                c = counts[tag]
                c["completed"] += 1
                if e["t"] not in probes:
                    continue
                k,base,priced = probes[e["t"]]
                if k!=e["kind"]:
                    raise ValueError("ambiguous probe")
                c.update(eligible=1,base_wins=int(base>0),priced_wins=int(priced>0),
                         base_gain=base,priced_gain=priced)
    for k,c in sorted(counts.items()):
        print(k,dict(c))
    costs = stats["cost"]
    estimated = costs["learn"]-sum(stats["work"][k] for k in ("order","copy","gaps"))
    print("No sorting, copying or gap construction charge",estimated,"parent",costs["parent"])
    return counts


if __name__=="__main__":
    analyze()
