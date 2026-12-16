"""Independent summary of sealed data, sample counts and paired differences.

FRAME: bridge
CONSTRUCTION INPUTS: unsigned separation masks, arbitrary fault budget, small training records and a local update language
VERIFICATION INPUTS: sealed partitions, physical populations, trial outcomes, held-out decisions and independent upper bounds
CARRIER: catalytic_tape
REPRO: python -B run77.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize useful questions before seeing the record
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite calibrated catalogues, independent settings and a reversible weight register
"""
from pathlib import Path
import json
from hashlib import sha256
from collections import Counter

HERE = Path(__file__).resolve().parent


def packets():
    parent = None
    data = []
    for name in ("policy77","questions77","scores77"):
        raw = (HERE/(name+".holo")).read_bytes()
        x = json.loads(raw)["geometry"]["coordinates"]
        if parent:
            assert x["parent"]==parent
        parent = sha256(raw).hexdigest()
        assert parent==(HERE/(name+".sha256")).read_text().strip()
        data.append(x)
    for name,h in data[0]["inputs"]["here"].items():
        assert sha256((HERE/name).read_bytes()).hexdigest()==h
    return data


def audit():
    policy,plans,result = packets()
    print("trained",policy["fit"],plans["charges"])
    group = []
    for rec in result["rows"]:
        assert rec["valid"] and rec["optimal"] and rec["challenge"] and rec["relabelled"]
        assert rec["used"]==rec["min"]<=rec["greedy"]
        if rec["tag"][0]=="paths":
            print(rec["tag"],rec["classes"],rec["used"],rec["rounds"],rec["once_bad"])
        else:
            g = rec["actual"]
            assert g["right"]==g["readings"]
            assert (g["witness"] is None)==(rec["kind"]=="full")
            group.append(rec)
    for name,items in [("all",group)]+[(str(r),[v for v in group if v["fault"]==r]) for r in range(4)]:
        d = Counter()
        for v in items:
            d.update([v["kind"]])
            d.update({k:v[k] for k in ("width","used","greedy","fixed","won","total","direct",
                                      "once_won","exact","classes")})
            d.update(once_unsafe=bool(v["once_bad"]),shuffled_unsafe=bool(v["blind"]),
                     saved=v["used"]<v["greedy"])
            d.update({k:v["actual"][k] for k in ("readings","events")})
        print(name,dict(d))
    print("calibration",sum(v["attempts"] for v in group if v["fault"]==0))
    examples = [(i,v) for i,v in enumerate(group) if v["kind"]=="weaker"]
    if examples:
        i,v = max(examples,key=lambda x:x[1]["direct"]-x[1]["won"])
        print("example",i,v,plans["plans"][i])


if __name__=="__main__":
    audit()
