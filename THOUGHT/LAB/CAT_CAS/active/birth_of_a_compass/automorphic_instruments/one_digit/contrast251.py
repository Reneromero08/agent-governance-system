"""Compare frozen angle, real-axis position and sampling choices.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh contrast251.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer prime invariants from odd angular magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard calibration on the existing 76 levels
OFF-FRAME: estimates coefficients under an unknown constant gain
"""

import json
from collections import Counter

from grade251 import accepted,errors,ticks,U,verdict
from peel227 import digest,encoded,lock,mode,need,save


def match(row,ref):
    v = verdict(accepted(row),ref)
    raw = verdict(row["raw"],ref)
    moments = errors(row["moments"],ref["moments"])
    return dict(status=v["all"],pair=v["pair"],raw=raw["all"],
                far=max((h for l,h in v.get("error",[])),default=None),
                raw_far=max((h for l,h in raw.get("error",[])),default=None),
                reserve=max(h for l,h in moments),min_error=max(l for l,h in moments))


def summarize(results):
    out = {k:dict(Counter(x[k] for x in results)) for k in ("raw","pair","status")}
    for key in ("far","raw_far","reserve"):
        out[key] = max((x[key] for x in results if x[key] is not None),default=None)
    for name,fn in (("miss",lambda x:x["status"]=="miss"),
                    ("abstain",lambda x:x["status"]=="abstain"),
                    ("outside",lambda x:x["min_error"]>U//2000),
                    ("overlap",lambda x:x["min_error"]<=U//2000<x["reserve"])):
        out[name] = [j for j,x in enumerate(results) if fn(x)]
    return out


def compare(readings,original):
    table = {}
    need(len(readings)==len(original)==76,"All levels")
    for design in readings[0]:
        table[design] = {}
        for arm in ("clean","plus","minus"):
            scores = [match(row[design][arm],ref["ref"]) for row,ref in
                      zip(readings,original,strict=True)]
            table[design][arm] = dict(summary=summarize(scores),rows=scores)
    return table


def run(write):
    a,b = lock("rerender251.json"),lock("grade251.json")
    d = json.loads(a)
    need(d["inputs"]["grade251.json"]==digest(b),"Grade reference changed")
    table = compare(d["rows"],json.loads(b)["rows"])
    save("contrast251.json",encoded(dict(forecasts=digest(a),grade=digest(b),table=table)),write)
    for k,arm in table.items():
        s = arm["clean"]["summary"]
        print(k,"clean",s["status"],"raw",s["raw"],"max",s["raw_far"],
              "reserve misses",len(s["outside"]))
        for key in ("plus","minus"):
            print(key,arm[key]["summary"]["status"],arm[key]["summary"]["raw"])


if __name__=="__main__":
    run(mode())
