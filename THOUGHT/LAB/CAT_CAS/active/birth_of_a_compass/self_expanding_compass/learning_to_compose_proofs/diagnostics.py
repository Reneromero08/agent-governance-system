"""Post-score tests of the cost of trusting a provisional rule.

FRAME: calibration
CONSTRUCTION INPUTS: sealed evidence after scoring
VERIFICATION INPUTS: independently recomputed triple partition and counterfactual
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to choose and combine evidence for transferable constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite program synthesis, binary shifts and two held-out laws
"""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from lift_fifth import grow, inherited
from relations import need

ROOT = Path(__file__).resolve().parent


def read(name,pin):
    blob = (ROOT/name).read_bytes()
    need(sha256(blob).hexdigest()==pin,"evidence changed")
    return json.loads(blob)["geometry"]["coordinates"]


def main():
    lift = read("thirteen.holo","0f4d74fb4e687524b64c53d90a88d9a151ed4893b7146c0eaa493ae8e52cb383")["lift"]
    frozen = read("transfer.holo","5085e629936894763d1d56363ccd1db03a959fac27a0d05c6a8754107ef93a89")["results"]
    q = lift["query"]["changes"][0]["query"]
    triples = [sorted(row) for row in combinations(q,3) if row[0]^row[1]^row[2]==0]
    need(len(triples)==2 and sorted(sum(triples,[]))==sorted(q),"not a split")
    print("counterexample",triples)
    start = inherited()
    # Offline negative control. No unchecked rule enters any production arm.
    for j in (0,1):
        rule = lift["query"]["before"][j]
        alone = grow(start,rule,guard=False)
        actual = lift["searches"]["first" if j==0 else "revised"]
        print("projected width without checks",alone["width"],"checked",actual["width"])
        if j==0:
            need(alone["width"]>actual["width"],"missing effect of unsafe pruning")
        else:
            need(alone["basis"]==actual["basis"],"revised screen not sufficient here")
    for arm in ("learned","direct","round","order","basis","active","full","plain"):
        rows = [d["summary"]["arms"][arm] for d in frozen.values()]
        print(arm,"total",sum(sum(t["grades"]) for t in rows),
              "work",sum(t["spend"] for t in rows),"checks",sum(t["checks"] for t in rows))
    for name,d in frozen.items():
        stale = sum(bool(change) and not change[-1][-1] for change in
                    (p["arms"]["active"]["changes"] for p in d["panels"]))
        print(name, "all screens refuted",stale)
    print("independent certificate comparisons",sum(sum(a["costed_checks"] for a in
          p["arms"].values()) for d in frozen.values() for p in d["panels"]))


if __name__=="__main__":
    main()
