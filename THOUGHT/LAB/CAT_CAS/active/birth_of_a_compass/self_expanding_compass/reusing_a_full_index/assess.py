"""Rebuild the two populations after sealing and score every record.

FRAME: readout
OFF-FRAME: scalar verification of frozen search and storage certificates
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, diagnose a storage failure and reconstruct a search schedule using the inherited joining rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite memory scheduling in a binary observation language
"""
from hashlib import sha256
import json
import sys

from cursors import HERE,check
from ground_truth import judge
from measure import scores
from streams import tasks

POLICY = "2a41419b2b64d798f67702a34f070d65320de0776281b2df3dbcb0daaaa177ec"
INPUTS = ("3d25241e92747481ec6d6973eb321c81a53982100e967ba592252e393c870c03","6831f31c76d96b5c1fdfba54c033deaae09d6ea0aadf5c4d3e10a5163bd3d99f")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def encode(obj):
    return (json.dumps(obj,sort_keys=True,indent=2)+"\n").encode()


def load_cohort(c):
    path = HERE/f"frozen{c}.holo"
    check(digest(path)==INPUTS[c],"Changed record")
    obj = json.loads(path.read_bytes())
    loan = obj["restoration"]
    check(loan["restored"] and loan["pre_hash"]==loan["post_hash"],"Loan failed")
    data = obj["geometry"]["coordinates"]
    check(data["parent"]==POLICY==digest(HERE/"policy.holo") and data["cohort"]==c
          and data["sources"]=={f:digest(HERE/f) for f in
              ("evaluate_policy.py","calibrate_memory.py","streams.py")},"Source mismatch")
    return data


def score(mode="check"):
    check(mode in ("record","check"),"Invalid action")
    groups,detail = [],[]
    for c,pin in enumerate(INPUTS):
        rows = load_cohort(c)["rows"]
        group = []
        for i,(task,row) in enumerate(zip(tasks(c),rows,strict=True)):
            truth = judge(c,i,task,row)
            group.append((row,truth))
            detail.append(truth)
        groups.append(group)
    metrics = scores(groups)
    body = dict(inputs=list(INPUTS),audit=detail,metrics=metrics)
    raw = encode(body)
    target = HERE/"scores.json"
    if mode=="record" and not target.exists():
        with target.open("xb") as out:
            out.write(raw)
    check(target.read_bytes()==raw,"Scoring drift")
    return metrics


if __name__=="__main__":
    m = score(*sys.argv[1:])
    print(m["curves"]["4096"],m["intervals"],m["useful"])
    print("scores.json",digest(HERE/"scores.json"))
