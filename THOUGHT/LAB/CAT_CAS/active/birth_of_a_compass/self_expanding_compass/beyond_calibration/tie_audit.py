"""Retrospective analysis of development-only ties after expanding each mask reference.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct intermediate questions and preserve alternative continuations on unseen inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from hashlib import sha256
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent
PIN = "3c2dfe95bd6f239e66b5777391c76c11300ec04ba77833d6c5775f687a8ed1ab"


def expanded(p):
    if p["kind"]=="defer":
        return [p["kind"],p["reason"]]
    return [p["kind"],p["anchor"],[[op,p["bank"][a],p["bank"][b]] for op,a,b in p["action"]]]


def describe(body,index):
    rows = body["evidence"]
    n = index+1
    same = []
    sizes = []
    inputs = 0
    checks = 0
    for row in rows:
        candidate = row["choices"][n]
        selected = row["choices"][body["winner"]+1]
        same.append(expanded(candidate)==expanded(selected))
        sizes.append(len(candidate.get("bank",[])))
        if candidate["kind"]!="defer":
            query = {k:candidate[k] for k in ("kind","bank","action")}
            raw = json.dumps(query,sort_keys=True,separators=(",",":")).encode()
            key = sha256(raw).hexdigest()
            for receipt in row["observations"][key]:
                work = receipt["compiled"]["bank"]
                inputs += work["inputs"]
                checks += work["checks"]
    return dict(program=index,equivalent=same,sizes=sizes,positions=sum(sizes),
                inputs=inputs,checks=checks)


def main():
    raw = (ROOT/"model.holo").read_bytes()
    if sha256(raw).hexdigest()!=PIN:
        raise ValueError("Wrong development packet")
    body = json.loads(raw)["geometry"]["coordinates"]["data"]
    selected = body["totals"][body["winner"]+1]
    ties = [describe(body,i) for i,r in enumerate(body["totals"][1:]) if r==selected]
    for t in ties:
        print(t["program"],sum(t["equivalent"]),t["positions"],t["inputs"],t["checks"])
    report = dict(development=PIN,selected=body["winner"],procedures=ties)
    data = json.dumps(report,sort_keys=True,indent=2)+"\n"
    target = ROOT/"ties.json"
    if sys.argv[1:]==["record"] and not target.exists():
        with target.open("x") as stream:
            stream.write(data)
    if sys.argv[1:] not in (["record"],["check"]) or target.read_text()!=data:
        raise ValueError("Use record or check with matching evidence")


if __name__=="__main__":
    main()
