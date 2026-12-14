"""Post-score diagnostic only. Would using the simple control on refusals fix the policy?

FRAME: readout
OFF-FRAME: independent evaluation of frozen minimum cost claims
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, model the work of repairing expensive measurements and reuse the model on unfamiliar geometry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary sensor recipes and software network transfer
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PREDICTIONS = "b06ddae1927210c62d96dfeeb7e35ab20f50046234f6cc5b7372a1b00d32ab00"
SCORES = "928c39f3c85146568e155de127d5bbad88c30a6c2e99c09d07580c536491f229"


def load(name,pin):
    raw = (ROOT/name).read_bytes()
    if sha256(raw).hexdigest()!=pin:
        raise ValueError("Bad record "+name)
    return json.loads(raw)


def main():
    rows = load("proposals.holo",PREDICTIONS)["geometry"]["coordinates"]["rows"]
    outcomes = load("scores.json",SCORES)["rows"]
    counts = Counter()
    missing = Counter()
    for row,answer in zip(rows,outcomes,strict=True):
        c,m = row["strategies"]["learned"]
        p,s = row["strategies"]["sparse"]
        if m is None:
            if c:
                raise ValueError("Already spent some visits")
            counts["additional"] += int(s is not None)
            counts["declined_already_optimal"] += int(answer[3]==answer[4])
            c,m = p,s
        elif s is None:
            counts["only_learned"] += 1
        if m is None:
            missing[answer[4]] += 1
        counts.update(paid=(m or row["initial"]).bit_count(),visits=c,certified=int(m is not None))
    print(dict(counts),dict(missing))
    if counts!=Counter(additional=114,declined_already_optimal=30,only_learned=38,
                       paid=1289,visits=2192129,certified=360) or missing!={3:1,4:11,5:2}:
        raise ValueError("Different post-score result")


if __name__=="__main__":
    main()
