"""Recreate every logged answer by a separate circular successor calculation.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B occupancy_audit.py
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import median
import numpy as np

BASE = Path(__file__).resolve().parent


def audit():
    raw = (BASE/"occupancy_runs.jsonl").read_bytes()
    assert sha256(raw).hexdigest()=="2028bf7c1a3a7f2bf5520426a48507282f66a04ab814388ae36639eb90b5dcf1"
    records = iter(map(json.loads,raw.splitlines()))
    meta = next(records)
    assert meta["source"]==sha256((BASE/"occupancy.py").read_bytes()).hexdigest()
    scores = json.loads((BASE/"occupancy_pairs.json").read_text())["rows"]
    totals = Counter()
    table = {}
    for seed in range(68101,68108):
        for b in (256,4096,16384):
            w = (1<<32)//b
            for regime,n in (("light",2*b),("dense",6*b),("cluster",4*b)):
                row = f"{b}-{regime}"
                t = Counter()
                for i in range(16384//b):
                    log = next(records)
                    assert (log["row"],log["seed"],log["i"])==(row,seed,i)
                    rng = Random(f"window/{seed}/{row}/{i}")
                    off = rng.getrandbits(32)
                    xs = np.fromiter((rng.getrandbits(32) for _ in range(n)),np.int64)
                    if regime=="cluster":
                        xs = (xs//(4*w)*(4*w)+xs%(2*w)+off)%(1<<32)
                    xs.sort()
                    ys = np.fromiter((rng.getrandbits(32) for _ in range(64*b)),np.int64)
                    pos = xs.searchsorted(ys)
                    hit = ((xs[pos%n]-ys)%(1<<32)<w)
                    assert sha256(hit.tobytes()).hexdigest()==log["output"]
                    assert int((~hit).sum())==log["signal"]
                    totals.update(queries=len(ys),empty=log["signal"],panels=1)
                    t.update(log["ns"])
                best = min(t["pairs"],t["arrays"],t["search"])
                table.setdefault(row,[]).append(t["gaps"]/best)
    assert next(records,None) is None
    for row,xs in table.items():
        med = median(xs)
        err = max(med-min(xs),max(xs)-med)
        assert scores[row]["candidate"]["value"]==med and scores[row]["uncertainty"]==err
        totals.update(wins=sum(x<1 for x in xs),qualified=int(1-med-err>=0.05))
        print(row,round(100*(1-med),2),round(100*err,2),1-med-err>=0.05)
    print(dict(totals))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    audit()
