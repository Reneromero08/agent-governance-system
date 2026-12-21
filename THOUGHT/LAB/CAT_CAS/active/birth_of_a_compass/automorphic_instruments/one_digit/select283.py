"""Exact finite multicover for a frozen two-amplitude interval reader.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh select283.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify access that separates synchronized injection from source
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: synthetic signed coefficient access with public phase commands and optional monitor paths
"""
from itertools import combinations
from math import comb
from pathlib import Path
import json

from design282 import Q, check, pin, save
from verify281 import read,RAW,E,S,NEW

PAIRS = list(combinations(range(76),2))
ALL = (1<<len(PAIRS))-1
FILES = [*NEW,"access283.json","select283.py","verify280.py","verify281.py"]


def gaps(bank,i,j):
    return [max(0,l-y,x-h) for (l,h),(x,y) in zip(bank[i],bank[j],strict=True)]


def inputs():
    d = json.loads(Path("access283.json").read_bytes())
    check(all(pin(f)==h for f,h in d["inputs"].items()),"access pins")
    design = d["design"]
    a = design["answer"]
    check(design["axes"][0]==[1,1] and design["axes"][a["monitor"]]==[1,0],"axes")
    radius = sum(Q(E)/Q(m) for m in a["margins"])
    threshold = 2*radius
    bank = read()
    masks = [0]*len(RAW)
    for code,(i,j) in enumerate(PAIRS):
        for slot,g in enumerate(gaps(bank,i,j)):
            if g>100*threshold:
                masks[slot] |= 1<<code
    return masks,bank,threshold


def certified(sub,masks):
    one = two = three = 0
    for j in sub:
        mask = masks[j]
        three |= two&mask
        two |= one&mask
        one |= mask
    return three


def run():
    masks,bank,t = inputs()
    visits = 0
    hist = []
    winner = None
    # First lexicographic solution. Record a failure histogram for every
    # smaller size by the index of its first unresolved pair.
    for k in range(3,9):
        rejected = [0]*len(PAIRS)
        for sub in combinations(range(len(RAW)),k):
            if visits==20000000:
                break
            visits += 1
            bad = ALL^certified(sub,masks)
            if not bad:
                winner = sub
                break
            rejected[(bad&-bad).bit_length()-1] += 1
        hist.append(dict(size=k,rejections=sum(rejected),total=comb(len(RAW),k),
                         witnesses={i:n for i,n in enumerate(rejected) if n}))
        if winner is not None or visits==20000000:
            break
    out = dict(inputs={f:pin(f) for f in FILES},history=hist,visits=visits,threshold=str(t/S))
    if winner is None:
        return out
    k = len(winner)
    subsets = dict(chosen=winner,all=tuple(range(len(RAW))),first=tuple(range(k)),
                   rotated=tuple((v+1)%len(RAW) for v in winner))
    stats = {}
    for label,subset in subsets.items():
        ok = certified(subset,masks)
        val,i,j = min((sorted((gap[r] for r in subset),reverse=True)[2],i,j)
                      for i,j in PAIRS for gap in (gaps(bank,i,j),))
        stats[label] = dict(guaranteed=ok.bit_count(),bottleneck=[i,j],floor=str(Q(val,S)),
                            sufficient=str(t/val) if val else None)
    return dict(**out,subset=winner,coordinates=[RAW[i] for i in winner],scores=stats)


if __name__=="__main__":
    d = run()
    save("choice283.json",d)
    print([(r["size"],r["rejections"]) for r in d["history"]])
    print({k:v for k,v in d.items() if k not in ("inputs","history")})
