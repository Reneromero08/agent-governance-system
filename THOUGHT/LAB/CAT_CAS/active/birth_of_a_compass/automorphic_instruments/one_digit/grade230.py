"""Grade the sealed odd forecasts against independent cosine-sector enclosures.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade230.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict Hecke weights from the opposite reflection sector
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard cusp reconstruction from published spectral seeds
OFF-FRAME: estimates individual coefficients under a fixed orientation convention
"""

import json
from fractions import Fraction as Q

from even230 import box,TICK
from peel227 import HERE,need,lock,save,digest,encoded,mode


# G entries after the pilot, in table order. The reference does not load the sine solve.
LEVELS = ("20.70798880","22.96230105","23.88978413","25.72392169","25.91864376","27.14498438")
ARMS = ("return","eight","eight_plus","eight_minus","conjugate","raw_odd")


def enclose(x):
    return [int((x*TICK).lower().floor().unique_fmpz()),
            int((x*TICK).upper().ceil().unique_fmpz())]


def witness(seed):
    raw,interval = box(seed)
    terms = [[enclose(row[0])]+[enclose(v)[1] for v in row[1:]] for row in raw]
    bounds = [enclose(v) for v in interval]
    return dict(seed=seed,terms=terms,bounds=bounds,
                gap=bounds[1][0]-bounds[2][1])


def score(prediction,bounds):
    decisions = {}
    for arm in ARMS:
        row = prediction["primary"][arm] if arm in ARMS[:4] else prediction[arm]
        ref = [bounds[k] for k in ((0,2,1) if arm=="conjugate" else (0,1,2))]
        scored = []
        for text,(lo,hi) in zip(row,ref,strict=True):
            t = Q(text)*TICK
            need(t.denominator==1 and lo<=hi,"Decimal resolution")
            x = int(t)
            small,large = max(lo-x,x-hi,0),max(abs(x-lo),abs(x-hi))
            state = "pass" if large<=3*TICK//100 else "miss" if small>3*TICK//100 else "open"
            scored.append([small,large,state])
        decisions[arm] = scored
    return decisions


def summary(rows):
    total = {}
    for arm in ARMS:
        values = [v for row in rows for v in row["score"][arm]]
        d = {s:sum(v[2]==s for v in values) for s in ("pass","miss","open")}
        d["worst"] = [max(v[k] for v in values) for k in (0,1)]
        total[arm] = d
    return total


def run(write):
    # Input order was frozen before this reference calculation.
    src = {f:digest(lock(f)) for f in ("PICARD_PLAN230.md","even230.py","predict230.json","angular229.py",
                                      "picard230.json","predict230.py","peel227.py")}
    src["grade230.py"] = digest((HERE/"grade230.py").read_bytes())
    rows = []
    for seed in LEVELS:
        w = witness(seed)
        print(seed,w["bounds"],"gap lower",w["gap"]/TICK,flush=True)
        rows.append(w)
    fore = json.loads(lock("predict230.json"))
    need(all(src[n]==h for n,h in fore["inputs"].items()),"Forecast changed")
    for row,forecast in zip(rows,fore["rows"],strict=True):
        row["score"] = score(forecast,row["bounds"])
    sums = summary(rows)
    print(sums)
    data = encoded(dict(inputs=src,scale=TICK,rows=rows,summary=sums))
    save("grade230.json",data,write)


if __name__=="__main__":
    run(mode())
