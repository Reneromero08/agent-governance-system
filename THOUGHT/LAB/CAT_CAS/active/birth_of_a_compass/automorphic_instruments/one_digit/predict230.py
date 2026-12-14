"""Make blind weight predictions using the unchanged eight-reading observer of experiment 229.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh predict230.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict Hecke weights from the opposite reflection sector
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard cusp reconstruction from published spectral seeds
OFF-FRAME: estimates individual coefficients under a fixed orientation convention
"""

import json

from angular229 import DESIGNS,TICKS,forecast
from peel227 import digest,encoded,lock,mode,need,save


def run(write):
    raw = lock("picard230.json")
    d = json.loads(raw)
    sources = {p:digest(lock(p)) for p in ("predict230.py","angular229.py","peel227.py")}
    need(all(d["inputs"][p]==h for p,h in sources.items()),"Changed estimator")
    sources["picard230.json"] = digest(raw)
    need(tuple(d["sites"])==DESIGNS["eight"][0] and d["scale"]==TICKS,"Changed grid")
    need(len(d["rows"])==6 and all(len(r)==3 for r in d["rows"]),"Panel")
    rows = []
    for r in d["rows"]:
        # Never pass two transcripts to an estimator. Each call starts from zero.
        a,b,c = [forecast(v) for v in r]
        rows.append(dict(primary=a,conjugate=b["eight"],raw_odd=c["eight"]))
    data = encoded(dict(inputs=sources,rows=rows))
    save("predict230.json",data,write)
    print("Forecast digest",digest(data))


if __name__=="__main__":
    run(mode())
