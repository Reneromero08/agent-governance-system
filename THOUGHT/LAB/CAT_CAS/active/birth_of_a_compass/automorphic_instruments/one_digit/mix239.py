"""Check the sealed pair forecasts against every mixed triple.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh mix239.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an association code to higher Picard wave levels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bind split-prime contrasts from reconstructed Gaussian lifts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from flint import ctx

from ask238 import prefix_only
from binding239 import tally,grade
from bound235 import load,pins
from pairs239 import PLAN,mixed,raw
from pilot238 import compact
from read239 import score
from wave239 import PAID,packet
from peel227 import need,save,mode,lock,digest

SRC = (PLAN,"mix239.py","pairs239.json","pairs239.py","read239.py","binding239.py",
       "low_wave239.json","high_wave239.json","bound235.json","bound236.json",
       "ask238.py","pilot238.py","wave239.py","panel234.py","predict238.py","review238.py")


def check(records,forecast):
    t = tally(records)
    misses = set(i for i,r in enumerate(records) if not grade(r)["pair"][1])
    alarms = set(forecast)
    return dict(totals=t,missed=sorted(misses-alarms),spurious=sorted(alarms-misses),
                observed=sorted(misses))


def run(write):
    ctx.threads,ctx.prec = 1,192
    seed = digest(lock(PLAN))
    lock("pairs239.json")
    readers,opts = load("bound235.json")["readers"],load("bound236.json")["options"]
    pool = raw()
    out = {"nominal":[],"stress":[]}
    for i,t in enumerate(mixed()):
        tag = "mix"+str(i)
        row = packet([pool[j] for j in t],seed,tag)
        for k in out:
            b,p = prefix_only(row,readers,opts,PAID,k=="stress",False)
            out[k].append(score(seed,tag,b,p,opts,False))
    results = {}
    for k,d in out.items():
        result = check(d,load("pairs239.json")["results"][k]["forecast"])
        t = result["totals"]
        print(k,t["sizes"],"missed",len(result["missed"]),"spurious",len(result["spurious"]),
              "observed",len(result["observed"]),{a:(v["guaranteed"],v["realized"])
                  for a,v in t["scores"].items()})
        results[k] = result
    # Full replay digest over all rank supports. Retain every non-singleton case.
    detail = {k:{i:r for i,r in enumerate(d) if len(r["links"])>1} for k,d in out.items()}
    save("mix239.json",compact(dict(inputs=pins(*SRC),results=results,
                                    detail=detail,all_cases_sha256=digest(compact(out)))),write)


if __name__=="__main__":
    run(mode())
