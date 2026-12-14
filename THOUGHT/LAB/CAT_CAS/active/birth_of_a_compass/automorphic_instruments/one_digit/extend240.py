"""Apply the cheap designs to the same mixed samples using new old-level readings.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh extend240.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict hidden link failures from a separate wave representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast ambiguity in shuffled split-prime measurements
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from flint import ctx
from bound235 import load,pins
from forecast240 import PLAN,OPTIONS,references
from inspect240 import columns,validate,check
from pairs239 import raw
from pilot238 import sites,compact
from match240 import grade
from wave239 import raw as sample
from peel227 import need,digest,mode,save,lock
from gas240 import MENU

SRC = ("MIX_PLAN240.md","extend240.py","gas240.json","match240.json","inspect240.json",
       "low_cosine239.json","high_cosine239.json","low_wave239.json","high_wave239.json",
       "levels240.json","wave239.py","match240.py","inspect240.py","forecast240.py",
       "companion240.json","bound236.json","bound235.json","pilot238.py","pairs239.py",PLAN)


def run(write):
    ctx.threads,ctx.prec = 1,192
    lock("MIX_PLAN240.md")
    old = raw()
    refs = load("low_cosine239.json")["rows"]+load("high_cosine239.json")["rows"]
    channels = sites(OPTIONS,MENU[2:])
    extra = []
    for j,r in enumerate(refs):
        extra.extend(sample(r["seed"],j%8,channels))
        print(j,r["seed"],flush=True)
    more = [u+v for u,v in zip(old,extra,strict=True)]
    slack = validate(columns(more,MENU,False),references(refs))
    need(all(len(v)==24 for v in more),"Extended layout")
    pool = more+load("gas240.json")["lifts"]
    records,info = {},{}
    for arm in ("single","wide"):
        r = grade("mix",pool,digest(lock(PLAN)),arm,False)
        r['ambiguous'] = {str(i):v for i,v in r['ambiguous'].items()}
        records[arm] = r
        info[arm] = check("mix",pool,r,None)
    save("extend240.json",compact(dict(inputs=pins(*SRC),extra=extra,slack=slack,
                                        records=records,info=info)),write)


if __name__=="__main__":
    run(mode())
