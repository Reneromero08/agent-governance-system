"""Re-evaluate all eighteen lengths on the earlier states, with the same family of weight boxes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh bridges212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from hashlib import sha256
import json

from band212 import check,finish,options,pins,require
import band208
from batch210 import alt
import digitbase
from gas_gap208 import NAMES,align,readings
from lengths212 import LEVELS
from menu210 import SITES
from span212 import MODES,extra,restore
from witness210 import cases

SRC = ("bridges212.py","band208.py","band210.py","batch210.py","gas_gap208.py","gas_boxes208.py",
       "support210.py","score198.py","witness210.py","span212.py","lengths212.py","enclose212.py",
       "span.json","enclosures.json","pool.json")
EARLIER = (*("t208_"+k+".json" for k in NAMES),
           *("t210_"+alt(k+".json") for k in (*NAMES,"retry","gas_gap","decisions")))


def old():
    d = {k:band208.check(k+".json") for k in NAMES}
    packets = d["eleven"]["packets"]
    forms = align(d["catalogue"]["forms"],packets,11)
    tables = [{v["index"]:v for v in d[k]["rows"]} for k in ("base","high","next")]
    refs = {v["index"]:v for v in d["direct"]["forms"]}
    for j,(f,p,a,b,c) in enumerate(zip(forms,packets,d["extension"]["rows"],d["four"]["rows"],
                                       d["fifth"]["rows"],strict=True)):
        i = f["index"]
        boxes,center,prefix,more = readings(f,a,b,c,*(t[i] for t in tables),p)
        yield 208,i,j,(None,refs[i]["ratios"],boxes["expanded"],center,prefix,more)
    for j,(item,*case) in enumerate(cases()):
        require(item["packet"]==j and item["valid"]==(item["index"]!=17),"Earlier quarantine")
        if item["valid"]:
            yield 210,item["index"],j,case


def bounds(series,mode):
    # Each bit is a length for which this site does NOT exclude the product.
    def masks(key):
        return [sum(1<<k for k,n in enumerate(LEVELS)
                    if Q(series[str(n)]["cells"][j][mode][key])<1) for j in SITES]
    possible,known = masks("lower"),masks("upper")
    require(all((a&b)==b for a,b in zip(possible,known,strict=True)),"Mismatched interval")
    return dict(possible=possible,known=known,
                unresolved=sum((a^b).bit_count() for a,b in zip(possible,known,strict=True)))


def one(key,j,series):
    encoded = json.dumps(series,sort_keys=True,separators=(",",":"),allow_nan=False).encode("ascii")
    return dict(key=key,packet=j,sha256=sha256(encoded).hexdigest(),
                **{k:bounds(series,k) for k in MODES})


def run(write):
    src = dict(pins(*SRC),**digitbase.pins(*EARLIER))
    pool = check("pool.json")
    require(pool["excluded"]==[[210,17]],"Quarantine drift")
    rows = []
    for b,i,j,case in old():
        rows.append(one([b,i],j,{str(n):extra(case,n) for n in LEVELS}))
        if len(rows)%10==0:
            print("Previous states",len(rows),flush=True)
    for v in restore()["rows"]:
        require(v["reference_ok"],"New quarantine")
        rows.append(one([212,v["index"]],v["packet"],v["series"]))
    require([r["key"] for r in rows]==[r["key"] for r in pool["rows"]],"Changed population")
    for k in MODES:
        print(k,"unresolved",sum(r[k]["unresolved"] for r in rows))
        print("no all-length site",[r["key"] for r in rows if min(r[k]["known"])])
    finish("bridges.json",src,write,rows=rows,excluded=pool["excluded"],levels=LEVELS,
           scope="Retrospective equal-length comparison over the 99 usable states. Each hash binds all trial "
           "vectors, target choices, projections and bounds for one state. Recompute with --check.")


if __name__ == "__main__":
    run(options(__doc__).write)
