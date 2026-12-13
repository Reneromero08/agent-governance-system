"""Check when removing 41 changes a location decision and when it leaves the whole axis free.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh ablation220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from band220 import check, committed, finish, options, pins, require
from digitbase import check as prior
from gauge220 import BANDS
from normal220 import read

SRC = ("ablation220.py","gauge220.py","normal220.py","free220.py","range220.py",
       "range.json","gauge.json","free.json")


def trial(r,g,f,e,ref):
    key = r["band"],r["packet"]
    require(list(key)==f["key"] and key==(g["band"],g["packet"]) and
            r["index"]==g["index"]==ref["index"],"Identity")
    v = r["weights"]["41"]
    lo,hi = Q(v["lo"]),Q(v["hi"])
    probes = g["probes"][:3]
    scores = {k:[read(p["controls"],p["results"][k],j) for p in probes]
              for j,k in enumerate(("37","37+41"),1)}
    a,b = scores.values()
    require(b[0]<e<min(b[1:]) and all(x>=y for x,y in zip(a,b,strict=True)),"Nested errors")
    require(a[0]!=e and (a[0]<e)==(lo<=0<=hi),"Erasing 41")
    require(not f["full"] or a[0]<e,"Free axis cannot require 41")
    require(a[0]!=min(a[1:]),"One-column tie")
    opt = Q(probes[0]["results"]["37+41"]["weights"][1])
    refs = [Q(ref[k][40]) for k in ("first","second")]
    err = max(abs(opt-t) for t in refs)
    require((err<=Q(3,100))==v["returned"],"Precision label")
    return dict(band=key[0],packet=key[1],index=r["index"],r=probes[0]["r"],
                scores={k:list(map(str,v)) for k,v in scores.items()},
                required=a[0]>e,rescued=a[0]>min(a[1:]),full=f["full"],broad=f["broad"],
                inaccurate=not v["returned"],reference_fits=r["reference_fits"],
                interval=[str(lo),str(hi)],chosen=str(opt),reference=list(map(str,refs)),error=str(err))


def run(write):
    committed("range","gauge","free")
    src = pins(*SRC)
    r,g,f = (check(n+".json") for n in ("range","gauge","free"))
    forms = {(b,t["index"]):t for b in BANDS for t in prior(f"t{b}_catalogue.json")["forms"]}
    cases = list(zip(r["rows"],g["rows"],f["rows"],strict=True))
    rows = [trial(a,b,c,Q(g["cutoff"]),forms[(a["band"],a["index"])])
            for a,b,c in (cases if write else reversed(cases))]
    if not write:
        rows.reverse()
    keys = ("required","rescued","full","broad","inaccurate","reference_fits")
    counts = {k:{j:sum(v[j] and v[k] for v in rows) for j in keys} for k in keys}
    mixed = [[v["band"],v["packet"]] for v in rows if v["rescued"] and v["inaccurate"]]
    print("Needed",counts["required"],"ranking",counts["rescued"],"mixed",mixed)
    finish("ablation.json",src,write,rows=rows,counts=counts,mixed=mixed,
           scope="Retrospective. Removing the column fixes 41 at zero within this truncation. "
                 "Both comparisons keep 37 free. A location trial can succeed without accurate weights.")


if __name__=="__main__":
    run(options(__doc__).write)
