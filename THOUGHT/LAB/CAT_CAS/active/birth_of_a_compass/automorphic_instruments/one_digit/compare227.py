"""After sealing predictions, open both archived comparisons and grade the frozen intervention.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh compare227.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from decimal import Decimal as D, localcontext
import json
from pathlib import Path
import re
import sys

from peel227 import (ARMS, DESIGN, HERE, LABELS, PACKETS, P, digest, encoded, lock, mode,
                     need, save)

MANIFEST = "../inputs.json"
REF = "references227.json"
PRED = "peel227.json"
E = D("5e-7")
RANGES = ("maass-first-megabyte.txt", "maass-next-15MiB.txt", "maass-final-8MiB.txt")


def sealed():
    data = json.loads(lock(PRED))
    need(data["sources"]=={n:digest(lock(n)) for n in (*DESIGN,*PACKETS)}, "Inputs changed")
    need(data["primes"]==list(P) and set(data["rows"])==set(PACKETS), "Forecasts changed")
    return data["rows"]


def extract(folder):
    sealed()
    manifest = json.loads((HERE/MANIFEST).read_bytes())
    spectra = json.loads(lock("spectra227.json"))
    blocks = [(folder/n).read_bytes() for n in RANGES]
    need(list(map(digest,blocks))==manifest["range_sha256"],"Archive byte ranges")
    lines = {line.split(b":",1)[0].decode():line for line in b"".join(blocks).splitlines()[:-1]}
    references = {}
    for ref in manifest["forms"]:
        index = ref["index"]
        bsv = (folder/ref["archive_file"]).read_bytes()
        line = lines["1.0.1."+str(index)+".1"]
        need(digest(bsv)==ref["archive_sha256"] and digest(line)==ref["release_row_sha256"],
             "Changed archives")
        r = re.match(rb"R=\s*(\d+\.\d{185})",bsv)[1].decode()
        name = PACKETS[spectra.index(r)]
        wave = {int(n):x.decode() for n,x in re.findall(rb"^\s*C\[(\d+)\]=\s*(-?\d+\.\d{45})",bsv,re.M)}
        label,level,rd,odd,fricke,values = line.split(b":",5)
        table = json.loads(values,parse_float=D)
        need(level==odd==fricke==b"1" and len(table)==1000 and len(wave)==455
             and abs(D(r)-D(rd.decode()))<=E, "Identity check")
        references[name] = dict(index=index,release=[str(table[p-1]) for p in P],
                                fine=[wave[p] for p in P])
    need(set(references)==set(PACKETS),"Missing comparison")
    data = encoded(dict(archive=digest((HERE/MANIFEST).read_bytes()),rows=references))
    if (HERE/REF).exists():
        need(data==(HERE/REF).read_bytes(),"Reference drift")
    else:
        save(REF,data,True)


def summarize(rows):
    def peak(key):
        return max(abs(d[key]) for d in rows)
    worst = {key:str(peak(key)) for key in ARMS}
    worst_at = {key:max(rows,key=lambda d:abs(d[key]))["p"] for key in ARMS}
    gain = [abs(d["raw"])-abs(d["full"]) for d in rows]
    eps = D("1e-9")
    larger = sum(g>eps for g in gain)
    smaller = sum(g < -eps for g in gain)
    def upper(key):
        return max(abs(d[key]+d["delta"])+E for d in rows)
    def lower(key):
        return max(max(D(0),abs(d[key]+d["delta"])-E) for d in rows)
    a,b = lower("raw"),upper("full")
    robust = sum(abs(d["raw"]+d["delta"])-abs(d["full"]+d["delta"])>2*E for d in rows)
    ratio = peak("raw")/peak("full") if peak("full") else None
    return dict(count=len(rows),peak=worst,at=worst_at,better=larger,worse=smaller,
                tied=len(rows)-larger-smaller,ratio=str(ratio),
                max_subtracted=str(max(abs(d["raw"]-d["full"]) for d in rows)),
                largest_loss=str(max(D(0),-min(gain))),guaranteed_better=robust,
                release_lower=str(a),release_upper=str(b),min_ratio=str(a/b),
                release_misses={k:sum(abs(d[k]+d["delta"])+E>D(".03") for d in rows) for k in ARMS})


def grade(write):
    pred = sealed()
    sources = {f:digest((HERE/f).read_bytes()) for f in (MANIFEST,REF,PRED,"compare227.py")}
    refs = json.loads((HERE/REF).read_bytes())
    need(refs["archive"]==sources[MANIFEST],"Archive manifest")
    compare = {}
    for test in LABELS:
        items = []
        for name in PACKETS:
            truth = refs["rows"][name]
            for j,p in enumerate(P):
                a,b = D(truth["fine"][j]),D(truth["release"][j])
                need(abs(a-b)<=E, "The two reference archives disagree")
                errors = {k:D(pred[name][test][k][j])-a for k in ARMS}
                items.append(dict(p=p,packet=name,delta=a-b,**errors))
        compare[test] = dict(all=summarize(items),upper=summarize([d for d in items if d["p"]>7]),
                             by_prime={str(p):summarize([d for d in items if d["p"]==p]) for p in P})
        print(test,compare[test]["all"]["peak"],compare[test]["by_prime"]["127"]["ratio"])
    clean = compare["clean"]
    main = clean["by_prime"]["127"]
    ok = dict(ten=D(main["min_ratio"])>=10,old=D(main["min_ratio"])>=D("80.6"),
              six=main["guaranteed_better"]>=6,all_pass=clean["all"]["release_misses"]["full"]==0)
    for p in ("79","83"):
        ok["larger_"+p] = (D(compare["prefix"]["by_prime"][p]["max_subtracted"]) >
                           D(clean["by_prime"][p]["max_subtracted"]))
    print(ok)
    save("compare227.json",encoded(dict(inputs=sources,summary=compare,tests=ok)),write)


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--extract":
        extract(Path(sys.argv[2]))
    else:
        with localcontext() as context:
            context.prec = 64
            grade(mode())
