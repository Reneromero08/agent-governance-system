"""Compare locked forecasts with modular operator intervals and the separate public table.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh score228.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import json
from decimal import Decimal as D, localcontext
from pathlib import Path
import sys
from joint228 import P, PACKETS
from peel227 import HERE, digest, encoded, lock, mode, need, save
from bias228 import TARGETS, COUNTS

RANGES = ("maass-first-megabyte.txt","maass-next-15MiB.txt","maass-final-8MiB.txt")
FILES = ("joint228.json","bias228.json","hecke228.json","seeds228.json","public228.json")
J = P.index(127)
LIMIT = D(".03")
CLEAN = D(".000014932")


def data(name):
    return json.loads((HERE/name).read_bytes())


def cross():
    # Complete all cross-representation checks before opening public weights.
    for name in FILES[:2]:
        lock(name)
    joint,bias,hecke,seeds = [data(k) for k in FILES[:4]]
    need(joint["primes"]==hecke["primes"]==list(P),"Targets")
    for item,field in ((joint,"sources"),(bias,"inputs"),(hecke,"inputs")):
        need(all(digest((HERE/f).read_bytes())==h for f,h in item[field].items()),"Source drift")
    keys = list(seeds)
    refs = {}
    check = []
    for i,name in enumerate(PACKETS):
        row = hecke["rows"][i]
        t = D(lock("center228_"+str(i)+".txt").decode().strip())
        need(abs(t-D(row["center"]))<D("1.01e-25"),"Spectra disagree")
        eps = D(row["radius"])/hecke["scale"]
        need(eps<D("1e-10"),"Coarse referee")
        v = [D(x)/hecke["scale"] for x in row["values"]]
        refs[name] = (v,eps)
        z = bias["rows"][name]["bias"]
        gaps = [abs(D(str(z[u][1]))-v[J]) for u in ("0","10.0","-10.0")]
        check.append(dict(index=keys[i],r_shift=str(t-D(seeds[keys[i]])),
                          gaps=[str(a) for a in gaps],agree=gaps[0]+eps<CLEAN,
                          disjoint=[b-eps>CLEAN for b in gaps[1:]]))
    return check,refs


def extract(folder):
    checks,refs = cross()
    print("Before public grading",[(d["agree"],d["disjoint"]) for d in checks],flush=True)
    b = [((folder/f).read_bytes()) for f in RANGES]
    need([digest(v) for v in b]==data("../inputs.json")["range_sha256"],"Range hashes")
    lines = {r.split(b":",1)[0].decode():r for r in b"".join(b).splitlines()[:-1]}
    public = {}
    for key,s in data("seeds228.json").items():
        label = "1.0.1."+key+".1"
        line = lines[label]
        _,level,t,odd,fricke,values = line.split(b":",5)
        need(level==odd==fricke==b"1" and D(t.decode())==D(s),"Source label")
        v = json.loads(values,parse_float=D)
        need(len(v)==1000 and v[0]==1,"Source length")
        public[key] = dict(label=label,digest=digest(line),values=[str(v[p-1]) for p in P])
    save("public228.json",encoded(public),not (HERE/"public228.json").exists())


def summary(errors):
    peak = max(errors,key=lambda z:z[2]+z[3])
    return dict(count=len(errors),misses=sum(e+h>LIMIT for _,_,e,h in errors),
                max_lower=str(max(max(D(0),e-h) for _,_,e,h in errors)),
                max_upper=str(peak[2]+peak[3]),at=[peak[0],peak[1]])


def grade(write):
    identities,refs = cross()
    forecasts,extra,ref,seeds,public = [data(f) for f in FILES]
    keys = list(seeds)
    panels = {}
    maxdiff = D(0)
    for i,name in enumerate(PACKETS):
        label = keys[i]
        values,h = refs[name]
        for v,r in zip(values,public[label]["values"],strict=True):
            maxdiff = max(maxdiff,abs(v-D(r))+h)
        for case,arms in forecasts["rows"][name].items():
            for arm,est in arms.items():
                group = panels.setdefault(case,{}).setdefault(arm,[])
                group.extend((label,p,abs(D(x)-v),h) for p,x,v in zip(P,est,values,strict=True))
    need(maxdiff<=D("5e-7"),"Hecke and published comparisons disagree")
    stats = {k:{arm:summary(v) for arm,v in d.items()} for k,d in panels.items()}
    peaks = {}
    for p in TARGETS:
        j = P.index(p)
        targets = [extra["rows"][name]["targets"][str(p)] for name in PACKETS]
        peak = {}
        for key in ("raw","four","every"):
            peak[key] = max(abs(row[key]-float(refs[name][0][j])) for row,name in zip(targets,PACKETS))
        peak["largest_terms"] = {q:max(abs(row["near"][q]) for row in targets)
                                 for q in targets[0]["near"]}
        peaks[p] = peak
    windows = {}
    for k in extra["rows"][PACKETS[0]]["windows"]:
        pairs = [(extra["rows"][name]["windows"][k],float(refs[name][0][J])) for name in PACKETS]
        windows[k] = dict(raw=max(abs(x[0]-v) for x,v in pairs),
                          four=max((abs(x[1]-v) for x,v in pairs if x[1] is not None),default=None),
                          abstain=sum(x[1] is None for x,v in pairs))
    raw,single = (panels["full"][a] for a in ("peel","single"))
    moves = [(e-b,2*h) for (i,p,e,h),(j,q,b,g) in zip(raw,single,strict=True) if (i,p,h)==(j,q,g)]
    need(len(moves)==190,"Pairing")
    a,b = stats["full"]["peel"],stats["full"]["single"]
    ratio = D(a["max_lower"])/D(b["max_upper"])
    claims = dict(below_1e7=D(b["max_upper"])<D("1e-7"),gain_500=ratio>=500,
                  old_peak=D(b["max_upper"])<=D("3.4e-8"),
                  compressed=all(stats[t]["joint"]["misses"]==0 for t in ("short","plus","minus")),
                  clean_agree=all(item["agree"] for item in identities),
                  both_detect=all(all(item["disjoint"]) for item in identities))
    src = {f:digest((HERE/f).read_bytes()) for f in ("score228.py","../inputs.json",*FILES)}
    out = dict(inputs=src,stats=stats,ratio_lower=str(ratio),targets=peaks,windows=windows,claims=claims,
               cross=identities,published_max_difference=str(maxdiff),
               moves=dict(better=sum(a>e for a,e in moves),worse=sum(-a>e for a,e in moves),
                          unresolved=sum(abs(a)<=e for a,e in moves)))
    save("score228.json",encoded(out),write)
    print(claims,"single gain",float(ratio),"peak",b["max_upper"],"paired",out["moves"])
    for k,s in stats.items():
        print(k,[(l,round(float(v["max_upper"]),11),v["misses"]) for l,v in s.items()])


if __name__=="__main__":
    with localcontext() as context:
        context.prec = 90
        if len(sys.argv)==3 and sys.argv[1]=="--extract":
            extract(Path(sys.argv[2]))
        else:
            grade(mode())
