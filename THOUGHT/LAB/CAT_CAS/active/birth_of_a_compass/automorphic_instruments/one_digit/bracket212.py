"""Check adjacent gas products with outward enclosures and guide a cutoff using the wave.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh bracket212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q

from band212 import check, committed, finish, options, pins, require
from gas_boxes208 import SITES, SCALE, enclose, compare
from gas_gap208 import bounds, references, align, numbers, ratios, POINTS
from grade_shift212 import product, TARGETS, PROBES, P, CUTS
from choose188 import blind_map

DATA = ("catalogue","eleven","base","high","next","reach","shift_refs","direct","predictions",
        "shift","shift_grade","results","residual")
SRC = ("bracket212.py","BRACKET212.md","grade_shift212.py","shift212.py","residual212.py","gas_boxes208.py",
       "gas_gap208.py","gas196.py","score198.py","choose188.py",*(k+".json" for k in DATA))
FAMILIES = ("reference","expanded")


def stop(job):
    weights,wave = job
    guide = numbers(wave)
    arcs = {p:product(weights[:P.index(p)+1]) for p in PROBES}
    losses = {p:ratios(v,[guide])["maximum"] for p,v in arcs.items()}
    return dict(points=arcs,wave=losses,choice=min(PROBES,key=losses.__getitem__))


def classify(row):
    if any(r["state"]=="excluded" for r in row):
        return "fail"
    if all(r["state"]=="inside" for r in row):
        return "pass"
    return "open"


def scan(cells,targets):
    out = {}
    for p in PROBES:
        n = P.index(p)+1
        base,*den = enclose(P[:n],cells[:n])
        checks = [compare(base,d,t) for d,t in zip(den,targets,strict=True)]
        out[str(p)] = dict(status=classify(checks),sites=checks)
    return out


def check_radii(res,grade):
    fail,disagree,seen = [],[],0
    for i,(row,cases) in enumerate(zip(res["rows"],grade["rows"],strict=True)):
        for k,entry in row.items():
            for p,claim in entry["calls"].items():
                seen += 1
                measure = cases["fits"][k]["scores"][p]
                if claim["certified"] and "standard" not in measure["within"]:
                    fail.append([i,k,p])
                cap = claim["upper"]
                if cap is not None and max(measure["errors"])>cap:
                    disagree.append(dict(packet=i,arm=k,prime=int(p),radius=cap,errors=measure["errors"],
                                         inside=[v<=cap for v in measure["errors"]]))
    require(seen==res["total"],"Lost radius")
    return dict(false_success=fail,disagree=disagree,all_outside=sum(not any(r["inside"]) for r in disagree))


def rows_for(data,stopped):
    require(data["shift_grade"]["valid"] and not data["residual"]["noncontracting"],"Invalid comparison")
    forms = align(data["catalogue"]["forms"],data["eleven"]["packets"],11)
    grids = {k:{r["index"]:r for r in data[k]["forms" if k=="direct" else "rows"]}
             for k in ("base","high","next","direct")}
    rows = []
    for i,(f,job) in enumerate(zip(forms,stopped,strict=True)):
        idx = f["index"]
        grade = data["shift_grade"]["rows"][i]
        base = data["results"]["gas"]["rows"][i]
        require(grade["index"]==idx==base["index"] and i==grade["packet"],"Ordering")
        actual = {p:references(p,f,*(grids[k][idx] for k in ("base","high","next"))) for p in P if p<=107}
        for stage in ("reach","shift_refs"):
            v = data[stage]["rows"][i]
            require(v["index"]==idx and v["packet"]==i and not v["reference"]["faults"],"Reference")
            actual.update({int(p):x for p,x in v["reference"]["values"].items()})
        require(set(actual)==set(TARGETS),"Lost reference weight")
        w = data["shift"]["rows"][i]["answers"]["108"]["weights"]
        raw = grids["direct"][idx]["ratios"]
        truths = list(map(numbers,raw))
        require(len(truths)==2,"Direct meshes")
        targets = [[bounds(v,Q(1,10**7)) for v in zip(a,b,strict=True)] for a,b in zip(*raw,strict=True)]
        cells = {k:[bounds(actual[p]+([w[j]] if k=="expanded" else []),Q(1,2*10**6))
                    for j,p in enumerate(TARGETS)] for k in FAMILIES}
        require(all(a<=x<=y<=b for (x,y),(a,b) in zip(*cells.values(),strict=True)),"Inclusion")
        scores = {str(p):ratios(job["points"][p],truths) for p in PROBES}
        require(all(scores[str(p)]==grade["gas"]["108"][str(p)] for p in CUTS),"Product drift")
        wave = data["predictions"]["rows"]["fixed"][i]["ratios"]
        require(ratios(wave,truths)["by_mesh"]==base["wave"],"Wave drift")
        families = {k:scan(v,targets) for k,v in cells.items()}
        for p in PROBES:
            ref,wide = [families[k][str(p)]["status"] for k in FAMILIES]
            require(wide=="open" or ref==wide,"Inconsistent nesting")
            ok = scores[str(p)]["maximum"]<1e-5
            require(wide=="open" or ok==(wide=="pass"),"Point disagrees with enclosure")
        rows.append(dict(index=idx,packet=i,cells=cells,targets=targets,intervals=families,
                         choice=job["choice"],wave=job["wave"],scores=scores))
    return rows


def steps(rows,k):
    def state(i,p):
        return rows[i]["intervals"][k][str(p)]["status"]
    counts = {str(p):dict(Counter(state(i,p) for i in range(len(rows)))) for p in PROBES}
    up,down = [],[]
    for p,q in zip(PROBES,PROBES[1:]):
        for i in range(len(rows)):
            a,b = state(i,p),state(i,q)
            if (a,b)==("pass","fail"):
                down.append([i,p,q])
            if (a,b)==("fail","pass"):
                up.append([i,p,q])
    return dict(counts=counts,losses=down,gains=up)


def stopping(rows):
    def ok(row,p):
        return row["scores"][str(p)]["maximum"]<1e-5
    fixed = {str(p):sum(ok(r,p) for r in rows) for p in PROBES}
    missed = [r["packet"] for r in rows if not ok(r,r["choice"])]
    rescued = [r["packet"] for r in rows if any(ok(r,p) for p in PROBES) and r["packet"] in missed]
    wins = len(rows)-len(missed)
    return dict(fixed=fixed,last=fixed[str(PROBES[-1])],best=max(fixed.values()),passed=wins,missed=missed,
                oracle=wins+len(rescued),lost_to_oracle=rescued,beats_fixed=wins>max(fixed.values()))


def run(args):
    committed("shift_grade","residual","predictions","direct")
    src = pins(*SRC)
    require(tuple(complex(a/2,b) for a,b in SITES)==tuple(POINTS),"Different readings")
    data = {k:check(k+".json") for k in ("shift","predictions")}
    jobs = [(z["answers"]["108"]["weights"],wave["ratios"]) for z,wave in
            zip(data["shift"]["rows"],data["predictions"]["rows"]["fixed"],strict=True)]
    args.workers = 1
    chosen = blind_map(stop,jobs,args)
    data.update({k:check(k+".json") for k in DATA if k not in data})
    rows = rows_for(data,chosen)
    scans = {k:steps(rows,k) for k in FAMILIES}
    radii = check_radii(data["residual"],data["shift_grade"])
    rule = stopping(rows)
    for k,v in scans.items():
        print(k,v["counts"],"losses",len(v["losses"]),"gains",len(v["gains"]))
    print("Guide",rule)
    print("Radii",len(radii["disagree"]),radii["all_outside"])
    finish("bracket.json",src,args.write,rows=rows,summary=scans,stop=rule,radii=radii,sites=SITES,scale=SCALE,
           scope="Retrospective on the same states. The interval conclusions are conditional on the input boxes. "
                 "The wave-guided rule is evaluated on already known targets.")


if __name__=="__main__":
    run(options(__doc__))
