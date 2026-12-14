"""Seal feasible projections and strict endpoint witnesses before opening any comparison wave.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh trials224.py project --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
import json

from band224 import LOW, WIDTH, preflight, prior, scope, version, path, require, options
from choose188 import blind_map
from box220 import solve
from gauge220 import prepare, score, STEP, THRESHOLD as E
from normal220 import read
from third222 import inequalities, vertices, projected, residual
from score198 import align

SRC = ("trials224.py","gauge220.py","box220.py","normal220.py","rank220.py","third222.py",
       "score198.py","observer222.py","cutoff222.py","range220.py","choose188.py",
       "../prime_observer.py","../node_guard/window.py","shift212.py","WINDOW222.md","THIRD222.md")


def supply(args):
    prior.committed(*version.SEALED,"synthesis","catalogue")
    src = prior.pins(*SRC,"eleven.json","catalogue.json")
    packets = prior.check("eleven.json")["packets"]
    forms = align(prior.check("catalogue.json")["forms"],packets,11)
    prior.finish("supplied.json",src,args.write,locations=[float(f["r"]) for f in forms],
                 scope="Supply only the first-grid trial location after all global predictions are frozen.")


def endpoint(mx,z):
    # Optimize the fixed slice separately. A face of the closure can be
    # supported entirely by equality rows, which fail the strict test.
    fixed = [(a+d*z,b,c) for a,b,c,d in mx]
    cert = solve(fixed,2)
    val = read(fixed,cert,2)
    point = [*map(Q,cert["weights"]),Q(z)]
    require(residual(mx,point)==val,"Endpoint residual")
    return dict(z=z,strict=val<E,point=list(map(str,point)),error=str(val),certificate=cert)


def projection(probes):
    key = "37+41+43"
    scores = [read(q["controls"],q["results"][key],3) for q in probes[:3]]
    mx = [tuple(map(Q,t)) for t in probes[0]["controls"]]
    ends = [endpoint(mx,z) for z in (-2,2)]
    out = dict(accepted=scores[0]<E,reject=min(scores[1:])>=E,scores=list(map(str,scores)),
               endpoints=ends,free=all(r["strict"] for r in ends),weights={})
    if not out["accepted"]:
        require(not any(r["strict"] for r in ends),"Endpoint without center")
        return out
    rows = inequalities(mx,E)
    v = vertices(rows)
    for i,p in ((1,41),(2,43)):
        l,h = projected(rows,i)
        require(l==min(t[i] for t in v) and h==max(t[i] for t in v),"Extrema disagree")
        out["weights"][str(p)] = dict(interval=[str(l),str(h)],width=str(h-l),midpoint=str((h+l)/2),
                                      narrow=h-l<=Q(6,100))
    for rec in ends:
        face = [t for t in v if t[2]==rec["z"]]
        inside = False
        if face:
            avg = [sum(c)/len(c) for c in zip(*face)]
            inside = residual(mx,avg)<E
        require(inside==rec["strict"],"Endpoint disagreement")
    out["vertices"] = len(v)
    return out


def trial(job):
    i,packet,r = job
    spec,receipt = prepare(packet,WIDTH)
    points = [r]+[r+sign*d for d in STEP for sign in (-1,1)]
    probes = [score(spec,t) for t in points]
    return dict(packet=i,band=LOW,receipt=receipt,probes=probes,prediction=projection(probes))


def project(args):
    from observer222 import predict, TRAINED, NAMES
    # Read only the two committed payloads. Do not traverse catalogue ancestry.
    packets = json.loads(prior.frozen(path("eleven.json")))["packets"]
    locations = json.loads(prior.frozen(path("supplied.json")))["locations"]
    require(WIDTH==256 and len(packets)>=10 and len(set(locations))==len(packets),"Bad inventory")
    src = prior.pins(*SRC,"eleven.json","supplied.json")
    jobs = [(i,p,r) for i,(p,r) in enumerate(zip(packets,locations,strict=True))]
    decisions = blind_map(predict,jobs,args)
    rows = blind_map(trial,jobs,args)
    for row,d in zip(rows,decisions,strict=True):
        require(row["packet"]==d["packet"] and row["receipt"]==d["receipt"] and
                d["residual"]==[p["results"]["37+41"]["absolute"] for p in row["probes"][:3]],
                "Independent two-variable trials disagree")
    print("Packets",len(rows),"pair offers",{a:sum(d["arms"][a]["emit"] for d in decisions) for a in NAMES})
    print("Triple forecasts",{k:sum(r["prediction"][k] for r in rows) for k in ("accepted","reject","free")})
    prior.finish("adaptive.json",src,args.write,rows=decisions,trained=str(TRAINED),
                 scope="Pre-comparison local pair predictions. Historical constant frozen without refitting.")
    prior.finish("trials.json",src,args.write,rows=rows,cutoff=str(E),step=STEP,
                 scope="Seven trials each. Strict endpoint feasibility and closed projections at the supplied center.")


if __name__=="__main__":
    args = options(__doc__,("supply","project"))
    require(1<=args.workers<=4,"Worker limit")
    with scope():
        preflight(args.write)
        (supply if args.stage=="supply" else project)(args)
