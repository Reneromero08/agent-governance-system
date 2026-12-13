"""Separate the supplied-location ranking, acceptance and full range of the weight at 41.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh local222.py local --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q

from band222 import LOW, WIDTH, prior, require, options, route, SEALED
from score198 import align
from sealed222 import DECISIONS
import gauge220 as gauge
import range220 as projection
from normal220 import read
from prove210 import le

SRC = ("local222.py","sealed222.py","range220.py","prove210.py","BoundedFit.lean","FreeAxis.lean",
       "catalogue.json","eleven.json",*(n for n in gauge.SRC if not n.endswith(".json")))


def compare(g,e,clauses):
    probes = g["probes"][:3]
    cuts = {}
    for key,n in (("37",1),("37+41",2)):
        cuts[key] = [read(p["controls"],p["results"][key],n) for p in probes]
    a,b = cuts.values()
    require(all(x>=y for x,y in zip(a,b,strict=True)),"Nested budgets")
    def order(v):
        d = min(v[1:])
        return "win" if v[0]<d else "tie" if v[0]==d else "loss"
    for v in (a,b):
        for z in v:
            clauses.append(le(z,e,True) if z<e else le(e,z))
        t = min(v[1:])
        clauses.append(le(v[0],t,True) if v[0]<t else le(t,v[0],t<v[0]))
    return dict(packet=g["packet"],index=g["index"],rank=[order(a),order(b)],
                change=[x>=e>y for x,y in zip(a,b,strict=True)],
                accepted=[v<e for v in b],scores={k:list(map(str,v)) for k,v in cuts.items()})


def witnesses(g,v,e,clauses):
    r = g["probes"][0]
    a,b = Q(v["lo"]),Q(v["hi"])
    width = b-a
    require(0<=width==Q(v["width"]),"Width")
    if width<=2*projection.ACC:
        clauses.append(le(width,2*projection.ACC))
        return dict(broad=False,full=False)
    x,y = map(Q,r["results"]["37+41"]["weights"])
    def residual(u,h):
        return max(abs(Q(row[0])+Q(row[1])*u+Q(row[2])*h) for row in r["controls"])
    tips = list(zip(map(Q,v["other"]),(a,b),strict=True))
    full = a==-2 and b==2 and all(residual(*t)<e for t in tips)
    mix = Q(1) if full else (width+2*projection.ACC)/(2*width)
    examples = []
    for s,t in tips:
        u,h = x+mix*(s-x),y+mix*(t-y)
        error = residual(u,h)
        require(max(abs(u),abs(h))<=2 and error<e,"Bad strict witness")
        clauses.extend([le(max(abs(u),abs(h)),Q(2)),le(error,e,True)])
        examples.append(dict(x=str(u),y=str(h),error=str(error)))
    gap = Q(examples[1]["y"])-Q(examples[0]["y"])
    require(gap>2*projection.ACC and (gap==4)==full,"Insufficient separation")
    clauses.append(le(2*projection.ACC,gap,True))
    return dict(broad=True,full=full,witnesses=examples)


def run(args):
    prior.committed(*SEALED,*DECISIONS,"catalogue","eleven")
    packets = prior.check("eleven.json")["packets"]
    forms = align(prior.check("catalogue.json")["forms"],packets,11)
    ids = list(range(len(packets)))
    require(len(forms)==len(packets)>0 and WIDTH==LOW+32==254,"Settings")
    if not args.write:
        ids.reverse()
    if args.stage=="gauge":
        src = prior.pins(*SRC)
        rows = [gauge.measure(LOW,i,packets[i],forms[i]) for i in ids]
        if not args.write:
            rows.reverse()
        info = gauge.inventory(rows)
        for k,v in info["arms"].items():
            z = v["absolute"]
            print(k,[t["wins"] for t in z["spacings"]],z["centers_accepted"],
                  z["spacings"][0]["neighbors_accepted"],v["accurate"])
        prior.finish("gauge.json",src,args.write,rows=rows,summary=info,cutoff=str(gauge.THRESHOLD),
                     step=gauge.STEP,scope="Supplied candidate locations on the fresh panel. No blind credit.")
        return
    prior.committed("gauge")
    src = prior.pins(*SRC,"gauge.json")
    d = prior.check("gauge.json")
    e = Q(d["cutoff"])
    require(e==gauge.THRESHOLD,"Cutoff")
    rows,clauses,accepted = [],[],[]
    for i in ids:
        g = d["rows"][i]
        require(g["packet"]==i and g["index"]==forms[i]["index"],"Alignment")
        row = compare(g,e,clauses)
        if row["accepted"][0]:
            rec = projection.study(g,forms[i],e)
            accepted.append(rec)
            v = rec["weights"]["41"]
            row.update(projection=rec,**witnesses(g,v,e,clauses))
            require(not row["full"] or not row["change"][0],"Incorrect ablation")
        rows.append(row)
    if not args.write:
        rows.reverse()
    stats = d["summary"]["arms"]
    n = len(rows)
    wins = {k:v["absolute"]["spacings"][0]["wins"] for k,v in stats.items()}
    info = projection.summary(accepted) if accepted else None
    tests = dict(wins=wins["37+41"]==n,controls=all(wins[k]<wins["37+41"] for k in ("37","37+43")),
                 reject=all(not any(t["accepted"][1:]) for t in rows),
                 median=bool(info and Q(info["stats"]["41"]["width"][1])<2*projection.ACC),
                 missed=any(not r["reference_fits"] for r in accepted))
    info = dict(n=n,wins=wins,ranks=dict(Counter("/".join(t["rank"]) for t in rows)),
                threshold_changes=[sum(t["change"][j] for t in rows) for j in range(3)],
                rejected=[t["packet"] for t in rows if not t["accepted"][0]],
                accepted=info,full=sum(t.get("full",False) for t in rows),broad=sum(t.get("broad",False) for t in rows),
                rescued_broad=sum(t.get("broad",False) and t["rank"]==["loss","win"] for t in rows),tests=tests)
    print({k:v for k,v in info.items() if k!="accepted"})
    prior.finish("local.json",src,args.write,rows=rows,summary=info,clauses=sorted(clauses),
                 scope="Strict decisions and witnesses. Width is computed on the closure only at passing centers. "
                 "A power to rank locations does not imply accuracy of the fitted coefficient.")


if __name__=="__main__":
    with route():
        run(options(__doc__,("gauge","local")))
