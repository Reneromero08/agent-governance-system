"""Cross-check all seven local readings against their sealed forecasts at bandwidth 256.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh local224.py local --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""

from collections import Counter
from fractions import Fraction as Q

from band224 import LOW, WIDTH, prior, require, options, scope, SEALED
from local222 import SRC as BASE, compare, witnesses
from sealed222 import DECISIONS
from score198 import align
import gauge220 as gauge
import range220 as projection

SRC = ("local224.py","trials224.py","trials.json","supplied.json",*BASE)


def run(args):
    prior.committed(*SEALED,*DECISIONS,"supplied","catalogue","eleven")
    packets = prior.check("eleven.json")["packets"]
    forms = align(prior.check("catalogue.json")["forms"],packets,11)
    trials = prior.check("trials.json")
    locations = prior.check("supplied.json")["locations"]
    require(len(locations)==len(forms)==len(packets)==len(trials["rows"])>0 and WIDTH==LOW+32==256,
            "Panel or bandwidth")
    ids = list(range(len(packets)))
    if not args.write:
        ids.reverse()
    if args.stage=="gauge":
        src = prior.pins(*SRC)
        rows = []
        require(trials["step"]==list(gauge.STEP) and Q(trials["cutoff"])==gauge.THRESHOLD,"Local settings")
        for i in ids:
            row = gauge.measure(LOW,i,packets[i],forms[i])
            old = trials["rows"][i]
            require(all(old[k]==row[k] for k in ("packet","band","receipt","probes"))
                    and locations[i]==float(forms[i]["r"]) and len(row["probes"])==7,"Trial drift")
            rows.append(row)
        rows.sort(key=lambda r:r["packet"])
        info = gauge.inventory(rows)
        for k,v in info["arms"].items():
            z = v["absolute"]
            print(k,[t["wins"] for t in z["spacings"]],z["centers_accepted"],
                  z["spacings"][0]["neighbors_accepted"],v["accurate"])
        prior.finish("gauge.json",src,args.write,rows=rows,summary=info,cutoff=str(gauge.THRESHOLD),
                     step=gauge.STEP,scope="Supplied locations. All seven readings compared against frozen trials.")
        return
    prior.committed("gauge")
    src = prior.pins(*SRC,"gauge.json")
    d = prior.check("gauge.json")
    e = Q(d["cutoff"])
    require(e==gauge.THRESHOLD,"Cutoff")
    rows,clauses = [],[]
    for i in ids:
        g = d["rows"][i]
        require(g["packet"]==i and g["index"]==forms[i]["index"],"Alignment")
        row = compare(g,e,clauses)
        if row["accepted"][0]:
            rec = projection.study(g,forms[i],e)
            row.update(projection=rec,**witnesses(g,rec["weights"]["41"],e,clauses))
        rows.append(row)
    rows.sort(key=lambda r:r["packet"])
    accepted = [r["projection"] for r in rows if "projection" in r]
    wins = {k:v["absolute"]["spacings"][0]["wins"] for k,v in d["summary"]["arms"].items()}
    info = dict(n=len(rows),wins=wins,ranks=dict(Counter("/".join(t["rank"]) for t in rows)),
                threshold_changes=[sum(t["change"][j] for t in rows) for j in range(3)],
                rejected=[t["packet"] for t in rows if not t["accepted"][0]],
                accepted=projection.summary(accepted) if accepted else None,
                full=sum(t.get("full",False) for t in rows),broad=sum(t.get("broad",False) for t in rows),
                rescue=sum(t.get("broad",False) and t["rank"]==["loss","win"] for t in rows))
    print({k:v for k,v in info.items() if k!="accepted"})
    prior.finish("local.json",src,args.write,rows=rows,summary=info,clauses=sorted(clauses),
                 scope="Two-variable controls at the original constant. Full denotes freedom of 41. "
                       "Absolute and relative residuals, ranking and recovery are separate questions.")


if __name__=="__main__":
    with scope():
        run(options(__doc__,("gauge","local")))
