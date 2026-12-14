"""Route the archived midpoint tasks without reading any gas answer in the decision.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh preflight224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a representation before seeing any comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: retrospective cost and accuracy on spectral bands 218 through 226
OFF-FRAME: evaluates earlier modular estimates rather than recomputing them
"""
from collections import Counter
from fractions import Fraction as Q

from digitbase import HERE, check, finish, options, pins, require
from gas_preflight import ACC, PRIMES, T, decide, dispatch
from queue216 import merge
from shift212 import P, PROBES

BANDS = (218,220,222,224)
BEFORE = ("sparse","selection","queue","strategy")
SRC = ("gas_preflight.py","preflight224.py","shift212.py","queue216.py","two_heights.py")
PANELS = ("history","transfer")


def plan(b):
    d = {k:check(f"t{b}_{k}.json") for k in BEFORE}
    rows,selection = d["sparse"]["rows"],d["selection"]["rows"]
    for item in (d["queue"],d["strategy"]["arms"]["midpoint"]):
        rows,selection = merge(item,rows,selection)
    def forbidden(*args):
        raise RuntimeError("Unexpected gas purchase")
    actions = {}
    skipped = []
    for i,row in enumerate(rows):
        require(i==row["packet"],"Alignment")
        for p in PROBES:
            def reuse(q,why):
                require(q==p and why=="precision","Unexpected routing")
                if row["abstained"]:
                    return None
                return str(Q(row["fit"]["weights"][P.index(q)]))
            x = dispatch(p,p,forbidden,reuse)
            if x is not None:
                actions[b,i,p] = x
        if row["abstained"]:
            skipped.append([b,i])
    return actions,skipped


def controls():
    def gas(p,cut,site,base,eps):
        require(site==base==25 and eps==T,"Unexpected positive control")
        return "gas"
    def reflect(p,why):
        return why
    choices = []
    for p in PRIMES[:12]:
        oracle = dispatch(p,p,gas,reflect,tail="known",prefix_exact=True)
        short = dispatch(p,p,gas,reflect,tail="unit",prefix_exact=True)
        require(oracle==("gas" if p<=31 else "precision"),"Oracle break")
        require(short==("tail" if p<=31 else "precision"),"Short-prime budget")
        choices.append(dict(prime=p,known=oracle,unit=short))
    require(decide(31,31,tail="known")[1]=="prefix","Exact-prefix requirement")
    require(decide(139,139,15,15)[1]=="no_bound","Invalid absolute convergence")
    # A conditional positive control with genuinely omitted factors.
    require(decide(31,10**7,tail="unit",prefix_exact=True)[0]=="gas","Positive control")
    return choices


def score(panel,pred,skipped):
    saved = check("two_heights_"+panel+".json")["rows"]
    labels = {(r["band"],r["packet"],r["prime"]):r for r in saved}
    require(len(labels)==len(saved) and set(labels)==set(pred),"Missing targets")
    weights = {b:check(f"t{b}_weights.json")["rows"] for b in sorted({k[0] for k in pred})}
    rows = []
    for (b,i,p),x in sorted(pred.items()):
        r = labels[b,i,p]
        values = list(map(Q,weights[b][i]["values"][str(p)]))
        l,h = map(Q,r["accurate"])
        error = max(abs(Q(x)-v) for v in values)
        require((error<=ACC)==(l<=Q(x)<=h),"Accuracy comparison")
        rows.append(dict(band=b,packet=i,prime=p,estimate=x,kind=r["full"]["kind"],error=str(error),
                         ok=error<=ACC,eligible=r["eligible"],valid=r["valid"],
                         accepted_edit=r["submitted"] and r["passed"],
                         inaccurate_edit=r["submitted"] and r["passed"] and not r["last_ok"]))
    def counts(items):
        return dict(n=len(items),correct=sum(r["ok"] for r in items),
                    through157=sum(r["prime"]<=157 for r in items),
                    ok157=sum(r["ok"] and r["prime"]<=157 for r in items),
                    labels=dict(Counter(r["kind"] for r in items)))
    groups = {k:counts([r for r in rows if r["kind"]==k])
              for k in ("wrong_only","both","accurate_only","empty")}
    groups["accepted_edits"] = counts([r for r in rows if r["accepted_edit"]])
    groups["eligible_valid"] = counts([r for r in rows if r["eligible"] and r["valid"]])
    groups["all"] = counts(rows)
    edits = sum(r["inaccurate_edit"] for r in rows)
    print(panel,groups["all"],"wrong-only",groups["wrong_only"],"edits",groups["accepted_edits"],edits)
    return dict(rows=rows,skipped=skipped,gas_requests=0,routed=len(rows)+len(skipped)*len(PROBES),
                inaccurate_edits=edits,groups=groups)


def run(args):
    out = "preflight224.json"
    require(not args.write or not (HERE/out).exists(),"Existing preflight")
    require(len(PROBES)==10 and min(PROBES)==109 and max(PROBES)==163,"Target range")
    controls_record = controls()
    planned = {b:plan(b) for b in (BANDS if args.write else reversed(BANDS))}
    # No grading data are read until the routes and estimates have been fixed.
    src = pins(*SRC,*(f"t{b}_{k}.json" for b in BANDS for k in (*BEFORE,"weights")),
               *("two_heights_"+k+".json" for k in PANELS))
    results = {}
    for name in PANELS:
        bands = BANDS[:-1] if name=="history" else BANDS[-1:]
        pred = {k:x for b in bands for k,x in planned[b][0].items()}
        omissions = [i for b in bands for i in planned[b][1]]
        results[name] = score(name,pred,omissions)
    finish(out,src,args.write,controls=controls_record,**results,
           scope="Retrospective replay. The decision uses p and fixed design only. Reflection reuses "
                 "the old midpoint estimate and can abstain. Accuracy is numerical, no Maass certificate. "
                 "Rows sharing a state are dependent. Gas ratios also have uses outside this one task.")


if __name__=="__main__":
    run(options(__doc__))
