"""Find fixed collections of sites that disprove weight accuracy on feasible products.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh height_menu.py history --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""

from collections import Counter
from itertools import combinations

from digitbase import HERE, check, finish, options, pins, require

SRC = ("height_menu.py","check_heights.py","two_heights.py")
PAIRS = list(combinations(range(7),2))


def report(rows,blocked):
    live = {(r["band"],r["packet"],r["prime"]) for r in rows}
    defects = {k:v for k,v in blocked.items() if k in live}
    singles = Counter(v[0] for v in defects.values() if len(v)==1)
    forced = sorted(singles)
    sets = []
    for size in range(8):
        options = []
        for subset in combinations(range(7),size):
            hits = sum(bool(set(v).intersection(subset)) for v in defects.values())
            options.append(dict(sites=subset,hits=hits))
        best = max(o["hits"] for o in options)
        sets.append(dict(size=size,best=best,sets=[o["sites"] for o in options if o["hits"]==best]))
    require(sum(len(list(combinations(range(7),k))) for k in range(8))==128,"Mask count")
    pair_hits = [sum(bool(set(v)&set(pair)) for v in defects.values()) for pair in PAIRS]
    rejections = [sum(j in r["rejected"] for r in rows) for j in range(21)]
    require(sum(r["two"]["kind"]=="wrong_only" and r["full"]["kind"]!="empty" for r in rows)==
            pair_hits[PAIRS.index((3,6))],"Fixed-pair disagreement")
    return dict(total=len(live),wrong_only=len(defects),distinct=len({k[:2] for k in defects}),
                singleton=dict(singles),forced=forced,curve=sets,single_count=sum(singles.values()),
                selected=pair_hits[PAIRS.index((3,6))],high=pair_hits[PAIRS.index((5,6))],
                five=sum(bool(set(v)&{2,3,4,5,6}) for v in defects.values()),
                best_rejection=[pair for pair,j in zip(PAIRS,rejections,strict=True) if j==max(rejections)],
                max_rejection=max(rejections),no_fit=sum(r["full"]["kind"]=="empty" for r in rows))


def run(args):
    original,verified = [f"{k}_heights_{args.stage}.json" for k in ("two","check")]
    out = f"height_menu_{args.stage}.json"
    require(not args.write or not (HERE/out).exists(),"Existing output")
    src = pins(*SRC,original,verified)
    data,checks = check(original),check(verified)
    require(checks["sources"][original]==src[original],"Different inputs")
    blocked = {(b,i,p):v for b,i,p,v in checks["blocked"]}
    rows = data["rows"]
    if not args.write:
        rows.reverse()
    require(set(blocked)=={(v["band"],v["packet"],v["prime"]) for v in rows
                           if v["full"]["kind"]=="wrong_only"},"Missing or extra blockers")
    groups = {"all":rows,"eligible_and_valid":[v for v in rows if v["eligible"] and v["valid"]]}
    stats = {k:report(group,blocked) for k,group in groups.items()}
    full = stats["all"]
    print("Blocked",full["wrong_only"],"forced",full["singleton"],
          "maxima",[s["best"] for s in full["curve"]],"pair counts",full["selected"],full["high"])
    finish(out,src,args.write,summary=stats,sites=data["sites"],
           scope="Conditional on all-site feasibility and supplied accuracy windows. "
                 "Retrospective set cover over individual site exclusions. No blind site discovery.")


if __name__=="__main__":
    run(options(__doc__,("history","transfer")))
