"""Score sealed requests on every signed world, including the cost of forgetting.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict how changing coordinates alters the cost of a downstream decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software tasks with a supplied change of coordinates and a delayed request
"""
from collections import Counter

from decision_memory import FIRST,LATER,ROOT,check,cli,digest,ident,load,reopen,save
from decision_tasks import seeds
from verify_frames import Truth,bound,coverage,prices,structure
from measure_replies import transfer
from check_share import history
from growth import ancestor


def moves(row,pin,seed):
    check(row["source"]==seed and row["possible"]==[[],[[0,19]],[[1,19]],[[0,19],[1,19]]],
          "Unrecognized task")
    result = transfer(dict(row,seed=seed),row["possible"],pin)
    check(result["success"],"Failed matched test")
    return result


def audit(panel,tree,weights,entry,later,late,next_values,pin):
    task = entry["task"]
    values = panel.labels(task)
    limit = bound(panel,values,weights)
    fallback = limit is None
    check(fallback==(task["kind"]=="and")==bool(entry["witness"]),"Misdiagnosed task")
    totals = {}
    for key,b in entry["options"].items():
        code = panel.transformed(b,task,values)
        price = prices(tree,code)[0]
        totals[key] = price
        if fallback:
            check(not entry["predicted"],"Unsupported forecast")
        else:
            check(entry["predicted"][key]==tree["total"]-price,"Inaccurate prediction")
            check(price>=tree["total"]-limit["maximum"],"Better than exact bound")
    b = entry["options"]["active"]
    if fallback:
        check(b==entry["options"]["original"],"No conservative fallback")
    else:
        check(totals["direct"]==tree["total"]-limit["maximum"],"Incorrect direct bound")
    panel.certify(tree,b,pin)
    first = panel.transformed(b,task,values)
    second = panel.transformed(b,later,next_values)
    verified = coverage(tree,entry["first"],late,first,second)
    check(verified["early"]==totals["active"],"Different stopping time")
    return dict(verified,kind=task["kind"],width=len(task["rows"]),costs=totals,limit=limit,
                forecast_count=len(entry["predicted"]),fallback=fallback,
                unchanged=entry["options"]["active"]==entry["options"]["original"])


def score(tree,weights,row,later,pin):
    seed = row["seed"]
    check(seed==later["seed"] and len(row["tests"])==5,"Layout mismatch")
    panel = Truth(row["spec"],tree["rank"],seed)
    performance = [moves(row["ports"],pin,seed),moves(later["ports"],pin,seed+3000000)]
    next_values = panel.labels(later["task"])
    results = []
    for entry,late in zip(row["tests"],later["answers"],strict=True):
        results.append(audit(panel,tree,weights,entry,later["task"],late,next_values,pin))
        print(seed,results[-1]["kind"],results[-1]["width"],results[-1]["costs"],
              "measured",len(panel.audit),flush=True)
    return dict(seed=seed,rank=tree["rank"],trials=results,transfers=performance,
                transports=len(panel.transports),physical=panel.evidence())


def summary(tree,rows,weights):
    r = tree["rank"]
    totals = []
    for i in range(5):
        group = [row["trials"][i] for row in rows]
        costs = Counter()
        for t in group:
            costs.update(t["costs"])
        sums = {k:sum(t[k] for t in group) for k in
                ("early","resume","restart","ambiguous","forget_errors","forecast_count")}
        check(sums["early"]+sums["resume"]==4*tree["total"],"Cumulative cost")
        totals.append(dict(sums,costs=costs,width=group[0]["width"],kind=group[0]["kind"]))
    signed = 4*2*4**r
    gain = sum(t["costs"]["original"]-t["costs"]["active"] for t in totals[:3])
    check(all(t["costs"]["direct"]==t["costs"]["active"] for t in totals[:4]),"Oracle gap")
    check(totals[3]["early"]==4*tree["total"],"Saturation failed")
    return dict(rank=r,total=tree["total"],weights=weights,signed=signed,totals=totals,
                gain=gain,denominator=3*signed,passed=(r<5 or 10*gain>=3*signed))


def evaluate(write,pin):
    later = load("later.holo",LATER,pin)
    first = load("first.holo",FIRST,later["first"])
    body,program = reopen(first["ancestor"])
    check([b["rank"] for b in first["blocks"]]==[4,5] and len(later["rows"])==8,"Missing group")
    rows = []
    results = []
    targets = []
    for block in first["blocks"]:
        r = block["rank"]
        tree = block["tree"]
        weights = structure(tree)
        print("Checking",r,weights,flush=True)
        for seed,row in zip(seeds(r),block["layouts"],strict=True):
            check(row["seed"]==seed and tree["rank"]==r,"Unexpected frame")
            nxt = later["rows"][len(rows)]
            targets.extend(row["ports"]["targets"]+nxt["ports"]["targets"])
            rows.append(score(tree,weights,row,nxt,pin))
        results.append(summary(tree,rows[-4:],weights))
        print("Saving",results[-1]["gain"],"/",results[-1]["denominator"],flush=True)
    check(len(set(targets))==32,"Overlapping targets")
    retention = history(dict(ancestor()[0],weights=body["weights"]))
    sources = {p:digest((ROOT/p).read_bytes()) for p in ("measure_decisions.py","verify_frames.py",
                "../distinguishing_continuations/measure_replies.py",
                "../distinguishing_continuations/deployment.py")}
    save("scores.json",dict(later=pin,program=program,rows=rows,results=results,
                            retention=retention,sources=sources,passed=all(t["passed"] for t in results)),write)


if __name__=="__main__":
    evaluate(*cli(1))
