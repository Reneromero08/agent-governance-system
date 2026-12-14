"""Validate proposals, joint constraints, optimal reallocations and releases using actual signed traversal.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which lost distinctions to follow when individual omissions fail to diagnose a stalled schedule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synchronous software stopping trees with binary depth counters and independently checked observation budgets
"""
from bind_programs import PLANS,offer
from depth_model import ROOT,check,cli,digest,ident,open_record,pack,save
from direct_meter import actual,acquire,bits_needed,exact,observe
from queues import batches,generate,later
from policy_memory import FAMILY,reopen
from required_bits import remove_one,extend
from choose_time import select,refine
from score_probes import ancestor,history

ATTEMPT = "e5658aef85cebfef3bf068b067804bab763ae6b58d90783b3444d8bf209e037f"


def historical(meter,measured,bound):
    # Run the old family-level implementation on the actual
    # contrasts, with no binary elimination shortcuts.
    options = {j:{(d,k):f for z,f,d,k in row.values()} for j,row in enumerate(measured)}
    vector = {(j,d,k):mask for j,row in enumerate(measured) for mask,(_,f,d,k) in row.items()}
    chosen,count = select(options,meter.n)
    groups = [meter.full]
    for job,d,k in chosen:
        groups = refine(groups,options[job][d,k])
    forced = {}
    if any(g.bit_count()>2 for g in groups):
        forced = {x["job"]:x["slots"] for x in remove_one(options,meter.labels) if x["slots"]>1}
    additions,work = extend(chosen,groups,options,forced,bits_needed(meter.n//2),False)
    def program(actions):
        return [[j,vector[j,d,k]] for j,d,k in actions]
    check(bound["one"]==program(chosen) and bound["final"]==program(chosen+additions),
          "Legacy shortcut drift")
    return dict(comparisons=count+work,forced=sorted(forced.items()))


def upper(meter,measurements,suspects):
    # For affine digits, equality of any two full histories
    # depends only on the XOR of their placements. Count the
    # actual all-zero class outside the proposed witness.
    same = meter.full
    check(len(set(suspects))==len(suspects) and set(suspects)<=set(range(len(measurements))),
          "Unknown or repeated job")
    for j,menu in enumerate(measurements):
        if j not in suspects:
            for normalized,raw,d,k in menu.values():
                same &= ~normalized
    return meter.n//same.bit_count()


def proof(meter,access,plan,dp,metrics):
    one,final = metrics["one"],metrics["final"]
    count = upper(meter,access,plan["witness"])
    maximum = count<<len(plan["witness"])
    tight = maximum==1<<one["rank"]
    statuses = []
    if one["rank"]>metrics["initial"]["rank"]:
        statuses.append("order")
    if tight and one["rank"]<dp["total"]:
        statuses.append("capacity")
    if dp["total"]<bits_needed(meter.n//2):
        statuses.append("missing")
    complete = (tight and one["rank"]==dp["strict"] and final["rank"]==dp["total"] and
                final["extra"]==dp["total"]-dp["strict"])
    if not complete:
        statuses.append("unexplained")
    check(plan["available"]==dp["total"] and plan["classification"]==(statuses or ["ready"])
          and complete==plan["valid"],"False explanation")
    return dict(witness=plan["witness"],outside=count,upper=maximum,valid=complete,
                classes=plan["classification"],tested=plan["tests"])


def inspect_family(data):
    r,changed,kind,seed = data["spec"]
    tasks = generate(*data["spec"])
    check(ident(tasks)==data["jobs"],"Different program")
    meter = actual(r,changed)
    access = acquire(meter,data,tasks)
    return meter,access,exact(meter,access)


def check_offers(tables,cells,program):
    answers = offer(tables,cells)
    check(ident(answers)==program["offer"],"Late action change")
    minima = []
    for row in tables:
        low = min(row)
        minima.append((low,[i for i,p in enumerate(row) if p==low]))
    count = 0
    for family,choices in zip(cells,answers,strict=True):
        for row,choice,(low,keys) in zip(tables,choices,minima,strict=True):
            if choice is None:
                check(not any(all(row[s^j^family[0]]==low for s in family) for j in keys),
                      "Missed common optimum")
            else:
                j,price = choice
                check(0<=j<len(row) and price==low and all(row[s^j]==low for s in family),
                      "Unjustified release")
                count += len(family)
    return count


def test(record):
    data = record["data"]
    r,changed,kind,seed = data["spec"]
    meter,access,dp = inspect_family(data)
    baseline = historical(meter,access,record["plans"]["parent"])
    tasks = later(r,seed)
    tables = [meter.prices(f) for f in tasks]
    check(ident(tasks)==record["tasks"] and ident(tables)==record["prices"],
          "Incorrect downstream forecast")
    stats = {}
    for name,plan in record["plans"].items():
        metrics = {}
        for op in ("initial","one","final"):
            if op not in plan:
                continue
            cells,metrics[op] = observe(meter,access,plan[op],op!="final")
            check(ident(cells)==plan[op+"_cells"],"Wrong live family")
            if name=="active":
                check(cells==record["live"][op],"Dropped possibilities")
            if op=="final":
                metrics["answers"] = check_offers(tables,cells,plan)
        if "witness" in plan:
            metrics["proof"] = proof(meter,access,plan,dp,metrics)
        if "one" in metrics:
            check(metrics["one"]["rank"]<=dp["strict"],"Broken strict optimum")
        check(metrics["final"]["rank"]<=dp["total"] and
              metrics["final"]["extra"]>=metrics["final"]["rank"]-dp["strict"],
              "Broken capacity limit")
        metrics["optimal"] = (metrics.get("one",{}).get("rank")==dp["strict"] and
                              metrics["final"]["rank"]==dp["total"] and
                              metrics["final"]["extra"]==dp["total"]-dp["strict"])
        stats[name] = metrics
    print("Verified",r,changed,kind,dp["strict"],dp["total"],
          [k for k,v in stats.items() if v["optimal"]],flush=True)
    return dict(spec=data["spec"],exact=dp,arms=stats,original=baseline,
                cost=sum(t["price"] for t in data["rows"]),jobs=len(access),
                exposure=sum(t["count"] for t in data["rows"]),available=len(tasks)*meter.n)


def development(first,body):
    original = open_record((ROOT/"first_attempt.holo").read_bytes(),ATTEMPT,FAMILY)
    check(original["data"]==first,"File-location correction changed an edit")
    check([tuple(q["spec"]) for q in body["cases"]]==batches(0)+batches(1),
          "Missing development evidence")
    rows = []
    for j,data in enumerate(body["cases"]):
        meter,access,dp = inspect_family(data)
        checks = []
        for stage in (first,body):
            if j>=len(stage["cases"]):
                continue
            check(data==stage["cases"][j],"Previous evidence changed")
            plan = stage["learning"]["results"][j]
            metrics = {k:observe(meter,access,plan[k],k!="final")[1]
                       for k in ("initial","one","final")}
            checks.append(proof(meter,access,plan,dp,metrics))
        rows.append(dict(spec=data["spec"],exact=dp,checks=checks))
    return rows


def score(write,pin):
    plans = open_record((ROOT/"plans.holo").read_bytes(),pin,PLANS)
    check(plans["code"]==digest((ROOT/"bind_programs.py").read_bytes()),"Binder changed")
    body,edits = reopen(1,plans["reader"])
    first,initial = reopen(0,body["ancestor"])
    check(plans["policies"]==[initial[-1],edits[-1]],"Different procedures")
    dev = development(first,body)
    print("Development",len(dev),flush=True)
    check([tuple(z["data"]["spec"]) for z in plans["cases"]]==batches(2),"Transfer drift")
    results = [test(row) for row in plans["cases"]]
    legal = all(q["valid"] for d in dev for q in d["checks"])
    certified = {k:sum(d["arms"][k].get("proof",{}).get("valid",False) for d in results)
                 for k in ("first","active")}
    optimum = {name:sum(d["arms"][name]["optimal"] for d in results)
               for name in results[0]["arms"] if name!="free"}
    transferred = (legal and certified["active"]==len(results)>certified["first"] and
                   optimum["active"]==len(results)>optimum["parent"])
    print("Control",optimum,"certified",certified,"admit",transferred,flush=True)
    retained = history(dict(ancestor()[0],weights=body["weights"]))
    sources = {k:digest((ROOT/k).read_bytes()) for k in (
        "verify_transfer.py","direct_meter.py","../extending_the_probe/audit_extension.py",
        "../interacting_requests/pilot_effects.py","../geometry.py",
        "../distinguishing_continuations/plan_replies.py","../extending_the_probe/fast_tree.py")}
    save("scores.json",pack(dict(plans=pin,edits=edits,sources=sources,
        development=dev,results=results,retention=retained,certified=certified,
        optimal=optimum,accepted=transferred,first_attempt=ATTEMPT))+b"\n",write)


if __name__=="__main__":
    score(*cli(1))
