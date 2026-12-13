"""Verify every ambiguity, forecast and conditional action against independent signed-state traversal.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use failed price predictions to extend the reader's diagnostic language under a two-question allowance
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software stopping trees under an aggregate price interface
"""
from edit_memory import (DECISIONS,MEASURE,ROOT,cli,digest,first,ident,load,prior,reopen,save)
from probe_revision import check,construct,model
from fast_tree import regression
from audit_extension import TreeMeter,boolean
from device_check import verify
from score_probes import ancestor,decisions,exercise,history,traverse
from width_audit import proof,predict


def score_development(row):
    r = row["rank"]
    meter = TreeMeter(r)
    def validate(graph):
        unresolved = 0
        seen = set()
        entry = meter.price(graph["first"])
        for branch in graph["groups"]:
            raw = meter.price(branch["program"])
            for value,cell in branch["cells"]:
                for w in cell:
                    check(w not in seen and entry[w]==meter.reference+4*branch["bill"]
                          and raw[w]==meter.reference+4*value,"Incorrect development record")
                    seen.add(w)
                if cell!=meter.class_for[cell[0]]:
                    unresolved += len(cell)
        check(len(seen)==meter.n and unresolved==graph["rank"][0],"Wrong failure count")
        return unresolved
    agent = model(r)
    old = construct(agent,row["previous"])
    check(ident(old)==row["old_tree"],"Different prior")
    missed = validate(old)
    for trial in row["trials"]:
        candidate = construct(agent,trial["id"])
        check(ident(candidate)==trial["fingerprint"] and validate(candidate)==trial["rank"][0],
              "Unverified trial")
    now = validate(row["evidence"])
    witness = row["witness"]
    if witness:
        x,y = witness["origins"]
        query = sum(1<<w for w in witness["test"])
        prices = meter.read(query)
        check(x in witness["family"] and y in witness["family"] and
              any(family==witness["family"] and [b["bill"],v]==witness["bills"]
                  for b in old["groups"] for v,family in b["cells"]) and
              [prices[j]-meter.reference for j in (x,y)]==[4*z for z in witness["differing_counts"]]
              and prices[x]!=prices[y],"Unsupported revision")
    return dict(rank=r,ambiguity=[missed,now],trials=len(row["trials"]),
                reference=meter.reference,tests=meter.n*len(meter.memo),bound=meter.bound)


def counts(meter,graph,limit):
    r = meter.r
    high = terms = symbolic = 0
    programs = set()
    trajectory = []
    for node in graph["nodes"]:
        if "request" not in node:
            continue
        q = node["request"]
        programs.add(tuple(map(tuple,q)))
        trajectory.append((node["live"],hex(boolean(r,q))))
        high += len(node["live"])*sum(len(t)==4 for t in q)
        terms += len(node["live"])*len(q)
        if all(len(t)==2 for t in q):
            for w in node["live"]:
                excess = predict([(2,i,j) for i,j in q],r,w)
                check(meter.reference+excess==meter.price(q)[w],"Wrong quadratic derivative")
                symbolic += 1
    return dict(distinct=len(programs),high=high,literals=terms*2+high,
                symbolic=symbolic,limit=limit,functions=ident(trajectory))


def test(block,offer,weight,pin):
    r = block["rank"]
    check(r==offer["rank"] and weight==4,"Changed scale or weight")
    meter = TreeMeter(r)
    print("Audited",r,len(meter.nodes),meter.bound,flush=True)
    n = meter.n
    check(meter.edge_hash==block["edge_hash"] and n//len(meter.class_for[0])==block["classes"],
          "Different matching or classes")
    base = meter.read(0)
    x = meter.price([(0,0,0)])
    y = meter.price([(0,r,r)])
    check(all(v==meter.reference and a-v==block["delta"] and b-v!=block["delta"]
              for v,a,b in zip(base,x,y,strict=True)),"Calibration or veto failure")
    calibration = dict(bills=2*n,paid=sum(base)+sum(x),base=meter.reference,
                       parity=x[0],exchange=y[0],rejected=n)
    tables = [[c-meter.reference for c in meter.read(int(task,16))] for kind,task in offer["tasks"]]
    check(len(tables)==12 and ident(tables)==offer["prices"],"Wrong price surface")
    check(len({task for kind,task in offer["tasks"]})==12,"Repeated target")
    check(set(offer["choices"])==set(block["graphs"])==
          {"active","first","quadratic","restart","fixed","random","analytic","parent","parent_full"},
          "Missing control")
    stats = {}
    selected = None
    for name,graph in block["graphs"].items():
        choices = offer["choices"][name]
        detail,moves = traverse(name,graph,choices,meter,weight,tables)
        limit = 3 if name=="parent_full" else 2
        check(max(map(int,detail["depths"]))<=limit,"Too many questions")
        detail.update(counts(meter,graph,limit))
        check(exercise(meter,graph,choices,block["delta"],weight,tables,moves)==detail["passed"],
              "Live replay failed")
        if name=="active":
            selected = moves
        stats[name] = detail
        print("Test",r,name,detail["passed"],detail["answers"],detail["distinct"],flush=True)
    blind = offer["blind"]
    decisions(tables,[0],blind)
    wrong = [sum(table[s^k]!=v for table,(k,v) in zip(tables,blind,strict=True)) for s in range(n)]
    penalties = sum(sum(table[s^k]-v for table,(k,v) in zip(tables,blind,strict=True))
                    for s in range(n))
    hindsight = dict(exact=n,blind_all=wrong.count(0),blind_wrong=sum(wrong),blind_excess=penalties,
                     future_cost=n*sum(min(table)+meter.reference for table in tables),
                     worst_excess=max(max(table)-min(table) for table in tables))
    deployment = verify(meter,block,offer,selected,pin) if r==5 else None
    return dict(rank=r,n=n,classes=block["classes"],calibration=calibration,bound=meter.bound,
                bills_tested=len(meter.memo)*n,arms=stats,upper=hindsight,device=deployment,
                passed=stats["active"]["passed"]==n,tree=ident(meter.tree["nodes"]),
                full=meter.tree["total"],planning=meter.tree["compared"],
                agrees=stats["active"]["functions"]==stats["analytic"]["functions"])


def evaluate(write,pin):
    choices = load("choices.holo",DECISIONS,pin)
    probes = load("probes.holo",MEASURE,choices["probes"])
    check(probes["source"]==choices["source"]==digest((ROOT/"bind_extension.py").read_bytes())
          and all(t["observer"]==choices["probes"] for t in choices["offers"]),"Broken seal")
    body,edits = reopen(probes["model"])
    old,_ = first(body["ancestor"])
    check([b["rank"] for b in probes["blocks"]]==[5,6],"Missing scale")
    same = regression()
    bounds = proof()
    development = [score_development(row) for row in (old,body)]
    print("Independent development",development,flush=True)
    scores = [test(block,offer,prior()[1][1],pin) for block,offer in
              zip(probes["blocks"],choices["offers"],strict=True)]
    retained = history(dict(ancestor()[0],weights=body["weights"]))
    sources = {k:digest((ROOT/k).read_bytes()) for k in (
        "score_extension.py","fast_tree.py","audit_extension.py","device_check.py",
        "../discovering_a_cost_probe/score_probes.py","../discovering_a_cost_probe/width_audit.py",
        "../discovering_a_cost_probe/live_probe_reader.py","../discovering_a_cost_probe/price_oracle.py",
        "../learning_when_to_stop/verify_frames.py","../learning_when_to_stop/measure_decisions.py",
        "../distinguishing_continuations/deployment.py","../interacting_requests/pilot_effects.py",
        "../distinguishing_continuations/plan_replies.py","../distinguishing_continuations/local_menus.py")}
    save("scores.json",dict(choices=pin,sources=sources,results=scores,retention=retained,
                            edits=edits,regression=same,bounds=bounds,development=development,
                            passed=all(row["passed"] for row in scores)),write)


if __name__=="__main__":
    evaluate(*cli(1))
