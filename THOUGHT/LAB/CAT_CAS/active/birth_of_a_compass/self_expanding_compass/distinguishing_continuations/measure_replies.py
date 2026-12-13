"""Verify deployment partitions, receipts and follow-up decisions after commitments.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use predicted replies to distinguish indistinguishable continuations and anonymous ports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from collections import Counter

from tree_memory import MOVES,PICKS,ROOT,cli,load,reopen,save
from continuation_device import check,digest,ident,seeds,start
from deployment import Panel,observe_trial
from port_reader import future
from measure_width import verify_release
from audit_order import reference
from check_share import history
from growth import ancestor


def transfer(row,possible,pin):
    tasks = future(row["seed"],4)
    check(row["targets"]==[ident(vars(w)) for w in tasks],"Different tasks")
    ballots = [reference(t) for t in tasks]
    reports = [observe_trial(t,pin,True) for t in tasks]
    answers = [r["won"] for r in reports]
    check(sorted(answers)==[[0,1],[1,0]] and all(r["feasible"] for r in reports) and
          row["direct"]==[r["direct"] for r in reports],"Expected exclusive wins")
    table = row["choices"]["release"]
    check(verify_release(ballots,possible)==table,"Conditional action mismatch")
    check(table[0]==table[3]==[-1,-1],"Unjustified release")
    wins = []
    for h in (0,1):
        chosen = table[1<<h]
        check(all(x in (-1,0,1) for x in chosen),"Invalid decision")
        wins.append([int(a>=0 and y[a^h]) for a,y in zip(chosen,answers,strict=True)])
        check(all(a<0 or y[a^h] for a,y in zip(chosen,answers,strict=True)),"Incorrect transfer")
    return dict(wins=wins,success=wins==[[1,1],[1,1]],reports=reports,
                checks=sum(x["queries"] for r in reports for x in r["receipts"] if x))


def authorize(cell,table):
    if cell.bit_count()!=1:
        return table[0]
    return table[1<<((cell.bit_length()-1)%2)]


def finish(panel,cells,transferred):
    combined = resolved = unsupported = 0
    for cell in cells:
        check(cell and not (cell&combined),"Invalid terminal")
        combined |= cell
        choices = authorize(cell,panel.table)
        if cell.bit_count()==1:
            h = (cell.bit_length()-1)&1
            check(choices==panel.table[1<<h],"Incorrect dispatch")
            resolved |= cell
        else:
            unsupported += cell.bit_count()*sum(a>=0 for a in choices)
    check(not unsupported,"Unsupported action")
    check(combined==panel.full,"Missing terminal")
    # Permit downstream actions only from a certified singleton.
    # An ambiguous or empty family dispatches to abstention.
    check(all((resolved>>(2*j)&3) in (0,3) for j in range(panel.n)),"Asymmetric resolution")
    worlds = resolved.bit_count()//2
    return dict(identified=worlds,passed=worlds if transferred else 0,deferred=panel.n-worlds,
                cells=len(cells),largest=max(c.bit_count() for c in cells),
                unsupported=unsupported,mask=hex(resolved))


def adaptive(panel,tree,limit,transferred,pin=None):
    seen = set()
    stack = [(0,panel.full,0)]
    terminal,one = [],[]
    totals = Counter()
    hist = Counter()
    nodes = tree["nodes"]
    lengths = []
    while stack:
        index,live,d = stack.pop()
        check(index not in seen and 0<=index<len(nodes),"Bad pointer")
        seen.add(index)
        nd = nodes[index]
        check(nd["family"]==hex(live) and live,"Family drift")
        count = live.bit_count()
        if d==1 or (d<1 and "act" not in nd):
            one.append(live)
        if d==limit or (d<limit and "act" not in nd):
            terminal.append(live)
            hist[str(d)] += count
        if "act" not in nd:
            check(count==1 and "next" not in nd,"Unsolved family")
            lengths.append(d)
            continue
        cuts = panel.replies(nd["act"])
        if d<limit:
            totals["paid"] += count
            totals["failed"] += (cuts[0]&live).bit_count()
            totals["joint"] += (cuts[3]&live).bit_count()
            totals["exclusive"] += ((cuts[1]|cuts[2])&live).bit_count()
            if pin is not None:
                for j in panel.sample:
                    if live>>(2*j)&3:
                        panel.measure(nd["act"],j,pin)
        for child,part in zip(nd["next"],cuts,strict=True):
            cell = part&live
            check(bool(cell)==(child is not None),"Lost branch")
            if cell:
                check(cell!=live,"No progress")
                stack.append((child,cell,d+1))
    check(len(seen)==len(nodes) and len(lengths)==2*panel.n and
          max(lengths)==tree["maximum"] and sum(lengths)==tree["total"],"Wrong depth")
    check(totals["failed"]+totals["joint"]+totals["exclusive"]==totals["paid"]==
          sum(int(j)*c for j,c in hist.items()),"Mispriced tree")
    return dict(finish(panel,terminal,transferred),one=finish(panel,one,transferred),
                nodes=len(seen),histogram=hist,compared=tree["compared"],
                maximum=tree["maximum"],uncapped=tree["total"],**totals)


def fixed(panel,commands,transferred):
    cells = [panel.full]
    counts = Counter()
    for act in commands:
        cuts = panel.replies(act)
        counts["failed"] += cuts[0].bit_count()
        counts["joint"] += cuts[3].bit_count()
        counts["exclusive"] += (cuts[1]|cuts[2]).bit_count()
        cells = [c&q for c in cells for q in cuts if c&q]
    m = len(commands)
    check(sum(counts.values())==2*m*panel.n,"Wrong fixed cost")
    score = finish(panel,cells,transferred)
    check(2*score["identified"]<=3*m,"Fixed bound failed")
    return dict(score,paid=2*m*panel.n,length=m,**counts)


def score(block,spec,seed,row,possible,pin):
    r,k = block["rank"],block["limit"]
    panel = Panel(spec,r,seed)
    n = panel.n
    check(row["seed"]==seed and row["source"]==spec["source"] and
          spec["veto"]["reason"]=="ambiguous","Broken source")
    outcomes = transfer(row,possible,pin)
    panel.table = row["choices"]["release"]
    ok = outcomes["success"]
    results = {"prior":finish(panel,[panel.full],ok)}
    chosen = block["plans"]
    for arm in ("active","minimax","random"):
        results[arm] = adaptive(panel,chosen[arm],k,ok,pin if arm=="active" else None)
    for arm in ("fixed","fixed_full"):
        results[arm] = fixed(panel,chosen[arm],ok)
    a = results["active"]
    check(a["one"]["identified"]<=1 and not a["one"]["unsupported"],"Invalid single query")
    check(3*(k-1)<n+3<=3*k and results["fixed"]["length"]==k and
          results["fixed_full"]["length"]==(2*n+2)//3,"Wrong budget")
    cap = min(n,3*k//2)
    check(results["fixed"]["identified"]==cap and results["fixed_full"]["identified"]==n,
          "Constructive bound not attained")
    passed = a["passed"]==n and a["maximum"]==k and (r<3 or 5*(n-cap)>=n)
    return dict(seed=seed,rank=r,allowance=k,cap=cap,results=results,passed=passed,
                transfer=outcomes,physical=panel.evidence(),
                same_nodes=chosen["active"]["nodes"]==chosen["minimax"]["nodes"])


def evaluate(write,pin):
    moves = load("actions.holo",MOVES,pin)
    data = load("trees.holo",PICKS,moves["trees"])
    body,program = reopen(data["parent"])
    check(program is not None and start()[1][1]==19 and
          moves["possible"]==[[],[[0,19]],[[1,19]],[[0,19],[1,19]]],"Unexpected prior")
    check([b["rank"] for b in data["blocks"]]==[1,2,3,4] and len(moves["rows"])==16,
          "Missing device")
    records = []
    for block in data["blocks"]:
        for seed,spec in zip(seeds(block["rank"]),block["devices"],strict=True):
            row = moves["rows"][len(records)]
            result = score(block,spec,seed,row,moves["possible"],pin)
            records.append(result)
            print(seed,{a:s["passed"] for a,s in result["results"].items()},
                  result["physical"]["menus"],result["passed"],flush=True)
    retention = history(dict(ancestor()[0],weights=body["weights"]))
    sources = {p:digest((ROOT/p).read_bytes()) for p in (
        "deployment.py","measure_replies.py","../beyond_calibration/reader_bank.py",
        "../value_of_a_trial/measure_value.py","../question_width/measure_width.py",
        "../learning_to_inquire/meter_inquiry.py","../self_challenge/ceiling.py")}
    save("scores.json",dict(actions=pin,records=records,retention=retention,
                            sources=sources,passed=all(r["passed"] for r in records)),write)


if __name__=="__main__":
    evaluate(*cli(1))
