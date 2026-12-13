"""Replay aggregate meters, verify inferred equivalence classes and test all later actions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize probes that distinguish response costs invisible to every affine request
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software planners with a hidden change of origin and an aggregate purchase counter
"""
from collections import Counter
from random import Random

from probe_memory import TREES,MOVES,ROOT,cli,digest,load,reopen,save
from learn_probes import check,ident,plan,previous
from price_oracle import Meter
from live_probe_reader import run,release
from realize_probe import deploy
from check_share import history
from growth import ancestor


def observe(value,loan):
    check(0<=value<1<<64,"Unsupported meter value")
    old = digest(loan.to_bytes(8,"little"))
    register = 0
    for i in range(2):
        register ^= loan
        loan ^= value
        register ^= loan
        if not i:
            reading = register
    check(not register and old==digest(loan.to_bytes(8,"little")),"Register changed")
    return reading,old


def decisions(tables,live,choices):
    for table,choice in zip(tables,choices,strict=True):
        low = min(table)
        if choice is None:
            check(not any(all(table[s^k]==low for s in live)
                          for k in range(len(table)) if table[live[0]^k]==low),"Unnecessary refusal")
        else:
            k,price = choice
            check(0<=k<len(table) and low==price and all(table[s^k]==low for s in live),
                  "Wrong conditional choice")


def traverse(name,graph,bound,meter,weight,tables):
    n = meter.n
    current = [None]*n
    seen = set()
    log = []
    tally = Counter(bills=0,terms=0,paid=0,passed=0,solved=0,at_three=0,answers=0)
    depths = Counter()
    nodes = graph["nodes"]
    stack = [(0,list(range(n)),0)]
    available = dict(bound)
    check(len(available)==len(bound),"Repeated commitment")
    rng = Random(name+str(n))
    while stack:
        i,live,depth = stack.pop()
        check(i not in seen and depth<=meter.r and live,"Invalid node")
        seen.add(i)
        node = nodes[i]
        check(node["live"]==live,"Wrong unresolved family")
        if "request" not in node:
            choices = available.pop(i)
            decisions(tables,live,choices)
            for origin in live:
                current[origin] = choices
            count = len(live)
            resolved = meter.class_for[live[0]]==live
            tally["solved"] += count*resolved
            tally["at_three"] += count*int(resolved and depth<=3)
            tally["passed"] += count*int(resolved and None not in choices)
            tally["answers"] += count*sum(c is not None for c in choices)
            depths[str(depth)] += count
            continue
        q = node["request"]
        check(0<len(q)<=meter.r,"Unsupported probe width")
        prices = meter.price(q)
        groups = {}
        for origin in live:
            price,receipt = observe(prices[origin],rng.getrandbits(64))
            value,rem = divmod(price-meter.reference,weight)
            check(not rem,"Unmodeled price residue")
            log.append([i,price,receipt])
            groups.setdefault(value,[]).append(origin)
            tally.update(bills=1,terms=len(q),paid=price)
        expected = dict(node["children"])
        check(len(expected)==len(node["children"]) and set(groups)==set(expected),"Unpredicted bill")
        for value,part in groups.items():
            stack.append((expected[value],part,depth+1))
    check(len(seen)==len(nodes) and not available and None not in current,"Incomplete traversal")
    check(sum(depths.values())==n and tally["bills"]==sum(int(d)*c for d,c in depths.items()),
          "Billing mismatch")
    return dict(tally,depths=depths,branches=len(nodes),meter=ident(log)),current


def exercise(meter,graph,choices,delta,weight,table,expected):
    # Keep all hidden state in the test harness. The executable
    # reader is given a callable returning only aggregate prices.
    cache = {}
    def vector(request):
        key = tuple(map(tuple,request))
        if key not in cache:
            cache[key] = meter.price(request)
        return cache[key]
    verified = exchanged = 0
    for s in range(meter.n):
        state = run(graph,delta,weight,lambda q:vector(q)[s])
        check(state is not None and s in state["possibilities"],"State lost by reader")
        moves = release(state,choices)
        check(all(a is None or t[a[0]^s]+meter.reference==a[1] for a,t in
                  zip(moves,table,strict=True)),"Unjustified executable action")
        check(moves==[None if c is None else [c[0],meter.reference+c[1]]
                      for c in expected[s]],"Different live execution")
        verified += int(state["possibilities"]==meter.class_for[s] and None not in moves)
        def swap(request):
            return vector([(k,(i+meter.r)%(2*meter.r),(j+meter.r)%(2*meter.r))
                           for k,i,j in request])[s]
        veto = run(graph,delta,weight,swap)
        exchanged += int(veto is None and release(veto,choices) is None)
    check(exchanged==meter.n,"Live reader failed to reject axis exchange")
    return verified


def test(block,offer,weight,pin):
    r = block["rank"]
    check(r==offer["rank"],"Mismatched tasks")
    tree = plan(r,previous()[1])
    meter = Meter(tree)
    n = meter.n
    check(n//len(meter.class_for[0])==block["classes"],"Wrong class count")
    linear = meter.check_affine()
    def accepts(price,first):
        return first-price==block["delta"]
    base = meter.read(0)
    x = meter.price([(0,0,0)])
    y = meter.price([(0,r,r)])
    check(all(accepts(a,b) for a,b in zip(base,x,strict=True)),"Failed calibration")
    rejected = sum(not accepts(a,b) for a,b in zip(base,y,strict=True))
    check(rejected==n,"Unsupported exchange passed")
    calibration = dict(bills=2*n,paid=sum(base)+sum(x),base=meter.reference,
                       parity=x[0],rejected=rejected,exchange=y[0],affine_population=linear)
    tables = [[c-meter.reference for c in meter.read(int(task,16))] for kind,task in offer["tasks"]]
    check(len(tables)==12 and ident(tables)==offer["prices"],"Wrong future prediction")
    check(len({task for kind,task in offer["tasks"]})==12,"Repeated target")
    check(set(offer["choices"])==set(block["graphs"])==
          {"active","one_term","fixed","random","analytic","affine"},"Missing control")
    stats = {}
    selected = None
    for name,graph in block["graphs"].items():
        stats[name],moves = traverse(name,graph,offer["choices"][name],meter,weight,tables)
        check(exercise(meter,graph,offer["choices"][name],block["delta"],weight,tables,moves)
              ==stats[name]["passed"],"Live replay failed")
        if name=="active":
            selected = moves
    blind = offer["blind"]
    decisions(tables,[0],blind)
    wrong = [sum(table[s^k]!=v for table,(k,v) in zip(tables,blind,strict=True)) for s in range(n)]
    penalties = sum(sum(table[s^k]-v for table,(k,v) in zip(tables,blind,strict=True))
                    for s in range(n))
    hindsight = dict(exact=n,blind_all=wrong.count(0),blind_wrong=sum(wrong),blind_excess=penalties,
                     future_cost=n*sum(min(table)+meter.reference for table in tables),
                     worst_excess=max(max(table)-min(table) for table in tables))
    success = (stats["active"]["passed"]==n and
               all(5*(n-stats[key]["passed"])>=n for key in ("one_term","affine")))
    print("rank",r,"complete",{k:q["passed"] for k,q in stats.items()},"pass",success,
          "blind",hindsight,flush=True)
    deployment = deploy(meter,offer,selected,pin)
    print("physical",r,deployment["receipts"]["menus"],deployment["paid"],flush=True)
    return dict(rank=r,n=n,classes=block["classes"],calibration=calibration,
                bills_tested=len(meter.memo)*n,arms=stats,upper=hindsight,physical=deployment,
                passed=success,tree=ident(tree),full=tree["total"],planning=tree["compared"])


def evaluate(write,pin):
    choices = load("choices.holo",MOVES,pin)
    probes = load("probes.holo",TREES,choices["probes"])
    body,program = reopen(probes["model"])
    check([b["rank"] for b in probes["blocks"]]==[4,5],"Missing scale")
    scores = [test(block,offer,program[1],pin) for block,offer in
              zip(probes["blocks"],choices["offers"],strict=True)]
    retained = history(dict(ancestor()[0],weights=body["weights"]))
    sources = {k:digest((ROOT/k).read_bytes()) for k in (
        "score_probes.py","live_probe_reader.py","price_oracle.py","realize_probe.py","../learning_when_to_stop/verify_frames.py",
        "../learning_when_to_stop/measure_decisions.py","../distinguishing_continuations/deployment.py")}
    save("scores.json",dict(choices=pin,sources=sources,results=scores,retention=retained,
                            passed=all(row["passed"] for row in scores)),write)


if __name__=="__main__":
    evaluate(*cli(1))
