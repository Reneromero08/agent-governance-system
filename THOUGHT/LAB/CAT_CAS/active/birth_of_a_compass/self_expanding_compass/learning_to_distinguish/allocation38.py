"""Score blind observations, then compare certified coverage at two kinds of limit.

FRAME: calibration
CONSTRUCTION INPUTS: the two cold instructions, fixed offer pools and optional composition
VERIFICATION INPUTS: independent graders after querying, disjoint future candidates
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, request an operation when observed replies contradict the old representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite black-box relations and transferable observation programs
"""
from collections import Counter, defaultdict
from random import Random
from sensor import observe, view, require
from history38 import port, make, pool, read, SCORED
from unseen import independent
from inherit38 import ident

REQUESTS = (1, 4, 12)
WORK = (64, 256, 1024)
ARMS = ("interleaved", "interleaved_filter", "shortest", "shortest_filter")
NAMES = ("shift5", "graph", "clock")


def legacy(code):
    records = read("allocation.holo", SCORED)["panels"]
    history = Counter()
    for name, panels in records.items():
        for record in panels:
            for a,b in record["example"]:
                require(view(a)==view(b), "visible difference")
                for j, row in enumerate((a,b)):
                    r, op = port(row, 8 if name=="clock" else 0, 387000+sum(history.values()))
                    ans = observe(code, r, op)
                    require(ans==bool(j)==(independent(name,row) is not None), "legacy mistake")
                history[name] += 1
    return dict(history)


def decide(code, rows, p, arm, seed):
    # query mode and work mode share a prefix. The grader prices
    # completions after the fact. No early partial operation pays out.
    order = list(range(len(rows)))
    if arm.startswith("shortest"):
        order.sort(key=lambda j: sum(map(bool,rows[j])))
    known = set()
    log = []
    spent = Counter()
    events = []
    for j in order:
        row = rows[j]
        spent["inspected"] += 1
        key = p.key(row) if p.key else sum(map(bool,row))
        if key in known:
            continue
        if arm.endswith("_filter"):
            sample, add = port(row,p.q,seed+j)
            decision = observe(code, sample, add)
            spent["sensor"] += add.calls
            if not decision:
                spent["skips"] += 1
                continue
        result, price = p.cert(row)
        spent["certificate"] += price
        log.append([j,result,price])
        if result is not None:
            require(key==result,"class")
            known.add(result)
            cost = sum(spent[k] for k in ("inspected","sensor","certificate"))
            events.append((len(log), cost, result))
    return log, events, spent


def score_panel(code, reader, name, i, counts):
    p = make(name,i)
    rows = pool(p.offers,p.q,reader)
    seed = 4000000+1000*i+1000000*NAMES.index(name)
    actions = {a:decide(code, rows, p, a, seed) for a in ARMS}
    # A distinct run on every row, even those skipped in the live policy.
    tests = []
    for j,row in enumerate(rows):
        x, op = port(row, p.q, seed+j)
        result = observe(code, x, op)
        altered = list(row)+[0,0]
        Random(seed+j+20000000).shuffle(altered)
        alt, other = port(altered, p.q, seed+j+30000000)
        tests.append((result,op.calls,observe(code, alt, other)))
    labels = [independent(name,row) for row in rows]
    own = defaultdict(Counter)
    diag = Counter()
    for row, (got,calls,other), tag in zip(rows, tests, labels, strict=True):
        expected = tag is not None
        diag.update(rows=1, calls=calls, positives=int(expected),
                    false_pos=int(got and not expected), false_neg=int(expected and not got),
                    altered_errors=int(other!=expected))
        for buckets in (counts,own):
            buckets[view(row)][expected] += 1
    diag["conflicts"] = sum(len(c)>1 for c in own.values())
    diag["pair_panel"] = int(diag["conflicts"]>0)
    arms = {}
    for arm,(log,events,cost) in actions.items():
        require(all(labels[j]==ans for j,ans,_ in log), "independent disagreement")
        def grades(axis, limits):
            return [p.bill({event[2] for event in events if event[axis]<=n}) for n in limits]
        arms[arm] = dict(queries=grades(0,REQUESTS), work=grades(1,WORK),
                         checks=len(log), trace=ident(log), totals=dict(cost), events=events)
    return dict(index=i, rows=ident(rows), diag=dict(diag), answers=ident(tests), arms=arms,
                grades=ident([sorted(t) for t in p.truth]))


def totals(panels):
    diag = Counter()
    for p in panels:
        diag.update(p["diag"])
    stats = {}
    for arm in ARMS:
        seq = [p["arms"][arm] for p in panels]
        costs = Counter()
        for a in seq:
            costs.update(a["totals"])
        result = dict(costs=dict(costs), checks=sum(a["checks"] for a in seq))
        for mode in ("queries","work"):
            v = list(map(sum,zip(*(a[mode] for a in seq),strict=True)))
            gaps = [sum(p["arms"][arm][mode])-sum(p["arms"]["shortest"][mode]) for p in panels]
            result[mode] = dict(grades=v, total=sum(v), wins=sum(d>0 for d in gaps),
                                ties=gaps.count(0), losses=sum(d<0 for d in gaps))
        stats[arm] = result
    print(dict(diag),flush=True)
    for k, v in stats.items():
        print(k, v["queries"]["total"],v["work"]["total"],v["checks"], v["costs"],flush=True)
    return dict(diagnosis=dict(diag), arms=stats)


def evaluate(reader,code):
    old = legacy(code)
    print("legacy",old,flush=True)
    records, results = {}, {}
    counts = defaultdict(Counter)
    for name in NAMES:
        print(name,flush=True)
        panels = [score_panel(code,reader,name,i,counts) for i in range(300,332)]
        records[name] = panels
        results[name] = totals(panels)
    print("aggregate",flush=True)
    results["all"] = totals([row for seq in records.values() for row in seq])
    lower = sum(min(c[False],c[True]) for c in counts.values())
    print("anonymous minimum errors",lower,flush=True)
    return dict(legacy=old, panels=records, results=results, anonymous_error_floor=lower)
