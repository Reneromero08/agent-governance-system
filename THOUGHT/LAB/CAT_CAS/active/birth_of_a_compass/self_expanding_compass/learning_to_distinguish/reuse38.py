"""Can a literal checker reuse the observation's primitive calls?

FRAME: calibration
CONSTRUCTION INPUTS: previously bought rows, per-row read-only answers to past additions
VERIFICATION INPUTS: disjoint panels 400 through 431, equal cache rights, independent regrading
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, request an operation when observed replies contradict the old representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite black-box relations and transferable observation programs

This new experiment follows the measured cost deficit. The earlier scores
stand. Choose a verifier traversal on old rows by fewest NEW calls on
verified positives. Do not optimize on graded panels. Every arm uses
shortest-first and the same known-key check. Price an inspected row and
each paid addition at one each. When memoization is active the immutable
oracle enforces identity and commutation and pays only on cache misses.
Include bare checkers with the same benefit in both traversal orders.
Do not count cached responses as new observations. Track them separately.
"""
from collections import Counter
import sys

from sensor import observe, require
from history38 import pool, port, replay, make
from unseen import independent
from allocation38 import WORK, REQUESTS, NAMES
from inherit38 import seal, source, ident
from test38 import MODEL, cold

ARMS = ("direct", "memo", "aligned_memo", "filter", "shared", "aligned_shared")


def ledger(op, use_cache):
    cache = {}
    stats = Counter()

    def call(x,y):
        stats["requests"] += 1
        if not use_cache:
            return op(x,y)
        if x==0 or y==0:
            stats["identity"] += 1
            return x or y
        key = frozenset((x,y))
        if key not in cache:
            cache[key] = op(x,y)
        else:
            stats["reused"] += 1
        return cache[key]

    return call, stats


def literal(row, call, schedule):
    # Unlike the sensor this checker visits actual positional subsets,
    # including distinct subsets giving identical handles. The public
    # promise that the input is balanced is checked outside all policies.
    seq = [x for x in row if x]
    if not seq:
        return False
    reverse, rotate = schedule
    if reverse:
        seq.reverse()
    seq = seq[rotate:]+seq[:rotate]
    family = [0]
    for x in seq[1:]:
        fresh = []
        for y in family:
            z = call(x,y)
            if z==0:
                return False
            fresh.append(z)
        family.extend(fresh)
    return True


def align(reader, code):
    examples = replay(reader)
    bill = []
    for rev in (0,1):
        for rot in (-2,-1,0,1,2):
            probes, verifier, total = 0,0,0
            for row, op, label in examples:
                call, stats = ledger(op,True)
                t = op.calls
                passed = observe(code,row,call)
                probes += op.calls-t
                t = op.calls
                if passed:
                    require(literal(row,call,(rev,rot))==label, "wrong schedule")
                verifier += op.calls-t
                total += stats["requests"]
            bill.append(dict(schedule=[rev,rot], new=verifier, probes=probes, requests=total))
    best = min(bill,key=lambda d:(d["new"],d["requests"],d["schedule"]))
    print("practice", [(b["schedule"],b["new"]) for b in bill], flush=True)
    return best["schedule"],bill


def buy(code, panel, rows, arm, schedule, seed):
    cached = arm not in ("direct","filter")
    use = arm in ("filter","shared","aligned_shared")
    frame = schedule if arm.startswith("aligned") else (0,0)
    known = set()
    stats = Counter()
    events = []
    for j,row in enumerate(rows):
        stats["inspected"] += 1
        key = panel.key(row) if panel.key else sum(map(bool,row))
        if key in known:
            continue
        x, op = port(row, panel.q, seed+j)
        call, counters = ledger(op,cached)
        passed = not use or observe(code,x,call)
        used = op.calls
        stats["probes"] += used
        if passed:
            ok = literal(x,call,frame)
            stats["checked"] += 1
            stats["verifier"] += op.calls-used
            if ok:
                known.add(key)
                events.append([stats["checked"],stats["inspected"]+stats["probes"]+
                               stats["verifier"],key,j])
        stats.update(counters)
    require(stats["requests"]==stats["probes"]+stats["verifier"]+
            stats["reused"]+stats["identity"], "bad account")
    return events, stats


def trial(name,i,reader,code,schedule):
    p = make(name,i)
    rows = sorted(pool(p.offers,p.q,reader),key=lambda x:sum(map(bool,x)))
    actions = {arm: buy(code,p,rows,arm,schedule,i*1000+6740000) for arm in ARMS}
    truth = [independent(name,row) for row in rows]
    output = {}
    for arm,(events,stats) in actions.items():
        require(all(truth[j]==tag for _,_,tag,j in events), "unsafe")
        require({tag for _,_,tag,j in events}==set(truth)-{None}, "missed")
        def score(axis,caps):
            return [p.bill({e[2] for e in events if e[axis]<=cap}) for cap in caps]
        output[arm] = dict(events=ident(events), costs=dict(stats),
                           grades=score(1,WORK), queries=score(0,REQUESTS))
    return dict(index=i, pool=ident(rows), arms=output)


def totals(panels):
    scores = {}
    for arm in ARMS:
        seq = [t["arms"][arm] for t in panels]
        totals = Counter()
        for r in seq:
            totals.update(r["costs"])
        grades = list(map(sum,zip(*(r["grades"] for r in seq),strict=True)))
        diffs = [sum(r["grades"])-sum(t["arms"]["direct"]["grades"])
                 for r,t in zip(seq,panels,strict=True)]
        queries = sum(sum(r["queries"]) for r in seq)
        scores[arm] = dict(grades=grades, total=sum(grades), queries=queries, cost=dict(totals),
             wins=sum(d>0 for d in diffs), ties=diffs.count(0), losses=sum(d<0 for d in diffs))
        print(arm, sum(grades), queries, totals["probes"],totals["verifier"],
              totals["checked"],totals["requests"],flush=True)
    return scores


def score(mode, pair=None):
    reader, code = pair or cold()
    order,bill = align(reader,code)
    rows, results = {}, {}
    for name in NAMES:
        print(name,flush=True)
        rows[name] = [trial(name,i,reader,code,order) for i in range(400,432)]
        results[name] = totals(rows[name])
    print("overall",flush=True)
    results["all"] = totals([r for group in rows.values() for r in group])
    return seal("reuse38.holo", mode, dict(model=MODEL, order=order, practice=bill, cases=rows,
          results=results, sources=source("reuse38.py","allocation38.py","test38.py")))


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]), "record or check")
    score(sys.argv[1])
