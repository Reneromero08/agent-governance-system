"""Let tied screens propose a separating test, then grow five-input kernels.

FRAME: bridge
CONSTRUCTION INPUTS: decoded screens, optional earlier four-input kernel, public XOR
VERIFICATION INPUTS: literal zero-subsum tests, polynomial solver and all dirty starts
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to choose and combine evidence for transferable constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite program synthesis, binary shifts and two held-out laws
"""
from hashlib import sha256
from pathlib import Path
import json
from random import Random

from relations import parts, valid, need, binary, pack_word, basis
from program import decode, screen, propose
from boolean_tables import solve, check_tables

OLD = Path(__file__).resolve().parent.parent/"learning_from_contradictions"
TEN = "89728821ed9608ddd149d7ebcdd8a205b5011fd32cd20840ad76e4bdcbe45acd"


def inherited():
    b = (OLD/"ten.holo").read_bytes()
    need(sha256(b).hexdigest()==TEN,"historical construction")
    rows = json.loads(b)["geometry"]["coordinates"]["search"]["bases"][0]
    return [pack_word(parts(x,4)+(0,),5) for x in rows]


def request(code,m=5):
    # New probe pool, separate from all scored panels. Choose the most
    # balanced observable split among expressions still in contention.
    rules, order = decode(code)
    r = Random(379300+m)
    gs = [binary(r,m,6,m+1) for _ in range(16)]
    streams = [list(propose(g,0,order[-1]//2)) for g in gs]
    pool = [item[0] for group in zip(*streams,strict=True) for item in group]
    original = rules
    changes, predictions = [], 0
    while rules:
        choices = []
        for row in pool:
            votes = [screen(rule,row,0) for rule in rules]
            predictions += len(votes)
            if len(set(votes))>1:
                choices.append((min(votes.count(True),votes.count(False)),row,votes))
        if not choices:
            break
        _,row,votes = max(choices,key=lambda r:r[0])
        ok,cost = valid(row)
        rules = [rule for rule,v in zip(rules,votes) if v==ok]
        changes.append(dict(query=list(row),votes=votes,answer=ok,work=cost,left=rules))
    need(rules, "all explanations falsified")
    return dict(before=original,after=rules,changes=changes,rows=len(pool),predictions=predictions)


def span(bs):
    rows = [0]
    for x in bs:
        rows += [x^y for y in rows]
    need(len(set(rows))==len(rows),"dependent directions")
    return rows


def columns(k,m):
    least = [min(x^(1<<i) for x in k) for i in range(m*m)]
    free = sorted({x for x in least if x.bit_count()==1})
    return [sum(1<<j for j,u in enumerate(free) if x&u) for x in least]


def grow(start,rule,m=5,guard=True):
    # Stream least coset representatives without materializing all 2^(m*m)
    # words. Each accepted direction controls a fresh binary dimension.
    bs = start.copy()
    space = span(bs)
    blocked = sum(1<<(v.bit_length()-1) for v in basis(bs))
    need(len(basis(bs))==len(bs) and all(not valid(parts(w,m))[0] for w in space),
         "invalid initial subspace")
    stages = []
    while True:
        stats = dict(extensions=0,relations=0,predictions=0,checks=0,additions=0,
                     false_alarms=0,accepted=None)
        w = 0
        while True:
            w = ((w|blocked)+1)&~blocked
            if w >= (1 << (m*m)):
                break
            stats["extensions"] += 1
            for x in space:
                stats["relations"] += 1
                row = parts(x^w,m)
                if rule is not None:
                    stats["predictions"] += 1
                    if not screen(rule,row,0):
                        continue
                if not guard:
                    break
                ok,work = valid(row)
                stats["checks"] += 1
                stats["additions"] += work
                if ok:
                    break
                stats["false_alarms"] += 1
            else:
                stats["accepted"] = w
                bs.append(w)
                space += [x^w for x in space]
                blocked |= 1<<(w.bit_length()-1)
                break
        stages.append(stats)
        if stats["accepted"] is None:
            break
    # Even an error in a negative prediction cannot silently authorize a
    # solution. Verify the entire kernel before trying Boolean readouts.
    need(all(not valid(parts(w,m))[0] for w in space), "missed obstruction")
    c = columns(space,m)
    s = m*m-len(bs)
    need(len(basis(c))==s,"wrong dimension")
    return dict(stages=stages, basis=bs, cols=c, width=s,
                totals={key:sum(item[key] for item in stages)
                        for key in stages[0] if key!="accepted"})


def generate(code, recovered):
    query = request(code)
    print("intervention",query,flush=True)
    bs = [pack_word(parts(x,4)+(0,),5) for x in recovered]
    runs = {}
    for name,start,rule in (("revised",bs,query["after"][0]),("first",bs,query["before"][0]),
                            ("direct",bs,None),("empty",[],query["after"][0])):
        result = grow(start,rule)
        print(name,result["width"],result["totals"],flush=True)
        runs[name] = result
    chosen = runs["revised"]
    need(bs==inherited(),"raw reconstruction differs from parent")
    need(chosen["cols"]==runs["direct"]["cols"],"comparison mismatch")
    s,cols = chosen["width"],chosen["cols"]
    solution = solve(cols,5,s,5)
    need(solution is not None, "no degree-five solution")
    checks = check_tables(cols,5,s,solution["polys"])
    print("verified",checks,flush=True)
    empty = runs["empty"]
    control = solve(empty["cols"],5,empty["width"],5)
    empty["truth"] = check_tables(empty["cols"],5,empty["width"],control["polys"])
    return dict(old=TEN,query=query, searches=runs, solution=solution, truth=checks)
