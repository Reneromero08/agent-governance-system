"""Specialize the inherited interpreter to unit directions, with the same tie order.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reuse a learned search on Q57 while carrying all compatible minimum cuts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public unit graphs in software with a supplied interpretation of the wiring
"""
from collections import deque
from random import Random
import sys

from wiring import PARENT,require

sys.path.insert(0,str(PARENT))
from path_rules import PROGRAMS,assess


def greedy(rows,order):
    pick = {}
    used = set()
    for j in order:
        for v in rows[j]:
            if v not in used:
                pick[j] = v
                used.add(v)
                break
    return pick


def truth(code):
    depth,move,(a,op,b) = PROGRAMS[code]
    # Subtract the common original rank. In a one-hot bank,
    # adding v raises rank iff it is absent from the retained set.
    def test(drop,free,own):
        x = (0,-drop,free,-drop+int(free or own))
        return x[a]<x[b] if op=="<" else x[a]==x[b]
    start = (test(0,1,0),test(0,0,0))
    changed = (test(1,1,0),test(1,0,0),test(1,0,1))
    require(start==(True,False) and changed==(True,False,True),
            "Unsupported rank predicate, use original interpreter")
    require(move=="path","Unsupported final-only move")
    return depth


def seek(rows,inverse,choice,depth):
    taken = set(choice.values())
    free = 0
    for target,mask in inverse.items():
        if target not in taken:
            free |= mask
    parents = {}
    visited = 0
    todo = deque([None])
    while todo:
        source = todo.popleft()
        released = choice.get(source)
        candidates = (free | inverse.get(released,0)) & ~visited
        while candidates:
            bit = candidates & -candidates
            candidates ^= bit
            visited |= bit
            j = bit.bit_length()-1
            v = next(t for t in rows[j] if t not in taken or t==released)
            parents[j] = source,v
            if j not in choice:
                before = len(choice)
                length = 0
                while j is not None:
                    prev,choice[j] = parents[j]
                    j = prev
                    length += 1
                require(len(choice)==len(set(choice.values()))==before+1,"Broken exchange")
                return length,[]
            if depth=="closure" or depth=="twice" and source is None:
                todo.append(j)
    return None,sorted(parents)


def run(rows,code):
    depth = truth(code)
    inverse = {}
    for j,row in enumerate(rows):
        for t in row:
            inverse[t] = inverse.get(t,0) | (1<<j)
    slots = greedy(rows,range(len(rows)))
    first = len(slots)
    paths = []
    witness = []
    calls = 0
    while len(slots)<len(inverse):
        calls += 1
        steps,witness = seek(rows,inverse,slots,depth)
        if steps is None:
            break
        paths.append(steps)
    return slots,first,paths,witness,calls


def controls(rows,first,calls,seed):
    order = list(range(len(rows)))
    best = first
    scarce = len(greedy(rows,sorted(order,key=lambda j:len(rows[j]))))
    rng = Random(seed)
    for _ in range(calls):
        rng.shuffle(order)
        best = max(best,len(greedy(rows,order)))
    return scarce,best


def parity(codes):
    cases = [[],[[]],[[0],[0],[1]],[[0,1],[1,2],[2,3],[3,4],[0]]]
    rng = Random(24091)
    for _ in range(160):
        cases.append([rng.sample(range(9),rng.randrange(6)) for _ in range(rng.randrange(14))])
    from wiring import translate
    for edges in ([(0,1,1)]*2,[(0,2,1)]*2+[(2,1,1)]*2,
                  [(i,i+1,1) for i in range(10)]):
        n = 1+max(max(a,b) for a,b,_ in edges)
        cases.append(translate((n,{0:0,1:n-1},edges),[0])[0])
    for rows in cases:
        bank = [[1<<t for t in row] for row in rows]
        for code in codes:
            plain = assess(bank,len({v for row in bank for v in row}),code)
            slots,first,paths,stalled,calls = run(rows,code)
            require([(j,1<<v) for j,v in slots.items()]==plain["one"] and
                    len(plain["initial"])==first and stalled==plain["witness"] and
                    len(plain["trace"])==calls and paths==[
                        sum(dict(x["start"]).get(j)!=t for j,t in x["result"])
                        for x in plain["trace"] if x["result"] is not None],
                    "Compiler diverged")
    return len(cases)*len(codes)
