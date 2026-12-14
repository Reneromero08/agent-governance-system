"""Build objects, joins and record statuses from a candidate program.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct the objects of search from failed proposals and keep the whole set of surviving interpretations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary choices on directed records in software under a fixed conservation law
"""
from collections import defaultdict,deque
from itertools import combinations,product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent/"joint_capacity"
sys.path.insert(0,str(PARENT))
from path_rules import PROGRAMS,assess


def check(ok,message):
    if not ok:
        raise ValueError(message)


# Fields 0 and 1, pair 2, pair with occurrence number 3.
# A guard 2 admits all rows. The fifth join atom is row identity.
CLAUSES = [p for k in (1,2) for p in combinations(range(5),k)]
LANGUAGE = list(product(range(4),range(4),range(3),range(3),CLAUSES,range(2)))


def level(index):
    left,right,*_ = LANGUAGE[index]
    return max(1,left,right)


def cost(index):
    a,b,_,_,clauses,_ = LANGUAGE[index]
    sizes = [1,1,2,3]
    return sizes[a]+sizes[b],len(clauses)


def group(table,field,guard,n):
    identities = {}
    result = []
    for i,entry in enumerate(table):
        if guard!=2 and entry[guard] in (0,n-1):
            result.append(None)
            continue
        key = (*entry,entry[:2],i)[field]
        result.append(identities.setdefault(key,len(identities)))
    return result,len(identities)


def represent(g,index):
    n,arcs = g
    a,b,c,d,joins,prefer = LANGUAGE[index]
    left,num = group(arcs,a,c,n)
    right,width = group(arcs,b,d,n)
    matches = [dict() for _ in range(num)]
    self = {}
    for i,(j,t) in enumerate(zip(left,right,strict=True)):
        if j is not None and t is not None:
            self.setdefault(j,{})[t] = True
    for join in joins:
        lookup = defaultdict(list)
        for i,t in enumerate(right):
            if t is not None:
                lookup[i if join==4 else arcs[i][join%2]].append(t)
        for i,j in enumerate(left):
            if j is not None:
                for t in lookup[i if join==4 else arcs[i][join//2]]:
                    matches[j][t] = True
    order = list(range(num))
    if prefer:
        order.sort(key=lambda j:j not in self)
    recode = {j:k for k,j in enumerate(order)}
    jobs = []
    for j in order:
        row = sorted(matches[j])
        if prefer:
            row.sort(key=lambda t:t not in self.get(j,{}))
        jobs.append(tuple(row))
    return tuple(jobs),tuple(recode.get(j) for j in left),tuple(right),width


def symbols(view,assignment):
    rows,left,right,width = view
    occupied = set(assignment.values())
    check(len(occupied)==len(assignment) and all(t in rows[j] for j,t in assignment.items()),
          "Invalid assignment")
    def tag(j,t):
        if t is not None and assignment.get(j)==t:
            return 9
        x = 0 if j is None else 1+int(j in assignment)
        y = 0 if t is None else 1+int(t in occupied)
        return 3*x+y
    return tuple(tag(j,t) for j,t in zip(left,right,strict=True))


def insert(rows,order):
    taken = set()
    out = {}
    for j in order:
        for t in rows[j]:
            if t not in taken:
                taken.add(t)
                out[j] = t
                break
    return out


def search(rows,code,parity=False):
    depth,move,(a,op,b) = PROGRAMS[code]
    # Verify specialization on every possible one-hot rank difference.
    for removed,free,released in [(0,0,0),(0,1,0),(1,0,0),(1,1,0),(1,0,1)]:
        data = 0,-removed,free,-removed+int(free or released)
        flag = data[a]<data[b] if op=="<" else data[a]==data[b]
        check(move=="path" and flag==bool(free or released),"Unsupported instruction")
    inverse = defaultdict(list)
    for j,row in enumerate(rows):
        for t in row:
            inverse[t].append(j)
    picks = insert(rows,range(len(rows)))
    calls = 0
    spans = []
    while len(picks)<len(inverse):
        calls += 1
        used = set(picks.values())
        free = {t for t in inverse if t not in used}
        direct = sorted({j for t in free for j in inverse[t]})
        frontier = deque([None])
        seen = {}
        end = None
        while frontier and end is None:
            src = frontier.popleft()
            released = picks.get(src)
            # After the root all rows with a free option are already visited.
            for j in (direct if src is None else inverse[released]):
                if j in seen:
                    continue
                v = next(t for t in rows[j] if t in free or t==released)
                seen[j] = src,v
                if j not in picks:
                    end = j
                    break
                if depth=="closure" or depth=="twice" and src is None:
                    frontier.append(j)
        if end is None:
            break
        hops = 0
        while end is not None:
            prev,picks[end] = seen[end]
            end = prev
            hops += 1
        spans.append(hops)
    if parity:
        bank = [[1<<t for t in row] for row in rows]
        plain = assess(bank,len(inverse),code)
        check([(j,1<<t) for j,t in picks.items()]==plain["one"] and
              calls==len(plain["trace"]),"Interpreter mismatch")
    return picks,calls,spans
