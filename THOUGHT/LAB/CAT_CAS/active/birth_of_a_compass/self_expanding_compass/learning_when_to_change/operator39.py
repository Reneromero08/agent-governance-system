"""Measure, interrupt and recombine the set register inherited from Reader 38.

FRAME: bridge
CONSTRUCTION INPUTS: opaque handles, equality, a blank and one stable commutative port
VERIFICATION INPUTS: paired costs and independent references after the decision
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which changes to a verified observation repay their cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from itertools import product
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/"learning_to_distinguish"
sys.path.insert(1,str(OLD))
from sensor import require, observe
from history38 import port, channel, make, pool

# Nullary copy and one composition over available registers. Operands
# are the moving element, both block totals, anchor and first, last
# occupied handles. A match can compare against either bank with or
# without its empty entry. No target addition or membership test is free.
EXPRESSIONS = [(a,-1) for a in range(6)]+[(a,b) for a in range(6) for b in range(a,6)]
JOINS = list(product(range(len(EXPRESSIONS)),range(2),range(2),range(2)))
# Unmodified literal order, old program, two early-exit scans,
# fixed half splits and cuts that respond to the growing set.
ACTIONS = ("cached","parent","front","back","half","early1","late1","early2",
           "late2","size","size1","size2","half_front","early_front",
           "ceil","ceil_front","both","both_front")
HALF = ACTIONS.index("half")
FEATURES = ("occupied","distinct","largest","duplicates")


class Meter:
    def __init__(self, op, slots):
        self.op = op
        self.slots = slots
        self.asks = self.calls = self.cells = self.tests = self.control = self.peak = 0
        self.cache = {}

    def add(self,x,y):
        self.asks += 1
        if not x or not y:
            return x or y
        key = frozenset((x,y))
        z = self.cache.get(key)
        if z is None:
            self.calls += 1
            z = self.cache[key] = self.op(x,y)
        return z

    def bill(self):
        return (self.slots,self.asks,self.calls,self.cells,self.tests,self.control)


def step(bank,x,work,held=0):
    # Specialize the learned terms. A zero is absorbing. Stop as soon
    # as it is found, before computing the rest of this update.
    fresh = [x]
    work.cells += 1
    for y in bank:
        z = work.add(x,y)
        work.cells += 1
        if z==0:
            return False
        fresh.append(z)
    bank.update(dict.fromkeys(fresh))
    work.peak = max(work.peak,held+len(bank))
    return True


def total(seq,work):
    t = seq[0]
    for x in seq[1:]:
        t = work.add(t,x)
    return t


def join(rule,L,R,l,r,anchor,work):
    expr,rev,empty,polarity = JOINS[rule]
    a,b = EXPRESSIONS[expr]
    source, target = (R,L) if rev else (L,R)
    needed = (a,b)
    regs = [None, total(l,work) if 1 in needed else None,
            total(r,work) if 2 in needed else None, anchor,l[0],r[-1]]
    for x in source:
        regs[0] = x
        z = regs[a] if b<0 else work.add(regs[a],regs[b])
        work.tests += 1
        if z in target or (empty and not z):
            return bool(polarity)
    return not polarity


def lookup(row):
    counts = {}
    for x in row:
        counts[x] = counts.get(x,0)+1
    return len(row),len(counts),max(counts.values(),default=0),len(row)-len(counts)


def choose(tree,seq,work):
    features = None
    node = tree
    while isinstance(node,(tuple,list)):
        j,t,yes,no = node
        if j and features is None:
            features = lookup(seq)
            work.control += len(seq)
        x = features[j] if j else len(seq)
        work.control += 1
        node = yes if x<=t else no
    return node


def solve(code,rule,action,row,op):
    require(tuple(code)==(10,0,7,0,0,1,0),"register specialization requires Reader 38")
    work = Meter(op,len(row))
    active = tuple(x for x in row if x)
    chosen = choose(action, active,work)
    name = ACTIONS[chosen]
    cut = 0

    def finish(ok,site=0):
        # Record where an actual calculation stopped. Codes 1 and 2
        # correspond to the physical front and back blocks, 3 to a
        # join, 4 to a failure without localization, 0 to acceptance.
        return bool(ok), work.bill(), chosen, cut, work.peak, len(work.cache), (0 if ok else site or 4)

    if not active:
        return finish(False)
    require(len(active)>=2,"unbalanced singleton")
    if name=="cached":
        bank = [0]
        for x in active[1:]:
            out = []
            for y in bank:
                z = work.add(x,y)
                work.cells += 1
                if not z:
                    return finish(False)
                out.append(z)
            bank.extend(out)
            work.peak = max(work.peak,len(bank)-1)
        return finish(True)
    if name=="parent":
        trace = []
        ok = observe(code,row,work.add,trace)
        for old,new,_ in trace:
            work.cells += old+1
            work.peak = max(work.peak,new)
        return finish(ok)
    front = name=="front" or name.endswith("_front")
    first, last = (1,2) if front else (2,1)
    anchor = active[0] if front else active[-1]
    seq = active[1:] if front else active[-2::-1]
    m = len(seq)
    if name in ("front","back") or m<2:
        stop = m
    elif name.startswith("size"):
        stop = m
    else:
        offset = {"early1":-1, "late1":1, "early2":-2, "late2":2, "early_front":-1}.get(name,0)
        cut0 = (m+1)//2 if name.startswith(("ceil","both")) else m//2+offset
        stop = min(m-1,max(1,cut0))
    L,R = {},{}
    if name.startswith("both") and m>1:
        cut = stop
        left, right = seq[:cut],seq[cut:][::-1]
        for i,x in enumerate(left):
            if not step(L,x,work,len(R)):
                return finish(False,first)
            if i<len(right) and not step(R,right[i],work,len(L)):
                return finish(False,last)
        return finish(join(rule,L,R,left,right,anchor,work),3)
    for i,x in enumerate(seq,1):
        if not step(L,x,work):
            return finish(False,first)
        if name.startswith("size") and i<m:
            work.control += 1
            if len(L).bit_length()+int(name[4:] or 0)>=m-i:
                stop = i
        if i==stop:
            break
    if stop==m:
        return finish(True)
    cut = stop
    for x in seq[cut:]:
        if not step(R,x,work,len(L)):
            return finish(False,last)
    return finish(join(rule,L,R,seq[:cut],seq[cut:],anchor,work),3)
