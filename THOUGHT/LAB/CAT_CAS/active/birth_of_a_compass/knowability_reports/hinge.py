"""Derive and apply a grammar of exceptions without a preloaded circuit.

FRAME: readout
OFF-FRAME: unknown monotone cells and conditional local repairs
CARRIER: catalytic_tape
REPRO: python3 -B audit_hinge.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving portable obstructions and executable experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from functools import lru_cache


def worlds():
    ans = [0]
    for x in range(1,15):
        ans = [v for u in ans for v in (u,u|1<<x)
               if v>>x&1 or all(not v>>(x^(1<<j))&1 for j in range(4) if x>>j&1)]
    return sorted(u|1<<15 for u in ans)


@lru_cache(None)
def derive(lo,hi):
    # Find joint exceptions. For each covered set remember a construction
    # for every attainable count of the two labels up to four total.
    moves = [(b,s) for b,op in enumerate((hi,lo)) for s in range(1,16)
             if op>>(s^(15*b))&1 == b]
    layer = {(0,0):()}
    rules = []
    for size in range(1,5):
        new = {}
        for (ones,cover),path in layer.items():
            for b,s in moves:
                if s&~cover:
                    new.setdefault((ones+b,s|cover),path+((b,s&~cover),))
        for (ones,cover),path in new.items():
            zeros = size-ones
            if cover==15 and not any(p<=ones and q<=zeros for p,q,_ in rules):
                rules.append((ones,zeros,path))
        layer = new
    return tuple(sorted(rules))


def shape(rules):
    return tuple((p,q) for p,q,_ in rules)


class Planner:
    def __init__(self, tables):
        self.tables = tables
        self.start = (1<<len(tables))-1
        self.columns = {j:sum(1<<i for i,f in enumerate(tables) if f>>j&1)
                        for j in range(1,15)}
        self.groups = {}
        for i,f in enumerate(tables):
            k = shape(derive(f,f))
            self.groups[k] = self.groups.get(k,0) | (1<<i)
        self.cache = {}

    def interval(self,s):
        lo = 1<<15
        hi = 1<<15
        for j,c in self.columns.items():
            if s&c:
                hi |= 1<<j
                if s&~c == 0:
                    lo |= 1<<j
        return lo,hi

    def ready(self,s,mode):
        if s.bit_count()==1:
            return True
        if mode=='identity':
            return False
        lo,hi = self.interval(s)
        k = shape(derive(lo,lo))
        if s&~self.groups[k]:
            return False
        return mode=='language' or k==shape(derive(lo,hi))

    def best(self,s,mode):
        key = s,mode
        if key not in self.cache:
            if self.ready(s,mode):
                result = (0,0,None)
            else:
                prices = []
                for j,c in self.columns.items():
                    yes,no = s&c,s&~c
                    if yes and no:
                        a,b,_ = self.best(yes,mode)
                        u,v,_ = self.best(no,mode)
                        prices.append((1+max(a,u),s.bit_count()+b+v,j))
                result = min(prices)
            self.cache[key] = result
        return self.cache[key]

    def calibrate(self,read,mode):
        log = []
        s = self.start
        while True:
            _,_,j = self.best(s,mode)
            if j is None:
                return s,log
            v = read(j)
            log.append([j,v])
            s &= self.columns[j] if v else ~self.columns[j]
            assert s


def chunks(mask,n):
    if not n:
        return []
    groups = [0]*n
    i = 0
    while mask:
        groups[i%n] |= mask&-mask
        i += 1
        mask &= mask-1
    return groups


class Compiler:
    def __init__(self,rules,rows,n,cost):
        self.rules = rules
        self.cost = cost
        self.domain = (1<<len(rows))-1
        self.cols = [sum(1<<j for j,x in enumerate(rows) if x>>i&1) for i in range(n)]
        self.wires = {}
        self.memo = {}

    def build(self,d,y):
        # Return (wire,0) or (None,obstruction). Failure on a restriction
        # rules out every implementation on the parent.
        key = d,y&d
        if key not in self.memo:
            self.cost['subgoals'] += 1
            self.memo[key] = self._build(*key)
        return self.memo[key]

    def _build(self,d,y):
        for i,x in enumerate(self.cols):
            if not (x^y)&d:
                return i,0
        for p,q,path in self.rules:
            if p>y.bit_count() or q>(d^y).bit_count():
                continue
            pools = [chunks(d^y,q),chunks(y,p)]
            children = [None]*4
            for b,s in path:
                omit = pools[b].pop()
                child,bad = self.build(d^omit,y)
                if bad:
                    return None,bad
                for i in range(4):
                    if s>>i&1:
                        children[i] = child
            assert None not in children
            k = self.wires.setdefault(tuple(children),len(self.cols)+len(self.wires))
            assert len(self.wires)<=1000000
            return k,0
        self.cost['obstructions'] += 1
        return None,d

    def decision(self,y):
        memo = {}
        def attempt(d,budget):
            key = d,budget
            if key in memo:
                return memo[key]
            self.cost['decisions'] += 1
            def solve():
                output,bad = self.build(d,y)
                if not bad:
                    return [output],0
                if not budget:
                    return None,bad
                # A signed cut excludes all questions agreeing with a failed
                # assignment on this set. A failed child must be split either way.
                cuts = [(d,0),(d,d)]
                for _ in range(1000):
                    yes = choose(d,cuts)
                    if yes is None:
                        return None,d
                    self.cost['proposals'] += 1
                    test,objection = self.build(d,yes)
                    if objection:
                        cuts.append((objection,yes&objection))
                        self.cost['test_cuts'] += 1
                        continue
                    branches = []
                    for part in (d^yes,yes):
                        subtree,conflict = attempt(part,budget-1)
                        if conflict:
                            cuts.extend([(conflict,0),(conflict,conflict)])
                            self.cost['goal_cuts'] += 1
                            break
                        branches.append(subtree)
                    else:
                        return [test,*branches],0
                raise AssertionError('partition budget')
            memo[key] = solve()
            return memo[key]
        for i in range(len(self.cols)+1):
            t,bad = attempt(self.domain,i)
            if not bad:
                return i,t
        raise AssertionError('wire queries must suffice for distinct modes')


def choose(d,cuts):
    # Solve a conjunction of forbidden patterns by unit propagation.
    def visit(known,ones):
        while True:
            before = known
            for region,bits in cuts:
                if known&region&(bits^ones):
                    continue
                left = region&~known
                if not left:
                    return None
                if left & (left-1) == 0:
                    known |= left
                    ones |= left&~bits
            if known == before:
                if known == d:
                    return ones
                break
        x = (d^known)&-(d^known)
        for b in (0,x):
            result = visit(known|x,ones|b)
            if result is not None:
                return result
        return None
    return visit(0,0)
