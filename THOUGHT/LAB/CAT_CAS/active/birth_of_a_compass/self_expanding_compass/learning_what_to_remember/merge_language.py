"""Synthesize a reusable criterion from the receiver's own counterfactual errors.

FRAME: bridge
CONSTRUCTION INPUTS: equality veto from the inherited reader, anonymous event pairs, feasibility bits
VERIFICATION INPUTS: independent literal decoders on withheld multi-event histories
CARRIER: catalytic_tape
REPRO: python -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to preserve an observation for a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded public calibration histories with a one-way memory channel
"""
from itertools import combinations,permutations,product
from collections import Counter
from evidence import check,ident,accepts
from veto import compile_test,signature

WIDTH = 7
ALL = (1<<WIDTH)-1
BLANK = (0,0,0,0)


def features(x,y):
    # Equality, inequality, common true, common false. All columns
    # have the same status in the hypothesis language.
    same = yes = no = 0
    for j,(a,b) in enumerate(zip(x,y,strict=True)):
        if a==b:
            same |= 1<<j
            if a==1:
                yes |= 1<<j
            elif a==0:
                no |= 1<<j
    return (same,ALL^same,yes,no)


def fires(clause,row):
    return clause!=BLANK and all(v&r==v for v,r in zip(clause,row,strict=True))


def clauses(code):
    check(len(code)==12,'Corrupt memory edit')
    return tuple(tuple(code[k:k+4]) for k in (0,4) if any(code[k:k+4]))


def permit(code,left,right):
    rules = clauses(code)
    for a,b in product(left,right):
        row = features(a,b)
        if any(fires(c,row) for c in rules):
            return False
    return True


def legacy(veto,router):
    # Reuse the actual controller's comparability veto and project
    # out the readings, just as in the ranking-only task.
    table = compile_test(veto,router[:3])
    def mask(h):
        value = 0
        for a,on,*_ in h:
            value |= on<<a
        return value
    return lambda x,y:bool((table>>signature(mask(x),mask(y),(1<<16)-1))&1)


def bind(veto):
    # Learn which pair comparisons the inherited test actually uses.
    # Expand this measured truth table into bindings, no names supplied.
    cases = []
    for x,y in product((0,1),repeat=2):
        conflict = not accepts(veto,[0,x],[(0,),(y,)])
        if conflict:
            cases.append((x,y))
    check(len(cases)==1,'Veto needs a richer compiler')
    seeds = set()
    for i,j in permutations(range(WIDTH),2):
        row = [0]*4
        for where,op in zip((i,j),cases[0],strict=True):
            row[op] |= 1<<where
        seeds.add(tuple(row))
    return tuple(sorted(seeds))


def specialize(c):
    used = c[0]|c[1]|c[2]|c[3]
    for i in range(WIDTH):
        if used>>i&1:
            continue
        for j in range(4):
            child = list(c)
            child[j] |= 1<<i
            yield tuple(child)


def complexity(term):
    return sum(x.bit_count() for x in term)


class Search:
    def __init__(self,observations,veto):
        self.seeds = bind(veto)
        self.pairs = {}
        for a,b,v in observations:
            row = features(a,b)
            check(self.pairs.setdefault(row,(a,b,v))[2]==v,'Feature collision')
        self.rows = list(self.pairs)
        self.pool = (1<<len(self.rows))-1
        self.bad = sum(1<<i for i,row in enumerate(self.rows) if self.pairs[row][2])
        self.columns = [[sum(1<<i for i,r in enumerate(self.rows) if r[k]>>j&1)
                         for j in range(WIDTH)] for k in range(4)]
        self.cache = {}

    def support(self,term):
        if term not in self.cache:
            s = self.pool
            for k,word in enumerate(term):
                while word:
                    x = word&-word
                    s &= self.columns[k][x.bit_length()-1]
                    word ^= x
            self.cache[term] = s
        return self.cache[term]

    def union(self,rules):
        result = 0
        for c in rules:
            result |= self.support(c)
        return result

    def error(self,rules):
        predicted = self.union(rules)
        return int(bool(self.bad&~predicted))+2*int(bool(predicted&~self.bad))

    def search(self,old,move,limit=None):
        # Every candidate actually inspected is charged, including
        # those quickly refuted by a single safe calibration pair.
        queue = set(self.seeds if move==0 else old)
        if move==2:
            queue |= set(self.seeds)
        if move==3:
            # Neighbors of inherited formulas, allowed to forget one guard.
            for c in old:
                for j,t in enumerate(c):
                    for bit in range(WIDTH):
                        if (t>>bit)&1:
                            sub = list(c)
                            sub[j] ^= 1<<bit
                            if any(sub):
                                queue.add(tuple(sub))
        seen = set()
        good = {}
        layers = []
        while queue:
            batch = sorted(queue)
            queue = set()
            for term in batch:
                if limit is not None and len(seen)>=limit:
                    return (),len(seen),layers
                seen.add(term)
                hit = self.support(term)
                if not hit&self.bad:
                    continue
                if not hit&~self.bad:
                    other = good.get(hit)
                    if other is None or (complexity(term),term)<(complexity(other),other):
                        good[hit] = term
                else:
                    queue.update(specialize(term))
            queue -= seen
            layers.append([len(batch),len(good)])
            covers = [(t,) for m,t in good.items() if m==self.bad]
            if not covers:
                covers = [tuple(sorted((x,y))) for (a,x),(b,y) in combinations(good.items(),2)
                          if a|b==self.bad]
            if covers:
                best = min(covers,key=lambda r:(sum(map(complexity,r)),r))
                return best,len(seen),layers
        return (),len(seen),layers

    def explain(self,old,prior):
        # Save actual counterexamples and the two equally visible
        # inputs if projected evidence alone cannot separate their labels.
        labels = {}
        faults = Counter()
        witness = {}
        twins = None
        for row,(a,b,bad) in self.pairs.items():
            vetoed = int(not prior([a],[b]))
            if bad!=vetoed:
                name = 'lost_answer' if bad else 'wasted_message'
                faults[name] += 1
                witness.setdefault(name,[a,b,bad])
            # Preserve both original records of the projection collision.
            key = tuple(fires(c,row) for c in old) if old else (vetoed,)
            pair = labels.setdefault(key,{})
            pair.setdefault(bad,[a,b,bad])
            if len(pair)==2 and twins is None:
                twins = [pair[0],pair[1]]
        return dict(faults=dict(faults),witness=witness,twins=twins,relations=len(self.rows))
