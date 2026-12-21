"""Compile a deterministic recognizer and Boolean reductions from raw collisions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_induction.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, derive a path evaluator and test aggregation from stock collisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one finite primitive, unknown reversible slot, stock lamps
"""
from itertools import product,combinations

OPS = {'all':all,'any':any,'odd':lambda seq:sum(seq)%2==1}
WORDS = tuple(p for k in range(3) for p in product(range(2),repeat=k))


class Rule:
    def __init__(self,transitions,accept,inner=None,outer=None):
        self.transitions = transitions
        self.accept = accept
        self.inner,self.outer = inner,outer

    def vote(self,path,pivot):
        state = 0
        for letter in path:
            state = self.transitions[2*state+int(letter==pivot)]
        return self.accept[state]

    def decide(self,paths,slots):
        return OPS[self.outer](OPS[self.inner](self.vote(p,i) for p in paths)
                               for i in slots)


def observe(port):
    port.buy('b')
    cache = {}
    def respond(word,stock):
        q = stock
        for j in reversed(word):
            q = '+'+(q+'a' if j==0 else 'a'+q)
        for c in 'ab':
            if (c,q) not in cache:
                cache[c,q] = port.read(c,q)
            if cache[c,q]:
                return c
        return None
    observed = [(respond(w,'a'),respond(w,'b')) for w in WORDS]
    return frozenset(i for i,(x,y) in enumerate(observed) if x is not None and x==y)


def maximal(profiles):
    return sorted({s for s in profiles if not any(s<t for t in profiles)},key=sorted)


def fit(profiles):
    assignment = {}
    for s in maximal(profiles):
        letters = [w[0] for j,w in enumerate(WORDS) if j not in s and len(w)==1]
        if len(letters)!=1 or letters[0] in assignment:
            return None
        assignment[letters[0]] = s
    if len(assignment)!=2:
        return None
    matches = []
    for size in (1,2):
        for trans in product(range(size),repeat=2*size):
            for accept in product((False,True),repeat=size):
                rule = Rule(trans,accept)
                if all(rule.vote(w,p)==(i not in bad) for p,bad in assignment.items()
                       for i,w in enumerate(WORDS)):
                    matches.append(rule)
        if matches:
            break
    if len(matches)!=1:
        return None
    groups = []
    for k in range(1,len(WORDS)+1):
        for sub in combinations(range(len(WORDS)),k):
            refuted = any(set(sub)<=s for s in profiles)
            groups.append(([WORDS[i] for i in sub],not refuted))
    fits = []
    for a,b in product(OPS,repeat=2):
        candidate = Rule(matches[0].transitions,matches[0].accept,a,b)
        if all(candidate.decide(paths,assignment)==answer for paths,answer in groups):
            fits.append(candidate)
    return fits[0] if len(fits)==1 else None
