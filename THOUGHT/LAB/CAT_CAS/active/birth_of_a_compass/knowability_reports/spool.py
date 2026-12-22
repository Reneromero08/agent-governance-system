"""Recover forced junctions, construct surviving cycles and compile acquired programs.

FRAME: readout
OFF-FRAME: exact reconstruction from anonymous counts of linked events
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_spool.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, construct new sensors from disagreement about possible histories
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software count oracle with a growing observation window
"""
from itertools import product
from spool_design import strategy, linear


def rotate(s):
    return min(s[i:]+s[:i] for i in range(len(s)))


def margins(c):
    return {w:(c.get('0'+w,0), c.get(w+'0',0), c.get('1'+w,0))
            for w in sorted({x[1:] for x in c})}


def table(m, t):
    a,b,d = m
    return (t, a-t, b-t, d-b+t)


class Junctions:
    def __init__(self, counts):
        self.c = counts
        self.keys = sorted(counts)
        self.m = margins(counts)
        self.dom = {w:tuple(range(max(0,b-d),min(a,b)+1))
                    for w,(a,b,d) in self.m.items()}
        self.fixed = {w:t[0] for w,t in self.dom.items() if len(t)==1}
        self.checks = 0

    def chart(self, extra):
        # A hub remembers incidence without committing to a pairing yet.
        fixed = self.fixed | extra
        arcs = {v:[] for v in self.keys}
        for w,m in self.m.items():
            if w in fixed:
                for i,count in enumerate(table(m,fixed[w])):
                    if count:
                        arcs[str(i//2)+w].extend([w+str(i%2)]*count)
            else:
                hub = '*'+w
                arcs[hub] = []
                for bit in '01':
                    if bit+w in arcs:
                        arcs[bit+w].extend([hub]*self.c[bit+w])
                    arcs[hub].extend([w+bit]*self.c.get(w+bit,0))
        return arcs

    def feasible(self, extra):
        self.checks += 1
        arcs = self.chart(extra)
        seen = {self.keys[0]}
        stack = list(seen)
        while stack:
            for v in arcs[stack.pop()]:
                if v not in seen:
                    stack.append(v)
                    seen.add(v)
        return len(seen)==len(arcs)

    def cycle(self, extra):
        arcs = self.chart(extra)
        stack = [self.keys[0]]
        out = []
        while stack:
            adj = arcs[stack[-1]]
            if adj:
                stack.append(adj.pop())
            else:
                out.append(stack.pop())
        assert not any(arcs.values()) and out[-1]==out[0]
        return rotate(''.join(v[0] for v in reversed(out[1:]) if v[0]!='*'))

    def block(self):
        while True:
            free = {}
            start = len(self.fixed)
            for w in self.m:
                if w in self.fixed:
                    continue
                good = [v for v in self.dom[w] if self.feasible({w:v})]
                assert good
                if len(good)==1:
                    self.fixed[w] = good[0]
                else:
                    free[w] = good
            if len(self.fixed)==start:
                break
        if not free:
            return [], []
        block = []
        size = 1
        for w in sorted(free,key=lambda k:(len(free[k]),k)):
            if size*len(free[w])>128:
                break
            block.append(w)
            size *= len(free[w])
        rows = [r for r in product(*(free[w] for w in block))
                if self.feasible(dict(zip(block,r)))]
        assert block and len(rows)>1
        return block,rows

    def spectrum(self):
        assert len(self.m)==len(self.fixed)
        return {str(i//2)+w+str(i%2):v for w,t in self.fixed.items()
                for i,v in enumerate(table(self.m[w],t)) if v}

    def mask(self, block, coef):
        terms = []
        offset = 0
        for w,k in zip(block,coef,strict=True):
            cells = (0,3) if k>=0 else (1,2)
            for i in cells[:abs(k)]:
                terms.append(str(i//2)+w+str(i%2))
                offset += table(self.m[w],0)[i]
        return sorted(terms),offset


def recover(n, meter, mode):
    log = []
    paid = 0

    def ask(terms, rival):
        reading = meter(terms)
        log.append([terms,rival,reading])
        return reading

    ones = ask(['1'],['0'*n,'1'*n] if mode=='live' else [])
    counts = {b:v for b,v in [('0',n-ones),('1',ones)] if v}
    checks = 0
    for width in range(1,n+1):
        state = Junctions(counts)
        if (width==n or len({w[:-1] for w in counts})==len(counts)
                or len({w[1:] for w in counts})==len(counts)):
            return dict(log=log, output=state.cycle({}), stop=width,
                        checks=checks, evaluations=paid)
        first = True
        while True:
            block,rows = state.block()
            if not block:
                break
            agenda = []
            while len(rows)>1:
                if not agenda:
                    agenda, effort = strategy(tuple(rows),mode)
                    paid += effort
                coef = agenda.pop(0)
                terms,constant = state.mask(block,coef)
                y = [linear(coef,r)+constant for r in rows]
                rival = []
                if first and mode=='live':
                    j = next(i for i,v in enumerate(y) if v!=y[0])
                    rival = [state.cycle(dict(zip(block,rows[i]))) for i in (0,j)]
                first = False
                answer = ask(terms,rival)
                rows = [r for r,z in zip(rows,y) if z==answer]
                assert rows
            state.fixed.update(zip(block,rows[0]))
        checks += state.checks
        counts = state.spectrum()
    raise AssertionError('incomplete')
