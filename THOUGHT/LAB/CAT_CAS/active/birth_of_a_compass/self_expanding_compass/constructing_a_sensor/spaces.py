"""Binary family operations and an interpreter for a finite language of observation programs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, let the reader construct a stable measurement from imperfect access and its own counterexamples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite linear measurement families, synthetic development and classical simulator transfer
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"constructing_a_quotient"))
from families import check,indices


class Span:
    def __init__(self,rows=()):
        self.pivots = {}
        for j,x in enumerate(rows):
            self.add(x,1<<j)

    def reduce(self,x):
        mask = 0
        while x:
            entry = self.pivots.get(x.bit_length()-1)
            if entry is None:
                break
            row,m = entry
            x ^= row
            mask ^= m
        return x,mask

    def add(self,x,mask=0):
        y,w = self.reduce(x)
        if y:
            self.pivots[y.bit_length()-1] = (y,mask^w)
        return bool(y)

    def rows(self):
        return [x for x,_ in self.pivots.values()]

    def dual(self,n):
        # Each free column extends uniquely to an annihilating vector.
        free = {i:1<<i for i in range(n) if i not in self.pivots}
        done = {}
        pivot_bits = 0
        for i in sorted(self.pivots):
            left = self.pivots[i][0]^(1<<i)
            for j in indices(left & pivot_bits):
                left ^= done[j]
            for j in indices(left):
                free[j] |= 1<<i
            done[i] = left|(1<<i)
            pivot_bits |= 1<<i
        return list(free.values())


def dual(rows,n):
    return Span(rows).dual(n)


def combine(rows,mask):
    answer = 0
    for i in indices(mask):
        answer ^= rows[i]
    return answer


def parity(mask,x):
    return (mask&x).bit_count()&1


def generate():
    # Postfix. Sort children of commutative operators, skip x+x and
    # x&x and adjacent double complements. Keep distinct derivations.
    catalog = {1:["A","D","N"]}
    for cost in range(2,6):
        pool = {t+"~" for t in catalog[cost-1] if not t.endswith("~")}
        for c in range(1,cost-1):
            for a in catalog[c]:
                for b in catalog[cost-1-c]:
                    if a<b:
                        pool.update([a+b+"+",a+b+"&"])
        catalog[cost] = sorted(pool)
    return tuple(p for entries in catalog.values() for p in entries)


LANGUAGE = generate()


def interpret(expr,n,banks):
    stack = []
    for op in expr:
        if op in banks:
            stack.append(banks[op])
        elif op=="~":
            stack.append(dual(stack.pop(),n))
        elif op in ("&","+"):
            b,a = stack.pop(),stack.pop()
            stack.append(Span(a+b).rows() if op=="+" else dual(dual(a,n)+dual(b,n),n))
        else:
            raise ValueError("Invalid instruction")
    out, = stack
    return out


def read(n,D,N,A,expr,period):
    check(period==2 and all(0<=t<1<<n for rows in (D,N,A) for t in rows),"Bad field")
    if any(parity(d,u) for d in D for u in N):
        return dict(status="repeat_contradicts_detector",basis=[])
    seen = Span(D)
    dimension = n-len(seen.pivots)-len(Span(N).pivots)
    taps = Span(A)
    proposals = interpret(expr,n,dict(A=A,D=D,N=N))
    results = []
    for row in sorted(proposals,key=lambda s:(s.bit_count(),s)):
        residual,recipe = taps.reduce(row)
        if residual or any(parity(row,u) for u in N):
            return dict(status="unbuildable" if residual else "unstable",basis=[],
                        need=dimension,counterexample=hex(row))
        if seen.add(row):
            check(combine(A,recipe)==row,"Bad construction")
            results.append(dict(taps=hex(recipe),row=hex(row)))
    check(len(results)<=dimension,"Excess readings")
    if dimension==0:
        status = "already_visible"
    elif len(results)<dimension:
        status = "missing_access"
    elif dimension>1:
        status = "multiple"
    else:
        status = "ready"
    return dict(status=status,need=dimension,basis=results)
