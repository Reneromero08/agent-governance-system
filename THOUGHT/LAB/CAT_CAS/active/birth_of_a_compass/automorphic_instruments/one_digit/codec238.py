"""Rank and recover both endpoint lists with no prior labels or saved rows.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh codec238.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a third prime probe before seeing its reply
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast frame and association recovery on Gaussian prime contrasts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from bisect import bisect_right
from itertools import combinations_with_replacement,permutations
from math import prod

from capacity238 import N,params,table,multisets
from rank237 import update
from peel227 import need

PERMS = tuple(permutations(range(3)))


def last(a,b,c,t):
    # Which cells may complete the first two entries of a sorted triple?
    out = 0
    for i,j,k in PERMS:
        if (a>>i)&1 and (b>>j)&1:
            out |= c[k]
    return (out>>t)<<t


def lower_bits(v,x):
    return (v&((1<<x)-1)).bit_count()


class Codec:
    def __init__(self,n=N,model=None):
        self.n = n
        model = params() if model is None else model
        self.errors = model[-1]
        self.limits,self.widths,_,self.outer = table(n,*model)
        self.radices = tuple(v for w,e in zip(self.widths,self.errors)
                             for v in (w,2*e+1)*3)
        self.block = prod(self.radices)
        self.pairs,self.first = [],[]
        total = 0
        for i,j in combinations_with_replacement(range(n),2):
            a,b = self.outer[i],self.outer[j]
            size = sum(multisets(a,b,c) for c in self.outer[j:])
            if size:
                self.first.append(total)
                self.pairs.append((i,j))
                total += size
        self.stop = total*self.block

    def head(self,abc,r):
        # Number of compatible second-axis triples with smallest index < r.
        return multisets(*abc)-multisets(*(v>>r for v in abc))

    @staticmethod
    def options(abc,t):
        return sum(1<<i for i,v in enumerate(abc) if v>>t&1)

    def index(self,x,y):
        i,j,k = x
        u,v,w = y
        z = bisect_right(self.pairs,(i,j))-1
        if z<0 or self.pairs[z]!=(i,j):
            return None
        abc = tuple(self.outer[r] for r in x)
        start = self.first[z]+sum(multisets(*abc[:2],t) for t in self.outer[j:k])
        start += self.head(abc,u)
        bits = self.options(abc,u)
        for r in range(u,v+1):
            possible = last(bits,self.options(abc,r),abc,r)
            if r==v:
                return start+lower_bits(possible,w) if possible>>w&1 else None
            start += possible.bit_count()
        raise AssertionError("Order")

    def inverse(self,code):
        z = bisect_right(self.first,code)-1
        code -= self.first[z]
        i,j = self.pairs[z]
        for k in range(j,self.n):
            abc = self.outer[i],self.outer[j],self.outer[k]
            w = multisets(*abc)
            if code<w:
                break
            code -= w
        u,h = 0,self.n
        while u+1<h:
            t = (u+h)//2
            if self.head(abc,t)>code:
                h = t
            else:
                u = t
        code -= self.head(abc,u)
        bits = self.options(abc,u)
        for v in range(u,self.n):
            possible = last(bits,self.options(abc,v),abc,v)
            if code<possible.bit_count():
                for _ in range(code):
                    possible &= possible-1
                w = (possible&-possible).bit_length()-1
                return (i,j,k),(u,v,w)
            code -= possible.bit_count()
        raise AssertionError("Missing triple")

    def pack(self,history):
        if history is None:
            return self.stop
        cells,digits = [],[]
        for (a,b),m,w,e in zip(history,self.limits,self.widths,self.errors,strict=True):
            need(len(a)==len(b)==3 and list(a)==sorted(a) and list(b)==sorted(b),"Lists")
            if a[0]<-m or b[-1]>m or any(not 0<=h-l<=2*e for l,h in zip(a,b)):
                return self.stop
            bins = []
            for l,h in zip(a,b):
                r,d = divmod(l+m,w)
                bins.append(r)
                digits.extend([d,h-l])
            cells.append(bins)
        code = self.index(*cells)
        if code is None:
            return self.stop
        for radix,d in zip(self.radices,digits,strict=True):
            code = code*radix+d
        return code

    def unpack(self,code):
        need(0<=code<=self.stop,"Range")
        if code==self.stop:
            return None
        digits = []
        for radix in reversed(self.radices):
            code,r = divmod(code,radix)
            digits.append(r)
        history = []
        for cells,m,w in zip(self.inverse(code),self.limits,self.widths,strict=True):
            a,b = [],[]
            for t in cells:
                a.append(t*w-m+digits.pop())
                b.append(a[-1]+digits.pop())
            history.append((tuple(a),tuple(b)))
        return tuple(history)

    def advance(self,code,rows):
        old = (None,None) if code is None else self.unpack(code)
        if old is None:
            return self.stop
        return self.pack(tuple(update(x,y) for x,y in zip(old,rows,strict=True)))
