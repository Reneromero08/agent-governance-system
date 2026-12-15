"""Supplied power-sum decoder and phase lifting for a certified binary family.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous calibration games, inherited weight image, public site addresses, promised sparsity and paid readings
VERIFICATION INPUTS: unseen fields, full compatible families, withheld phase shifts, absolute receipts and cost controls
CARRIER: catalytic_tape
REPRO: python -B run62.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to synthesize a family of measurements from its own unresolved differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite fields, bounded phase changes and explicitly priced collective measurements
"""
from machine62 import field
from survey62 import bits


def trim(poly):
    while poly and not poly[-1]:
        poly.pop()
    return poly


class Arithmetic:
    def __init__(self,f,cost):
        self.f,self.cost = f,cost

    def mul(self,x,y):
        self.cost["field_mul"] += 1
        return self.f.mul(x,y)

    def div(self,x,y):
        self.cost["field_div"] += 1
        return self.f.div(x,y)

    def divide(self,a,b):
        r = trim(a[:])
        q = [0]*max(0,len(r)-len(b)+1)
        while len(r)>=len(b):
            j = len(r)-len(b)
            a0 = self.div(r[-1],b[-1])
            q[j] = a0
            for i,x in enumerate(b):
                if x:
                    r[i+j] ^= self.mul(a0,x)
            trim(r)
        return trim(q),r

    def gcd(self,a,b):
        while b:
            a,b = b,self.divide(a,b)[1]
        return [self.div(x,a[-1]) for x in a]

    def roots(self,p):
        # Trace separates distinct elements over a binary polynomial
        # basis. This splits the locator without a sweep over all sites.
        if len(p)==1:
            return []
        if len(p)==2:
            return [self.div(p[0],p[1])]
        for i in range(self.f.m):
            term = [0,1<<i]
            total = [0]*(len(p)-1)
            for j in range(self.f.m):
                for t,u in enumerate(term):
                    total[t] ^= u
                if j+1<self.f.m:
                    square = [0]*(2*len(term))
                    for t,u in enumerate(term):
                        square[2*t] = self.mul(u,u)
                    term = self.divide(square,p)[1]
            d = self.gcd(p,trim(total))
            if 1<len(d)<len(p):
                q,r = self.divide(p,d)
                if r:
                    raise AssertionError("factorization")
                a,b = self.roots(d),self.roots(q)
                if a is None or b is None:
                    return None
                return a+b
        return None

    def locator(self,s):
        # Berlekamp-Massey. The connection coefficients in this order
        # are also the reversed coefficients of the root polynomial.
        c,b = [1],[1]
        pivot,span,shift = 1,0,1
        for i,y in enumerate(s):
            for j in range(1,span+1):
                y ^= self.mul(c[j],s[i-j])
            if not y:
                shift += 1
                continue
            old = c[:]
            gain = self.div(y,pivot)
            c.extend([0]*max(0,len(b)+shift-len(c)))
            for j,v in enumerate(b):
                c[j+shift] ^= self.mul(gain,v)
            if 2*span<=i:
                span = i+1-span
                pivot,b,shift = y,old,1
            else:
                shift += 1
        return list(reversed(c[:span+1]))


def locate(m,k,packed,cost):
    f = field(m)
    ops = Arithmetic(f,cost)
    s = [0]
    for i in range(1,2*k+1):
        v = (packed>>(m*(i//2)))&f.n if i%2 else ops.mul(s[i//2],s[i//2])
        s.append(v)
    p = ops.locator(s[1:])
    if not p[0] or len(p)>k+1:
        return None
    labels = ops.roots(p)
    if labels is None or len(set(labels))!=len(p)-1 or 0 in labels:
        return None
    check = [0]*(2*k)
    for x in labels:
        a = 1
        for i in range(len(check)):
            a = ops.mul(a,x)
            check[i] ^= a
    if check!=s[1:]:
        return None
    return sorted(labels)


def solve(plan,m,k,depth,bundle,cost):
    if bundle is None:
        return None
    masks,values,read = bundle
    inverse = plan[3]
    values = list(values)
    result = {}
    for j in range(depth):
        low = sum((x&1)<<i for i,x in enumerate(values))
        packed = sum(((low&vec).bit_count()&1)<<i for i,vec in enumerate(read))
        cost["inner"] += len(read)
        labels = locate(m,k,packed,cost)
        if labels is None:
            return None
        mask = 0
        for a in labels:
            x = int(inverse[a])
            mask |= 1<<(x-1)
            result[x] = result.get(x,0)|(1<<j)
        if len(result)>k:
            return None
        # Subtract the complete measured contribution, including carries.
        # An XOR of masks only transports the bottom bit.
        for i,row in enumerate(masks):
            delta = values[i]-(row&mask).bit_count()
            cost["peel"] += 1
            if delta%2:
                return None
            values[i] = delta//2
    return result
