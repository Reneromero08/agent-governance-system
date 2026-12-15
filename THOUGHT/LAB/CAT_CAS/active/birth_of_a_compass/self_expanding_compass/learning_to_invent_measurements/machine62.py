"""A two-instruction machine. Each pass emits one block of binary masks.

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
from functools import lru_cache
import numpy as np


def slow(a,b,poly):
    value = 0
    bit = 1<<(poly.bit_length()-1)
    while b:
        if b&1:
            value ^= a
        b >>= 1
        a <<= 1
        if a&bit:
            a ^= poly
    return value


def factors(n):
    i = 2
    while i*i<=n:
        if n%i==0:
            yield i
            while n%i==0:
                n //= i
        i += 1
    if n>1:
        yield n


def modulus(m):
    # Find a primitive binary polynomial. We also check the whole orbit.
    n = (1<<m)-1
    for poly in range(n+2,2*n+2,2):
        def advance(k):
            y,x = 1,2
            while k:
                if k&1:
                    y = slow(x,y,poly)
                x = slow(x,x,poly)
                k >>= 1
            return y
        if advance(n)==1 and all(advance(n//p)!=1 for p in factors(n)):
            return poly
    raise ValueError("no polynomial")


class Field:
    def __init__(self,m):
        if not 2<=m<=24:
            raise ValueError("label width")
        self.m,self.n,self.poly = m,(1<<m)-1,modulus(m)
        self.exp = np.zeros(self.n,dtype=np.int64)
        self.log = np.full(self.n+1,-1,dtype=np.int64)
        x = 1
        for i in range(self.n):
            self.exp[i] = x
            self.log[x] = i
            x <<= 1
            if x>self.n:
                x ^= self.poly
        if x!=1 or min(self.log[1:])!=0:
            raise ValueError("incomplete orbit")

    def mul(self,a,b):
        if a==0 or b==0:
            return 0
        return int(self.exp[(self.log[a]+self.log[b])%self.n])

    def div(self,a,b):
        if not b:
            raise ZeroDivisionError()
        return int(self.exp[(self.log[a]-self.log[b])%self.n]) if a else 0

    def power(self,a,k):
        return int(self.exp[(int(self.log[a])*k)%self.n]) if a else int(k==0)

    def gate(self,op,z,x):
        # Instructions operate on a register and an immutable address.
        n = self.n
        if op==0: return z
        if op==1: return x
        if op==2: return z^x
        if op==3: return z&x
        if op==4: return z|x
        if op==5: return (z+x)&n
        if op==6: return (z-x)&n
        if op==7: return (x-z)&n
        if op==8: return (z*x)&n
        if op==9: return ((z<<1)&n)^(z>>(self.m-1))
        if op==10: return ((z>>1)|((z&1)<<(self.m-1)))^x
        if op==11: return n^z
        if op==12: return (z*z+x)&n
        if op==13: return np.where(z,self.exp[(self.log[z]+self.log[x])%n],0)
        if op==14: return np.where(z,self.exp[(self.log[z]-self.log[x])%n],0)
        if op==15: return (z^(z>>1))^x
        raise ValueError("opcode")

    def words(self,code,k):
        x = np.arange(1,self.n+1,dtype=np.int64)
        z = np.ones_like(x)
        for j in range(k):
            z = self.gate(code&15,z,x)
            yield z
            if j+1<k:
                z = self.gate(code>>4,z,x)


@lru_cache(None)
def field(m):
    return Field(m)


def rows(data,m):
    return [int.from_bytes(np.packbits((data>>i)&1,bitorder="little").tobytes(),"little")
            for i in range(m)]


def emit(code,m,k):
    return [row for block in field(m).words(code,k) for row in rows(block,m)]
