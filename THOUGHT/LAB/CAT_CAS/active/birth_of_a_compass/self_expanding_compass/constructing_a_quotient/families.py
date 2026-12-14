"""Compactly carry every binary difference predicted to leave an observation unchanged.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, choose between tied tests and discover which combinations an observation forgets
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with directed markings and anonymous detector interventions
"""
from hashlib import sha256
from random import Random
import struct
import zlib


def check(ok,message):
    if not ok:
        raise ValueError(message)


def indices(x):
    while x:
        bit = x&-x
        x ^= bit
        yield bit.bit_length()-1


def unpacked(columns):
    return [sum(1<<i for i in row) for row in columns]


def encode(columns):
    raw = bytearray()
    for row in columns:
        row = sorted(row)
        raw.extend(struct.pack("<B"+"H"*len(row),len(row),*row))
    return zlib.compress(bytes(raw),9).hex()


def unpack(raw,width):
    source = zlib.decompress(bytes.fromhex(raw))
    columns = []
    i = 0
    while i<len(source):
        n = source[i]
        i += 1
        row = struct.unpack_from("<"+"H"*n,source,i)
        i += 2*n
        check(list(row)==sorted(set(row)) and all(j<width for j in row),"Corrupt signature")
        columns.append(row)
    return unpacked(columns)


class Family:
    def __init__(self,columns,period):
        check(period==2,"No binary family representation for this relation")
        # In characteristic two, the observed hit sets add by symmetric
        # difference. Index a dependence by a single free column and a
        # combination of pivot columns. Free coordinates never overlap.
        echelon = {}
        self.pivots = []
        self.free = []
        self.columns = columns
        for j,value in enumerate(columns):
            row = value
            combination = 0
            while row:
                k = row.bit_length()-1
                if k not in echelon:
                    echelon[k] = row,combination^(1<<len(self.pivots))
                    self.pivots.append(j)
                    break
                v,c = echelon[k]
                row ^= v
                combination ^= c
            else:
                self.free.append((j,combination))
        check(len(self.free)+len(self.pivots)==len(columns),"Lost record")

    def generator(self,index):
        j,combination = self.free[index]
        return [j]+[self.pivots[t] for t in indices(combination)]

    def receipt(self):
        h = sha256()
        for j,c in self.free:
            h.update(f"{j},{c:x}\n".encode())
        return dict(rank=len(self.pivots),nullity=len(self.free),generators=h.hexdigest())

    def observe(self,pattern):
        value = 0
        for i in pattern:
            value ^= self.columns[i]
        return value


def ordinary(columns,word):
    counts = {}
    for i in word:
        for j in indices(columns[i]):
            counts[j] = counts.get(j,0)+1
    return counts


def proposals(family,seed):
    # Generator combinations are selected independently of every
    # logical effect. Also issue independent pairs without construction.
    rng = Random(seed)
    cols = family.columns
    active = [i for i,x in enumerate(cols) if x]
    check(active and len(family.free)>=8,"Insufficient variation")
    for i in range(32):
        a = sorted(rng.sample(range(len(cols)),[0,1,7,19][i%4]))
        b = set(a)
        for t in rng.sample(range(len(family.free)),[1,2,3,8][i//8]):
            b.symmetric_difference_update(family.generator(t))
        yield "inside",a,sorted(b)
        b.symmetric_difference_update([rng.choice(active)])
        yield "outside",a,sorted(b)
        r = [1,2,3,8][i%4]
        yield "random",a,sorted(rng.sample(range(len(cols)),r))


def predict(family,seed):
    for kind,a,b in proposals(family,seed):
        yield dict(kind=kind,left=a,right=b,same=family.observe(a)==family.observe(b),
                   old=ordinary(family.columns,a)==ordinary(family.columns,b),count=len(a)==len(b))
