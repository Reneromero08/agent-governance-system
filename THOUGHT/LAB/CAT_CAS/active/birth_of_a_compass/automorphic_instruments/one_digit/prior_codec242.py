"""Encode coarse interval relations and IDs, without storing any wave values.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh memory242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 measure prior information for reliable 94-sample navigation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from functools import lru_cache
from itertools import combinations
from math import comb, factorial, perm

from compass_lazy import possible, sure
from compass_reliable import constraints, span
from lazy242 import tags
from partial242 import Meter, WIDTH
from peel227 import need
from stream242 import oracle


def fit(n,boxes):
    """Omitted IDs get distinct, isolated sentinels. Their slots cannot move."""
    v = [boxes.get(i,(-(i+1)*10**12,)*2) for i in range(n)]
    return constraints(v,tags(n),WIDTH)[0]


def acquire(n,read,mask):
    meter = Meter(read)
    boxes = {i:meter.probe(i,1) for i in sorted(mask)}
    need(meter.calls==[(i,1) for i in sorted(mask)],"Calibration charge")
    return boxes


def rank_order(n,ids):
    pool = list(range(n))
    rank = 0
    for i in ids:
        rank = rank*len(pool)+pool.index(i)
        pool.remove(i)
    return rank


def unrank_order(n,k,rank):
    pool = list(range(n))
    out = []
    for j in range(k):
        a,rank = divmod(rank,perm(n-j-1,k-j-1))
        out.append(pool.pop(a))
    return out


def rank_set(n,ids):
    return sum(comb(i,j) for j,i in enumerate(sorted(ids),1))


def unrank_set(n,k,rank):
    result = []
    for j in range(k,0,-1):
        n -= 1
        while comb(n,j)>rank:
            n -= 1
        result.append(n)
        rank -= comb(n,j)
    return result[::-1]


def choices(n,i,a,b):
    for u in range(max(i,a),n):
        for v in range(max(b,u),n):
            yield u,v


@lru_cache(None)
def count(n,i=0,a=0,b=0):
    if i==n:
        return 1
    return sum(count(n,i+1,u,v) for u,v in choices(n,i,a,b))


def rank_shape(shape):
    n = len(shape)
    a = b = rank = 0
    for i,pair in enumerate(shape):
        for u,v in choices(n,i,a,b):
            if (u,v)==pair:
                a,b = pair
                break
            rank += count(n,i+1,u,v)
        else:
            raise ValueError("Nonmonotone shape")
    return rank


def unrank_shape(n,rank):
    out = []
    a = b = 0
    for i in range(n):
        for u,v in choices(n,i,a,b):
            size = count(n,i+1,u,v)
            if rank<size:
                a,b = u,v
                out.append((u,v))
                break
            rank -= size
        else:
            raise ValueError("Invalid shape")
    return out


def geometry(ids,boxes):
    out = []
    for i,u in enumerate(ids):
        row = []
        for f in (sure,possible):
            near = [j for j in range(i+1,len(ids)) if f(boxes[u],boxes[ids[j]],WIDTH)]
            need(near==list(range(i+1,i+1+len(near))),"Noninterval neighbors")
            row.append(i+len(near))
        out.append(tuple(row))
    return out


def relations(ids,shape,roles):
    paths,unknown = [],[]
    for i,j,k in combinations(range(len(ids)),3):
        t = tuple(sorted([ids[i],ids[j],ids[k]]))
        if not any(roles[v] for v in t) or k>shape[i][1]:
            continue
        (paths if k<=shape[i][0] else unknown).append(t)
    parts = oracle(ids,paths)
    hidden = [t for t in unknown if parts[t[0]].issuperset(t)]
    bridges = sorted(t for t in unknown if t not in hidden)
    return paths,hidden,bridges,parts


class Bits:
    def __init__(self,data=None):
        self.s = "" if data is None else "".join(format(v,"08b") for v in data)

    def emit(self,x,base):
        need(0<=x<base,"Field overflow")
        if base>1:
            self.s += format(x,"0"+str((base-1).bit_length())+"b")

    def take(self,base):
        k = (base-1).bit_length()
        need(0<base and len(self.s)>=k,"Truncated packet")
        x = int(self.s[:k] or "0",2)
        self.s = self.s[k:]
        need(x<base,"Unused code")
        return x

    def payload(self):
        return int(self.s+"0"*((-len(self.s))%8),2).to_bytes((len(self.s)+7)//8,"big")


def encode(n,boxes):
    rules = fit(n,boxes)
    blocks = [sorted(ids,key=lambda i:sum(boxes[i])) for ids,*_ in rules]
    order = [i for block in blocks for i in block]
    k = len(order)
    ends = [sum(map(len,blocks[:j]))-1 for j in range(1,len(blocks))]
    stream = Bits()
    stream.emit(k,n+1)
    stream.emit(len(blocks)-1,k//3)
    stream.emit(rank_set(k-1,ends),comb(k-1,len(ends)))
    header = len(stream.s)
    stream.emit(rank_order(n,order),perm(n,k))
    names = len(stream.s)-header
    priorities = 0
    for block in blocks:
        shape = geometry(block,boxes)
        stream.emit(rank_shape(shape),count(len(block)))
        bridges = relations(block,shape,tags(n))[2]
        if bridges:
            lengths = [span(t,boxes) for t in bridges]
            need(len(set(lengths))==len(lengths),"Tied bridge spans")
            rank = rank_order(len(bridges),sorted(range(len(bridges)),key=lengths.__getitem__))
            base = factorial(len(bridges))
            stream.emit(rank,base)
            priorities += (base-1).bit_length()
    bits = len(stream.s)
    return stream.payload(),dict(header=header,names=names,priorities=priorities,
                                 shapes=bits-header-names-priorities,bits=bits,
                                 blocks=list(map(len,blocks)))


def decode(n,data):
    stream = Bits(data)
    k = stream.take(n+1)
    groups = stream.take(k//3)+1
    ends = unrank_set(k-1,groups-1,stream.take(comb(k-1,groups-1)))
    order = unrank_order(n,k,stream.take(perm(n,k)))
    rules = []
    start = 0
    for end in ends+[k-1]:
        ids = order[start:end+1]
        start = end+1
        need(len(ids)>=3,"Short region")
        shape = unrank_shape(len(ids),stream.take(count(len(ids))))
        paths,hidden,b,parts = relations(ids,shape,tags(n))
        m = len(b)
        priority = unrank_order(m,m,stream.take(factorial(m)))
        links = []
        for j,v in enumerate(priority):
            t = b[v]
            before = [b[w] for w in priority[:j] if set(b[w]).intersection(t)]
            peers = [(x,y) for x,y in combinations(t,2) if x in parts[y]]
            links.append((t,before,peers))
        rules.append((sorted(ids),paths,hidden,links))
    need(len(stream.s)<8 and "1" not in stream.s,"Invalid padding")
    return rules
