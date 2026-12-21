"""Conflict-driven feature synthesis with an exact count certificate.

FRAME: readout
OFF-FRAME: aggregate observations on renewable binary product networks
CARRIER: catalytic_tape
REPRO: python3 -B audit_chorus.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing projections from conflicts and testing their limits
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new software instrument, no hardware claim
"""
from collections import Counter
from random import Random

from graft import refine


def rank(m,prior):
    return m.bit_count(),-(m & prior).bit_count(),m


class Language:
    def __init__(self,prior):
        self.prior = prior
        self.family = [0]
        self.witnesses = []

    def fit(self,rows):
        while True:
            m = min(self.family,key=lambda z:rank(z,self.prior))
            seen = {}
            for x,y in rows:
                u,v = seen.setdefault(x&m,(x,y))
                if v!=y:
                    self.witnesses.append((u,x))
                    self.family = refine(self.family,u^x)
                    break
            else:
                return m


def majority(rows,m):
    votes = {}
    for x,y in rows:
        c = votes.setdefault(x&m,[0,0,y])
        c[y] += 1
    return {k:(f if a==b else int(a<b)) for k,(a,b,f) in votes.items()}


def limited(rows,prior):
    masks = [m for m in range(4096) if m.bit_count()<=2]
    def quality(m):
        total = Counter(x&m for x,y in rows)
        ones = Counter(x&m for x,y in rows if y)
        return (sum(min(v-ones[k],ones[k]) for k,v in total.items()),rank(m,prior))
    return min(masks,key=quality)


def predict(rows,m,block,default):
    lookup = majority(rows,m)
    if not lookup:
        return [default]*len(block)
    keys = list(lookup)
    result = []
    for x in block:
        z = x&m
        if z not in lookup:
            nearest = min(keys,key=lambda k:(z^k).bit_count())
            lookup[z] = lookup[nearest]
        result.append(lookup[z])
    return result


def tariff(group):
    return len(group)+8*len(group).bit_length()


def audit(pred,ask,mode):
    n = len(pred)
    all_ids = tuple(range(n))
    if mode=='single':
        return [sum(b<<k for k,b in enumerate(ask((j,)))) for j in all_ids],'single'
    pools = {}
    for i,v in enumerate(pred):
        pools.setdefault(v,[]).append(i)
    tests = []
    for k in range(6):
        side = tuple(i for i in all_ids if (pred[i]^pred[0])>>k & 1)
        if 2*len(side)>n:
            side = tuple(i for i in all_ids if not ((pred[i]^pred[0])>>k & 1))
        tests.append(side)
    a = sum(map(tariff,pools.values()))
    b = tariff(all_ids)+sum(map(tariff,set(tests)-{()}))
    split = mode=='bits' or (mode!='group' and b<a)
    cache = {}
    results = [0]*n
    def read(ids):
        if ids not in cache:
            cache[ids] = ask(ids)
        return cache[ids]
    def difference(total,part):
        return [x-y for x,y in zip(total,part,strict=True)]
    def solve(ids,counts,fields):
        mixed = []
        for k in fields:
            if counts[k]==len(ids):
                for i in ids:
                    results[i] |= 1<<k
            elif counts[k]:
                mixed.append(k)
        if mixed:
            mid = len(ids)//2
            left = read(ids[:mid])
            solve(ids[:mid],left,mixed)
            solve(ids[mid:],difference(counts,left),mixed)

    if split:
        total = read(all_ids)
        for k,ids in enumerate(tests):
            if not ids:
                solve(all_ids,total,[k])
                continue
            yes = read(ids)
            inside = set(ids)
            solve(ids,yes,[k])
            solve(tuple(i for i in all_ids if i not in inside),difference(total,yes),[k])
    else:
        for indices in pools.values():
            ids = tuple(indices)
            solve(ids,read(ids),range(6))
    return results,'bits' if split else 'group'


def learn(stock,prior,meter,mode,intervene=None):
    langs = [Language(m) for m in prior]
    fields = [[] for _ in langs]
    rng = Random(7301)
    held = list(stock)
    catalogue = {}
    program = []
    log = []
    while True:
        pending = [a+64*b for a in held for b in held if a+64*b not in catalogue]
        if not pending:
            break
        rng.shuffle(pending)
        while pending:
            n = max(16,len(catalogue))
            block,pending = pending[:n],pending[n:]
            masks = []
            pred = [0]*len(block)
            for k,(lang,rows) in enumerate(zip(langs,fields)):
                m = limited(rows,prior[k]) if mode=='two' else lang.fit(rows)
                masks.append(m)
                bit = predict(rows,m,block,(stock[0]>>k)&1)
                if intervene and log and m.bit_count()>max(2,log[-1]['masks'][k].bit_count()):
                    intervene(k,log[-1]['masks'][k],rows,block,bit)
                pred = [v | (b<<k) for v,b in zip(pred,bit)]
            meter.begin(block,pred)
            actual,proof = audit(pred,meter.read,mode)
            for x,y in zip(block,actual):
                catalogue[x] = y
                for k in range(6):
                    fields[k].append((x,(y>>k)&1))
            receipt = meter.end()
            log.append(dict(masks=masks,proof=proof,misses=sum(x!=y for x,y in zip(pred,actual)),
                            size=len(block),**receipt))
        for x,y in catalogue.items():
            if y not in held:
                held.append(y)
                program.append([x%64,x//64,y])
                meter.prepare(x%64,x//64)
    final = [limited(rows,m.prior) if mode=='two' else m.fit(rows)
             for m,rows in zip(langs,fields)]
    return catalogue,program,log,final,[m.witnesses for m in langs]
