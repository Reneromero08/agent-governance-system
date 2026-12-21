"""Receipt verifier with branch-and-bound and reversible threshold replays.

FRAME: readout
OFF-FRAME: one-bit launch decisions on anonymous monotone services
CARRIER: catalytic_tape
REPRO: python3 -B junction_prefix.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing joint experiments from competing demands
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from functools import lru_cache
import json

from junction_check import ROOT,ARMS,rank


def positions(x):
    while x:
        b = x & -x
        yield b.bit_length()-1
        x -= b


@lru_cache(maxsize=8192)
def minimize(prices,demands):
    # Minimize encoded (price, mask) with a weighted set cover dual
    # bound. No state from the learner or unrevealed response is used.
    if 0 in demands:
        return None
    n = len(prices)
    cost = [(p<<n)+(1<<j) for j,p in enumerate(prices)]
    incumbent = sum(cost)
    seen = {}

    def branch(groups,paid):
        nonlocal incumbent
        if paid>=incumbent:
            return
        if not groups:
            incumbent = paid
            return
        if paid>=seen.get(groups,incumbent):
            return
        seen[groups] = paid
        slack = cost.copy()
        floor = paid
        for g in groups:
            items = list(positions(g))
            delta = min(slack[j] for j in items)
            if delta:
                floor += delta
                if floor>=incumbent:
                    return
                for j in items:
                    slack[j] -= delta
        for j in sorted(positions(groups[0]),key=cost.__getitem__):
            bit = 1<<j
            branch(tuple(g for g in groups if not g&bit),paid+cost[j])

    branch(tuple(sorted(demands,key=lambda x:(x.bit_count(),x))),0)
    seen.clear()
    return incumbent&((1<<n)-1)


class Evidence:
    def __init__(self,n):
        self.full = (1<<n)-1
        # On one side store complements of maximal failures. On the
        # other store minimal successes. These are the two sets of cuts.
        self.requirements = [set(),set()]

    def clone(self):
        other = Evidence(self.full.bit_length())
        other.requirements = [g.copy() for g in self.requirements]
        return other

    def add(self,x,y):
        new = x if y else self.full^x
        side = self.requirements[y]
        if any(d&new==d for d in side):
            return
        self.requirements[y] = {d for d in side if d&new!=new}|{new}

    def read(self,x):
        if any(x&d==0 for d in self.requirements[0]):
            return 0
        if any(x&d==d for d in self.requirements[1]):
            return 1
        return None

    def frontier(self,prices):
        results = []
        pending = [[],[]]
        for i,p in enumerate(prices):
            dual = int(i>=6)
            m = minimize(tuple(p),frozenset(self.requirements[dual]))
            results.append(m)
            if m is not None and self.read(m^(self.full if dual else 0)) is None:
                pending[dual].append(m)
        return results,pending[0],pending[1]

    def certifies(self,prices,results):
        for i,(p,m) in enumerate(zip(prices,results)):
            dual = int(i>=6)
            if m is None:
                if 0 not in self.requirements[dual]:
                    return False
                continue
            if self.read(m^(self.full if dual else 0))!=1-dual:
                return False
            if minimize(tuple(p),frozenset(self.requirements[dual]))!=m:
                return False
        return True

    def best(self,a,b,mode):
        endpoints = a+[self.full^x for x in b]
        if mode=='serial':
            return endpoints[0]
        pool = set(endpoints)
        if mode!='endpoint':
            for subset in range(1<<len(a)):
                x = 0
                for i in positions(subset):
                    x |= a[i]
                pool.add(x)
        return max((x for x in pool if self.read(x) is None),
                   key=lambda x:(rank(x,a,b,self.full),-x.bit_count(),-x))


@lru_cache(maxsize=2048)
def tree(length,base,sign,hist):
    # Use physical prices directly even in the reverse orientation.
    masses = [1]*length
    for i,num in enumerate(hist):
        masses[length*(2*i+1)//128] += num
    costs = [[0]*length for _ in masses]
    split = [[None]*length for _ in masses]
    for width in range(1,length):
        for i in range(length-width):
            j = i+width
            mass = sum(masses[i:j+1])
            value = None
            for k in range(i,j):
                v = costs[i][k]+costs[k+1][j]+mass*(64+base+sign*(k+1))
                if value is None or v<value or (sign<0 and v==value):
                    value = v
                    split[i][j] = k
            costs[i][j] = value
    return split


def verify(row,menus,hist,mode):
    full = (1<<len(menus[0][0]))-1
    db = Evidence(full.bit_length())
    log = row['log']
    at = 0

    def ask(q):
        nonlocal at
        answer = db.read(q)
        if answer is None:
            assert q==log[at][0], (mode,at,q,log[at][0])
            answer = log[at][1]
            db.add(q,answer)
            at += 1
        return answer

    for menu,part in zip(menus,row['parts'],strict=True):
        for s in part['steps']:
            _,a,b = db.frontier(menu)
            assert a==s['ls'] and b==s['ds']
            query = db.best(a,b,'endpoint' if s['replaced'] else mode)
            assert query==log[at][0] and at==s['begin']
            y = ask(query)
            shadow = db.clone()
            mask = query
            if not (query in a if y else full^query in b):
                left = list(positions(query if y else full^query))
                phase = 0
                while left:
                    n = len(left)+1
                    if mode!='binary':
                        which = tree(n,mask.bit_count(),-1 if y else 1,tuple(hist[phase]))
                    i,j = 0,n-1
                    while i<j:
                        k = (i+j)//2 if mode=='binary' else which[i][j]
                        test = mask^sum(1<<u for u in left[:k+1])
                        if ask(test)==y:
                            i = k+1
                        else:
                            j = k
                    if mode!='binary':
                        hist[phase][(2*i+1)*32//n] += 1
                    mask ^= sum(1<<u for u in left[:i])
                    left = left[i+1:]
                    phase = 1
            assert at==s['end'] and mask==s['fact']
            if 'link' in s:
                _,l,d = shadow.frontier(menu)
                changed = bool(l or d) and shadow.best(l,d,'live')!=log[at][0]
                for q,v in log[at:part['end']]:
                    shadow.add(q,v)
                assert s['link']==[changed,not shadow.certifies(menu,part['answer'])]
        assert at==part['end'] and db.certifies(menu,part['answer'])
    assert at==len(log)


def main():
    states = {m:[[0]*64,[0]*64] for m in ARMS}
    events = list(map(json.loads,(ROOT/'junction_supply.jsonl').read_text().splitlines()))
    for k,e in enumerate(events):
        if 'swap' in e:
            verify(e['swap'],e['prices'],[h[:] for h in states['live']],'swap')
        for m in ARMS:
            verify(e[m],e['prices'],states[m],m)
        print('verified',k+1,flush=True)
    assert states['live']==json.loads((ROOT/'junction_supply.holo').read_bytes())['geometry']['coordinates']


if __name__=='__main__':
    assert __debug__
    main()
