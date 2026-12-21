"""Measure opaque serial programs, then predict exchanges of intact modules.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_splice.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inducing composition costs and generating safe order changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible lamp controllers, no hardware claim
"""
from collections import Counter
from fractions import Fraction
from itertools import combinations, product


class Inconsistent(Exception):
    pass


class Span:
    def __init__(self):
        self.rows = {}

    def add(self,u,v=()):
        n = len(u)
        r = list(map(Fraction,(*u,*v)))
        for p,b in self.rows.items():
            if r[p]:
                r = [x-r[p]*y for x,y in zip(r,b,strict=True)]
        i = next((j for j in range(n) if r[j]),None)
        if i is None:
            if any(r[n:]):
                raise Inconsistent()
            return False
        r = [x/r[i] for x in r]
        for p,b in self.rows.items():
            if b[i]:
                self.rows[p] = [x-b[i]*y for x,y in zip(b,r,strict=True)]
        self.rows[i] = r
        return True


def lift(x,y,cross):
    return (1,)+tuple(x)+tuple(y)+(tuple(a*b for a in x for b in y) if cross else ())


def infer(handles,measure):
    span,law = Span(),Span()
    basis,singles,observations,rounds = [],[],[],[]
    known = {}
    cross = False
    rejected = None

    def ask(w):
        if w not in known:
            known[w] = measure(w)
            if span.add((1,)+known[w]):
                basis.append(w)
        return known[w]

    for token in handles:
        w = (token,)
        singles.append((w,ask(w)))
    tested = set()
    while True:
        before = tuple(basis)
        for a,b in product(before,repeat=2):
            if (a,b) in tested:
                continue
            tested.add((a,b))
            # Each pair of basis records adds a distinct tensor direction.
            x,y,z = known[a],known[b],ask(a+b)
            observations.append((a,b,x,y,z))
            try:
                law.add(lift(x,y,cross),z)
            except Inconsistent:
                if cross:
                    raise
                rejected = len(observations)
                cross = True
                law = Span()
                for _,_,i,j,k in observations:
                    law.add(lift(i,j,cross),k)
        rounds.append(dict(inputs=before,after=len(basis),trials=len(tested),
                           distinct=len(known),rank=len(law.rows),cross=cross))
        if len(basis)==len(before):
            break
    width = len(lift(singles[0][1],singles[0][1],True))
    terms = []
    if cross and len(law.rows)==width:
        for j in range(len(singles[0][1])):
            row = []
            for i in range(width):
                x = law.rows[i][width+j]
                assert x.denominator==1
                if x:
                    row.append((i,int(x)))
            terms.append(row)
    return dict(rounds=rounds,singles=singles,observations=observations,terms=terms,
                contradiction=rejected,width=width)


def apply(terms,x,y):
    z = lift(x,y,True)
    return tuple(sum(b*z[i] for i,b in row) for row in terms)


def order(terms,records,tail,demand,depth,mode):
    # Each profile describes a physically observed open module.
    # Slots keep their first stopping module. A later slot can be moved
    # earlier only if it still follows every affected first stop.
    count,n = len(records),len(demand)
    after = [set() for _ in records]
    selected = [[] for _ in records]
    deadline = [depth]*count
    work = Counter()
    for x in range(n):
        stop = [j for j,a in enumerate(records) if not a[x][0]]
        if stop:
            i = stop[0]
            selected[i].append(x)
            after[i].update(stop[1:])
            deadline[i] = min(deadline[i],depth-records[i][x][3]+1)
    mass = [sum(demand[x] for x in xs) for xs in selected]
    # Passing a module follows just its restored question. Its price is
    # the same on every pass. Only the direct control uses this shortcut.
    prices = [next((v[2] for v in row if v[0]),0) for row in records]
    losses = [0]*count
    margins = []
    for i,j in combinations(range(count),2):
        if j in after[i]:
            continue
        if mode=='short':
            diff = prices[i]-prices[j]
        elif mode=='direct':
            diff = prices[i]*mass[j]-prices[j]*mass[i]
        else:
            diff = 0
            for x in selected[i]+selected[j]:
                y = (x+1)%n if mode=='sham' else x
                a,b = records[i][x],records[j][y]
                ab,ba = apply(terms,a,b),apply(terms,b,a)
                work['pair_predictions'] += 2
                diff += demand[x]*(ab[2]-ba[2])
        margins.append((i,j,diff))
        if diff>0:
            losses[i] += 1
        elif diff<0:
            losses[j] += 1
    # A feasible schedule exists (the original). Place an eligible sink
    # last. Moving it later can only bring other slots earlier.
    free = set(range(count))
    reverse = []
    while free:
        ready = [i for i in free if not after[i]&free and deadline[i]>=len(free)]
        if not ready:
            raise AssertionError('original schedule should be feasible')
        i = max(ready,key=lambda j:(losses[j],j))
        reverse.append(i)
        free.remove(i)
    proposal = tuple(reversed(reverse))

    def price(perm):
        total = 0
        for x in range(n):
            y = tail[x]
            for i in reversed(perm):
                y = apply(terms,records[i][x],y)
                work['forecast_joins'] += 1
            assert not y[0] and not y[1] and y[3]<=depth
            total += y[2]*demand[x]
        return total
    current = tuple(range(count))
    old,new = price(current),price(proposal)
    return dict(proposal=proposal,chosen=proposal if new<old else current,
                old=old,predicted=new,losses=losses,deadlines=deadline,
                work=dict(work)),margins
