"""Construct separating coordinates from failed attempts to merge states.

FRAME: bridge
CONSTRUCTION INPUTS: observer width, public probe and translation counterexample interfaces
VERIFICATION INPUTS: hidden partition, empirical family checks, reversible replay
CARRIER: catalytic_tape
REPRO: python -B run_joint_moves.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise a coordinate model with experimentally invisible joint changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary observation systems, supplied group oracle and linear projection language
"""
from hashlib import sha256
from evidence import check
from projected_machine import sense
from support_probe import indices


def pivot(x):
    return x&-x


def read(rows,x):
    return sum(((r&x).bit_count()&1)<<i for i,r in enumerate(rows))


def eliminate(rows,z):
    for r in rows:
        if pivot(r)&z:
            z ^= r
    check(z!=0,'Dependent proposal')
    return tuple(sorted((z,*(r^z if r&pivot(z) else r for r in rows)),key=pivot))


def directions(rows,allowed):
    pivots = sum(map(pivot,rows))
    for j in indices(allowed&~pivots):
        bit = 1<<j
        yield bit|sum(pivot(r) for r in rows if r&bit)


def representative(rows,value):
    return sum(pivot(r) for j,r in enumerate(rows) if value>>j&1)


def refine(width,policy,probe,coordinate,point,challenge,trace=True):
    support = sense(width,probe,coordinate,'learned')
    active = support['mask']
    rows = ()
    bill = [0,0,0]
    changes = []
    while True:
        # The old closure covers the inactive directions. The additional
        # checks concern combinations of *individually visible* positions.
        for d in directions(rows,active):
            bill[0] += 1
            failure = challenge(rows,d)
            if failure is not None:
                break
        else:
            break
        x,y = failure
        check(x^y==d and read(rows,x)==read(rows,y),'Invalid witness')
        def observe(a):
            bill[1] += 1
            return point(rows,a)
        l,r = observe(x),observe(y)
        tag = pivot(l^r)
        check(tag,'Incorrect counterexample')
        new = 0
        if policy is not None:
            gate,origin,limit = policy
            base = (x,y,0,(1<<width)-1)[origin]
            before = int(bool(observe(base)&tag))
            for j in indices(d if limit else active):
                after = int(bool(observe(base^(1<<j))&tag))
                if gate>>(2*before+after)&1:
                    new |= 1<<j
        fallback = (new&d).bit_count()%2==0
        if fallback:
            new = pivot(d)
            bill[2] += 1
        if trace:
            changes.append([x,y,l,r,tag,new,fallback])
        rows = eliminate(rows,new)
        check(read(rows,x)!=read(rows,y) and len(rows)<=active.bit_count(),'No progress')
    return dict(rows=list(rows),support=support,bill=bill,changes=changes)


class Table:
    """A finite certifier. The full transition table never enters refine()."""
    def __init__(self,n,out,successor):
        self.n,self.out,self.next = n,out,successor
        self.shift = max(1,max(out).bit_length())
        check(len(out)==len(successor)==1<<n,'Invalid table length')
        self.states = range(len(out))
        self.changes = []
        for i in range(n):
            a,b = False,0
            for x in self.states:
                y = x^(1<<i)
                a |= out[x]!=out[y]
                b |= successor[x]^successor[y]
            self.changes.append((a,b))

    def group(self,visible,group):
        return any(self.changes[j][0] if visible is None else self.changes[j][1]&visible
                   for j in indices(group))

    def point(self,rows,x):
        return self.out[x]|(read(rows,self.next[x])<<self.shift)

    def challenge(self,rows,d):
        for x in self.states:
            y = x^d
            if x<y and (self.out[x]!=self.out[y] or any(
                    ((self.next[x]^self.next[y])&r).bit_count()%2 for r in rows)):
                return x,y
        return None


def disturb(n,x,d,f):
    data = bytearray(x.to_bytes((n+7)//8,'little'))
    delta = d.to_bytes(len(data),'little')
    start = sha256(data).digest()
    def move():
        for j,b in enumerate(delta):
            data[j] ^= b
    move()
    try:
        check(sha256(data).digest()!=start,'Unchanged record')
        return f(int.from_bytes(data,'little'))
    finally:
        move()
        check(sha256(data).digest()==start,'Restoration failure')
