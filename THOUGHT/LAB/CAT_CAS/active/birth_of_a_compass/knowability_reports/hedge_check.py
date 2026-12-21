"""Independent scoring of single-use bills and cohort plans.

FRAME: readout
OFF-FRAME: choosing a lower-cost policy after single-use deployments
CARRIER: catalytic_tape
REPRO: python3 -B audit_hedge.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning which trials can settle counterfactual credit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from collections import Counter
from hashlib import sha256
from random import Random
from hedge import generic,schedule
from hedge_oracle import Game,indices


class Paid:
    def __init__(self,n,word,delta):
        self.n,self.word,self.delta = n,word,delta
        self.past = self.high = self.test = 0
        self.forced = None
        self.cost = self.rounds = 0
        self.receipt = sha256()

    def batch(self,old,new):
        assert old|new and not old&new and not (old|new)&self.past
        self.rounds += 1
        seen = 0
        for i in indices(old|new):
            assert i<self.n
            arm = new>>i&1
            actual = (4 if self.word>>i&1 else 2)+arm*self.delta
            loan = bytearray([197])
            loan[0] ^= actual
            y = loan[0]^197
            assert loan[0]!=197
            loan[0] ^= actual
            assert loan[0]==197
            self.cost += y
            self.receipt.update(i.to_bytes(2,'big')+bytes((arm,y)))
            if arm and y!=3:
                self.forced = 1 if y==5 else -1
            if not arm and y==4:
                seen |= 1<<i
        self.past |= old|new
        self.high |= seen
        self.test |= new
        return seen

    def finish(self,allowed):
        assert self.past==(1<<self.n)-1
        if self.forced is not None:
            return self.forced
        plus = allowed(self.high)
        minus = allowed(self.high|self.test)
        assert plus or minus
        return None if plus and minus else (1 if plus else -1)


def add(stats,m,answer):
    count = m.past.bit_count()
    assert count==m.n and 1<=m.rounds<=m.n
    stats.update(games=1,rounds=m.rounds,calls=count,bill=m.cost,
                 sent=count*(1+(m.n-1).bit_length()),received=3*count,
                 refusal=int(answer is None),decisive=int(m.forced is not None))
    assert answer is None or answer==m.delta


def play(n,plan,family,x,delta,stats):
    depth,choice,_ = plan
    if depth is None:
        stats.update(games=1,refusal=1)
        return
    m = Paid(n,x,delta)
    for r in range(depth,0,-1):
        old = choice(m.past,m.high,r)
        new = (1<<n)-1-m.past-old if r==1 else 0
        if not old and r>1:
            # Padding with an empty move is free. The induced recurrence
            # may reserve more rounds for an easy branch than it needs.
            continue
        m.batch(old,new)
    answer = m.finish(lambda b:family>>b&1)
    assert answer==delta
    add(stats,m,answer)


def weight_closure(n,family):
    counts = {x.bit_count() for x in indices(family)}
    return sum(1<<x for x in range(1<<n) if x.bit_count() in counts)


def reduced(n,family,code):
    return generic(n,family,code['gate'],code['loop'])


def check_panel(code,rng):
    stats = {arm:Counter() for arm in ('live','fixed','random','weight')}
    cases = []
    for n in (4,5):
        g = Game(n)
        pool = []
        for j in range(24):
            p = (0.5,0.75,0.875)[j%3]
            pool.append(sum(1<<x for x in range(1<<n) if rng.random()<p) or 1)
        pool.extend([g.ones,1|(1<<g.full)])
        pool.extend(sum(1<<x for x in range(1<<n) if x.bit_count()!=k)
                    for k in range(n+1))
        for family in pool:
            perm = list(range(n))
            rng.shuffle(perm)
            mapped = sum(1<<sum(1<<perm[i] for i in indices(x)) for x in indices(family))
            exact = g.depth(family)
            plan = reduced(n,family,code)
            assert plan[0]==exact==reduced(n,mapped,code)[0]
            coarse = weight_closure(n,family)
            other = reduced(n,coarse,code)
            # Full knowledge of S, choose an assignment maximizing the
            # number of uniquely determined answers (uniform worlds).
            scores = []
            invoices = {}
            for old in range(g.full+1):
                opp = g.full^old
                wins = 0
                for x in indices(family):
                    for sign in (-1,1):
                        m = Paid(n,x,sign)
                        m.batch(old,opp)
                        a = m.finish(lambda z:family>>z&1)
                        wins += int(a is not None)
                        add(stats['random'],m,a)
                        invoices[old,x,sign] = (m,a)
                assert g.fixed(family,old)==(wins==2*family.bit_count())
                scores.append(wins)
            best = scores.index(max(scores))
            for x in indices(family):
                for sign in (-1,1):
                    play(n,plan,family,x,sign,stats['live'])
                    play(n,other,coarse,x,sign,stats['weight'])
                    add(stats['fixed'],*invoices[best,x,sign])
            cases.append([n,family,exact,other[0],best,max(scores),sum(scores),perm])
    return dict(cases=cases,stats=stats)


def hand(n,h):
    # Use direct case splits, outside the synthesized interpreter.
    a,b = h,n-h
    while a and b:
        k = a if a<b else b
        last = a==b==1
        yes = yield k,(1 if last else 0)
        if last:
            return
        a -= yes
        b -= k-yes
    yield 0,a+b


def execute(n,h,word,sign,stream):
    m = Paid(n,word,sign)
    position = 0
    count = None
    while True:
        try:
            k,j = stream.send(count)
        except StopIteration:
            break
        x = ((1<<k)-1)<<position
        y = ((1<<j)-1)<<(position+k)
        count = m.batch(x,y).bit_count()
        position += k+j
    outcome = m.finish(lambda z:z.bit_count()!=h)
    assert outcome==sign and m.rounds<=max(h,n-h)
    return m


def hard(n,h):
    # Stay in the allowed interval until both gaps are one.
    a,b = h,n-h
    x = start = 0
    while max(a,b)>1:
        k = min(a,b)
        y = k-1 if a<=b else 1
        x |= ((1<<y)-1)<<start
        start += k
        a,b = a-y,b-k+y
    assert a==b==1 and start==n-2
    return x|(3<<start),-1


def deletion(n):
    # Forbidden weight one, n-1 low controls and one central treatment.
    assert n>2
    for i in range(n):
        alt = 0 if i==n-1 else (1<<i)|(1<<(n-1))
        assert alt.bit_count()!=1
        for j in range(n):
            before = 2+int(j==n-1)
            after = 2+2*(alt>>j&1)-int(j==n-1)
            assert (before!=after)==(j==i)
    return n
