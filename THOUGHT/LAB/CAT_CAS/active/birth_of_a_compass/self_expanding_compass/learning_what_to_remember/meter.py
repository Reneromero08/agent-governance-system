"""Paid anonymous calibration. No query for a hidden frame or a winning policy.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B play.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to change which histories can share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous panels with binary calibration feedback
"""
from hashlib import sha256
from random import Random
from evidence import check,ident


def meter(n,seed,cap,evaluate):
    # Exactly one logical bit per paid trial. Restore the phase register
    # for its actual nonzero initial byte, with no table exposed to search.
    state = bytearray(Random(911000+seed).sample(range(1,256),64))
    start = sha256(state).hexdigest()
    issued = set()
    log = sha256()
    disturbed = 0

    def ask(i,j):
        nonlocal disturbed
        check(0<=i<n and 0<=j<n and (i,j) not in issued and len(issued)<cap,'Bad inquiry')
        issued.add((i,j))
        bit = int(evaluate(i,j))
        check(bit in (0,1),'Invalid response')
        pos = (37*i+13*j+len(issued))%len(state)
        initial = state[pos]
        signal = 1-2*bit
        ref = (initial+1)%4
        state[pos] = (state[pos]+signal)%256
        observed = (ref-state[pos])%4
        disturbed += int(state[pos]!=initial)
        state[pos] = (state[pos]-signal)%256
        check(state[pos]==initial and observed==2*bit,'Loan error')
        log.update(f'{i},{j},{observed//2}|'.encode('ascii'))
        return observed//2

    def receipt():
        end = sha256(state).hexdigest()
        check(end==start and disturbed==len(issued),'Meter unrestored')
        return dict(pre=start,post=end,issued=len(issued),disturbed=disturbed,log=log.hexdigest())
    return ask,receipt


class World:
    """Private response book of an evaluator. Never passed to the learner."""
    def __init__(self,columns,want,second=None):
        self.n = len(columns)
        check(second is None or len(second)==self.n,'Second panel')
        self.size = len(want)
        self.columns = columns
        self.next = columns if second is None else second
        self.want = want
        self.digest = ident([columns,want,second])
        # An entry indicates a collision between a positive and a negative
        # fixture. The learner sees only success or failure of its chosen pair.
        yes = [i for i,w in enumerate(want) if w]
        no = [i for i,w in enumerate(want) if not w]
        def collisions(col):
            bucket = {}
            for b,j in enumerate(no):
                bucket[col[j]] = bucket.get(col[j],0)|(1<<b)
            return sum(bucket.get(col[i],0)<<(len(no)*a) for a,i in enumerate(yes))
        self.left = [collisions(c) for c in self.columns]
        self.right = self.left if second is None else [collisions(c) for c in second]

    def review(self,a,b):
        return not self.left[a]&self.right[b]

    def audit(self,a,b):
        # Independent check by literal paired responses over all fixtures.
        lookup = {}
        for x,y,w in zip(self.columns[a],self.next[b],self.want,strict=True):
            if lookup.setdefault((x,y),w)!=w:
                return False
        return True


def synthetic(n,seed,directed=False):
    rng = Random(seed)
    size = 12
    want = [int(i<size//2) for i in range(size)]
    rng.shuffle(want)
    def column():
        labels = list(range(size))
        for _ in range(rng.randint(0,9)):
            i,j = rng.sample(range(size),2)
            labels[i] = labels[j]
        return labels
    return World([column() for _ in range(n)],want,
                 [column() for _ in range(n)] if directed else None)
