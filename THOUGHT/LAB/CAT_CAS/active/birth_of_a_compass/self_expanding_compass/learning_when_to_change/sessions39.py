"""Books of opaque tasks. Distributions are hidden from the decision maker.

FRAME: calibration
CONSTRUCTION INPUTS: public row lengths, equality, binary additions and remaining jobs
VERIFICATION INPUTS: independent linear rank on binary rows, modular counts on clocks
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which changes to a verified observation repay their cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from random import Random
from operator39 import ACTIONS, port, solve, require
from relations import basis

FAMILIES = ("whole","scattered","front","back","mixed","drift","clock","noise")


def reference(values,q):
    if not q:
        check = 0
        for x in values:
            check ^= x
        require(not check,"balance")
        return len(values)>1 and len(basis(values))==len(values)-1
    require(sum(values)%q==0,"clock balance")
    count = [1]+[0]*(q-1)
    for x in values:
        count = [v+count[(i-x)%q] for i,v in enumerate(count)]
    return count[0]==2


def blocks(n, sizes, rng):
    # Inject a scrambled binary basis by independent random row additions.
    row = []
    for length in sizes:
        a = len(row)
        row.extend(1<<(a+i) for i in range(length-1))
        row.append(((1<<(length-1))-1)<<a)
    require(n==len(row), "shape")
    for _ in range(2*n):
        i,j = rng.sample(range(n),2)
        row = [x^(((x>>i)&1)<<j) for x in row]
    return row


def session(kind,seed,length,lo,hi):
    rng = Random(seed)
    origin = rng.choice(("front","back"))
    size = rng.randint(lo,hi)
    for t in range(length):
        n = max(lo,min(hi,size+rng.choice((-1,0,0,1))))
        sub = kind
        if kind=="drift":
            sub = origin if t<length//2 else ("front" if origin=="back" else "back")
        if kind=="mixed":
            sub = rng.choice(("front","back","scattered","whole"))
        q = 0
        if sub in ("clock","noise"):
            if sub=="clock" and rng.getrandbits(1):
                q = n
                a = [1]*n
            else:
                q = rng.choice([7,11,15,23]) if sub=="clock" else 0
                while True:
                    a = [rng.randrange(1,q or (1<<rng.randint(3,n))) for _ in range(n-1)]
                    end = -sum(a)%q if q else 0
                    if not q:
                        for x in a:
                            end ^= x
                    if end:
                        a.append(end)
                        break
        elif sub=="whole" or rng.randrange(8)==0:
            a = blocks(n,[n],rng)
            rng.shuffle(a)
        else:
            b = rng.randint(2,min(n-2,4))
            a = blocks(n,[b,n-b],rng)
            if sub=="back":
                a.reverse()
            if sub=="scattered":
                rng.shuffle(a)
        yield a,q,rng.getrandbits(64)


def measure(items,code,rule,actions):
    # Compute potential outcomes once. The policy simulator discloses
    # and charges only its chosen outcomes in chronological order.
    costs, peaks, calls = [], [], []
    for values,q,seed in items:
        x,op = port(values,q,seed)
        expected = reference(values,q)
        results = [solve(code,rule,a,x,op) for a in actions]
        require(all(r[0]==expected for r in results),"wrong verdict")
        costs.append((len(values),expected,tuple(sum(r[1]) for r in results),tuple(r[6] for r in results)))
        peaks.append(max(r[4] for r in results))
        calls.append(tuple(r[1][2] for r in results))
    return costs, max(peaks), calls


def training(code,rule):
    records = []
    for j,name in enumerate(FAMILIES):
        for i in range(8):
            items = session(name,3910000+100*j+i,16,7,11)
            outcomes,_,_ = measure(items,code,rule,range(len(ACTIONS)))
            records.append(outcomes)
    return records
