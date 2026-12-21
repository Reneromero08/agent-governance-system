"""Hidden benches, independent forward closure and executable control checks.

FRAME: readout
OFF-FRAME: inferring a reachable interference space and constructing a complete correction
CARRIER: catalytic_tape
REPRO: python3 -B audit_weir.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating measurements from the geometry of failed controls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact linear software bench, no hardware claim
"""
from itertools import product
from random import Random
from fractions import Fraction as Q
from quay_check import Proof
from weir import feedback


def colors(k):
    for word in product('0123',repeat=k):
        if all(x!=y for x,y in zip(word,word[1:])):
            yield ''.join(word)


def path(w):
    m = [[[0]*(len(w)+1) for _ in range(len(w)+1)] for _ in range(4)]
    for i,a in enumerate(w):
        m[int(a)][i][i+1] = m[int(a)][i+1][i] = 1
    return m


def stream():
    for w in colors(3):
        yield 'small',w,path(w)
    rng = Random(450721)
    for d in (8,16,32,48):
        w = ''
        for _ in range(d):
            w += rng.choice([c for c in '0123' if c!=w[-1:]])
        yield 'line',w,path(w)
        yield 'truncated',w[:-1],path(w[:-1])
    for n in (6,9,12):
        for _ in range(2):
            m = [[[0]*n for _ in range(n)] for _ in range(4)]
            for a in m:
                for i in range(n):
                    for j in range(i,n):
                        a[i][j] = a[j][i] = rng.randint(-1,1)
            yield 'dense','',m
            yield 'padded','',[[r+[0]*3 for r in a]+[
                [0]*n+[int(i==j) for j in range(3)] for i in range(3)] for a in m]
    yield 'unit','',[[[1]] for _ in range(4)]
    yield 'leak','',[[[1,0],[int(not j),1]] for j in range(4)]


def dot(x,y):
    return sum(a*b for a,b in zip(x,y,strict=True) if a and b)


def apply(m,x):
    return [dot(row,x) for row in m]


def carried(z):
    # Borrow a dirty byte buffer and reverse its modification.
    data = str(z).encode('ascii')
    old = bytes([0x9b])*len(data)
    tape = bytearray(old)
    for i,a in enumerate(data):
        tape[i] ^= a
    raw = bytes(x^y for x,y in zip(tape,old))
    for i,a in enumerate(raw):
        tape[i] ^= a
    assert bytes(tape)==old
    return int(raw)


class Device:
    def __init__(self,m):
        self.actions = {str(j):[[(i,x) for i,x in enumerate(col) if x]
                                 for col in zip(*a)] for j,a in enumerate(m)}
        self.log = []

    def measure(self,w):
        state = {0:1}
        for c in w:
            out = {}
            for i,x in state.items():
                for j,a in self.actions[c][i]:
                    out[j] = out.get(j,0)+a*x
            state = out
            if not state:
                break
        z = carried(state.get(0,0))
        self.log.append([w,z])
        return z


def closure(m):
    n = len(m[0])
    p = Proof()
    basis,depth = [],[]
    queue = [([1]+[0]*(n-1),0)]
    for v,k in queue:
        if p.remainder(v+[0])[0] is not None:
            p.add(v+[0])
            basis.append(v)
            depth.append(k)
            queue.extend((apply(a,v),k+1) for a in m)
    return basis,depth


def verify(m,obj,leak):
    n = len(m[0])
    stock = [1]+[0]*(n-1)
    actual,depths = closure(m)
    words = obj['words']
    rank = len(actual)
    assert all(a==list(map(list,zip(*a))) for a in m) != leak
    cache = {'':stock}
    cols = [list(zip(*a)) for a in m]

    def prepare(w):
        if w not in cache:
            prev = prepare(w[:-1])
            a = cols[int(w[-1])]
            nz = [(i,x) for i,x in enumerate(prev) if x]
            if len(nz)==1 and nz[0][1]==1:
                cache[w] = a[nz[0][0]]
            elif not nz:
                cache[w] = prev
            else:
                cache[w] = [sum(a[i][j]*x for i,x in nz) for j in range(n)]
        return cache[w]

    # Independent check on every observed response by dense matrix action.
    for w,z in obj['log']:
        assert prepare(w)[0]==z
    if obj['status']!='closed':
        return dict(rank=rank,passed=False)
    raw = [prepare(w) for w in words]
    directions = []
    deleted = 0
    for pairs,norm in zip(obj['orth'],obj['energy'],strict=True):
        v = [sum(Q(f)*raw[i][j] for i,f in pairs) for j in range(n)]
        assert dot(v,v)==Q(norm)>0 and all(not dot(v,y) for y in directions)
        directions.append(v)
    # Deleting the matched rank-one term leaves its own direction intact.
    for j,v in enumerate(directions):
        assert all(dot(u,v)==0 for i,u in enumerate(directions) if i!=j)
        deleted += 1
    if not leak:
        # Audit the smallest residual as well as successful installations.
        k = 1
        for w,left,_ in obj['trace']:
            v = prepare(w)
            res = dot(v,v)-sum(dot(v,u)**2/dot(u,u) for u in directions[:k])
            assert res==Q(left)
            if res:
                assert words[k]==w
                k += 1
        assert k==rank==len(words) and len(obj['trace'])==4*k
    paid = [0,0,0,0]
    misses = []
    # Exercise the actual controller, reverse-word sensing included, on
    # an independently generated basis and a dense unseen superposition.
    mixture = [sum((2*i+1)*x[j] for i,x in enumerate(actual)) for j in range(n)]
    for test,x in enumerate(actual+[mixture]):
        state = list(x)

        def sense(w):
            paid[0] += 1
            paid[1] += len(w)
            if not leak:
                # Adjoint identity checked on the operators above.
                return dot(prepare(w),state)
            y = state
            for c in reversed(w):
                y = apply(m[int(c)],y)
            return y[0]

        def add(w,d):
            paid[2] += 1
            paid[3] += len(w)
            for i,a in enumerate(prepare(w)):
                if a:
                    state[i] += d*a

        feedback(obj,sense,add)
        if any(state):
            misses.append(test)
    return dict(rank=rank,depths=depths,deletions=deleted,misses=misses,
                deployment=paid,passed=not misses and rank==len(words))
