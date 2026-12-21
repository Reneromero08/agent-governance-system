"""Execute the induced interval, rollout, choice and progress programs.

FRAME: readout
OFF-FRAME: terminal predictions from anonymous one-step processes
CARRIER: catalytic_tape
REPRO: python3 -B audit_briar.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing a recurring challenge from surviving models
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from functools import lru_cache


@lru_cache(maxsize=256)
def terms(size,table):
    return [tuple(bool(k & (1<<i)) for i in reversed(range(size)))
            for k in range(1<<size) if table>>k&1]


def apply(u,table,*args):
    result = 0
    for pattern in terms(len(args),table):
        cell = u
        for bit,val in zip(pattern,args):
            cell &= val if bit else ~val
        result |= cell
    return result


def update(u,log,x,program):
    i,j,no,yes,merge,roll = program
    value = None
    for a,b in log:
        cols = (x,a,b)
        t = no if cols[i]&~cols[j] else yes
        y = apply(u,t,*cols)
        value = y if value is None else apply(u,merge,value,y)
    return value


def predict(u,log,s,code):
    def run(program,empty):
        x = s
        for _ in range((0,1,u.bit_count()+1)[program[-1]]):
            nxt = update(u,log,x,program) if log else (u if empty else x)
            if nxt==x:
                break
            x = nxt
        return x
    return run(code['low'],False),run(code['high'],True)


def regions(u,s,l,h):
    assert s&~l==0 and l&~h==0 and h&~u==0
    return (u^h,h^l,l^s,s)


def probe(parts,mask):
    return sum(x for i,x in enumerate(parts) if mask>>i&1)


def rank(parts,weights):
    return sum(x.bit_count()*w for x,w in zip(parts,weights,strict=True))


def forecast(n,s,log,read,code):
    u = (1<<n)-1
    mask,weights = code['policy']
    prior = n+1
    path = []
    while True:
        l,h = predict(u,log,s,code)
        parts = regions(u,s,l,h)
        score = rank(parts,weights)
        assert 0<=score<prior and (score==0)==(l==h)
        if not score:
            return l,path
        q = probe(parts,mask)
        assert all(x!=q for x,_ in log)
        y = read(q)
        path.append([l,h,score,q,y])
        log.append([q,y])
        prior = score
