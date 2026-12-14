"""Exact small clocks, boolean wide service and direct controls for nested moves.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_turns.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to expand an inherited family of invisible actions by composition
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paired binary registers with supplied arithmetic and an exact counterexample interface
"""
from random import Random
from evidence import check,take
from joint_changes import Table
from turn_program import add,order,initial,grow

SIX = '8e47333f81239edc7c6a11c2580ecc11bfa8392291acb8b9dc96ee5b3a882478'


def replay(reader):
    obs = take('phase_six.holo',SIX)
    check(obs['relation']['joint'] and obs['relation']['learned']['rows'],'Missing shifts')
    mask,turn = (1<<18)-1,4
    raw, = obs['relation']['joint']
    seed = raw&mask,raw>>32
    def accepts(d):
        return not ((d[0]+(d[1]<<16))&mask)
    learned = grow(reader[36],(mask+1,turn),seed,accepts)
    simple = grow([reader[36][0]&15],(mask+1,turn),seed,accepts)
    # Check each member, including every graph initialization already stored.
    moves = [add((0,0),learned['generator'],(mask+1,turn),i) for i in range(learned['size'])]
    check(len(set(moves))==len(moves),'Repeated move')
    for p in obs['panels']:
        for run in p['trials']:
            x = run['turns']['base'][0]
            for dx,dp in moves:
                check((x+dx+(dp<<16))&mask==x&mask,'Changed sampler')
    return dict(receipt=SIX,start=seed,learned=learned,disabled=simple,moves=moves)


def make(t,k,i,broken):
    seed = 38134782+4993*t+31*k+i
    rng = Random(seed)
    m,step = 1<<t,1<<k
    n = m*step
    beta = rng.randrange(1,m,2)
    inc = rng.randrange(1,n,2)
    rate = 3 if broken else 1
    return seed,(n,m),(beta,inc,rate),rng


def small(reader,t,k,i,broken):
    seed,(n,m),(a,c,b),rng = make(t,k,i,broken)
    labels = list(range(m))
    rng.shuffle(labels)
    out = [labels[((x>>k)+a*y)%m] for y in range(m) for x in range(n)]
    nxt = [y*n+(b*x+c)%n for y in range(m) for x in range(n)]
    table = Table(2*t+k,out,nxt)
    pair,history = initial(reader,table,t+k)
    def shift(z,d):
        return (z%n+d[0])%n+n*((z//n+d[1])%m)
    # A sufficient check. The independent grader below does not require
    # commutation and looks directly at all present and next readings.
    def verify(d):
        nonlocal loop
        for x in table.states:
            y = shift(x,d)
            loop += 1
            if out[y]!=out[x] or nxt[y]!=shift(nxt[x],d):
                return False
        return True
    ref = n//2,m//2
    trial = {}
    for arm,start in (('from_reader',pair),('given',ref)):
        loop = 0
        item = None
        if start is not None and verify(start):
            item = grow(reader[36],(n,m),start,verify)
        trial[arm] = dict(start=start,plan=item,visits=loop)
    # Every orbit element must pass this exhaustive necessary test. A
    # candidate attaining the bound and commuting is a complete solution.
    choices = []
    for z in table.states:
        if out[z]!=out[0] or out[nxt[z]]!=out[nxt[0]]:
            continue
        d = z%n,z//n
        if all((out[x],out[nxt[x]])==(out[shift(x,d)],out[nxt[shift(x,d)]]) for x in table.states):
            choices.append(d)
    direct = ref if broken else ((-a<<k)%n,1)
    def members(d):
        return {((d[0]*r)%n,(d[1]*r)%m) for r in range(n)}
    check(set(choices)==members(direct) and verify(direct),'Mismatch at exact upper bound')
    for row in trial.values():
        if row['plan']:
            family = members(row['plan']['generator'])
            check(len(family)==row['plan']['size'] and family<=set(choices),'Invalid family')
    return dict(seed=seed,t=t,k=k,draw=i,broken=broken,history=history,trial=trial,
                params=[a,c,b],labels=labels,exact=choices)


def sample(t,k,cap,valid,rng):
    # Without replacement. The sampler already knows odd candidates
    # and the register widths. It never receives a slope or error size.
    size = 1<<(t-1)
    swaps = {}
    for j in range(min(size,cap)):
        pick = rng.randrange(size-j)
        val = swaps.get(pick,pick)
        swaps[pick] = swaps.get(size-j-1,size-j-1)
        if valid(((2*val+1)<<k,1)):
            return [True,j+1]
    return [False,min(cap,size)]


def binary(t,k,valid):
    # Strong prior. Assume a unique odd slope until the final certificate.
    guess = 1
    for j in range(1,t):
        unit = 1<<(t-j-1)
        if not valid(((guess<<k)*unit,unit)):
            guess += 1<<j
    return [valid((guess<<k,1)),t]


def borrow(moduli,move,inputs,check_equal):
    from hashlib import sha256
    lengths = [(m.bit_length()+6)//8 for m in moduli]
    a,b = inputs
    def pack(x,y):
        return x.to_bytes(lengths[0],'little')+y.to_bytes(lengths[1],'little')
    buf = bytearray(pack(a,b))
    pre = sha256(buf).digest()
    def shift(sign):
        x = int.from_bytes(buf[:lengths[0]],'little')
        y = int.from_bytes(buf[lengths[0]:],'little')
        buf[:] = pack((x+sign*move[0])%moduli[0],(y+sign*move[1])%moduli[1])
    shift(1)
    try:
        check_equal(int.from_bytes(buf[:lengths[0]],'little'),int.from_bytes(buf[lengths[0]:],'little'))
    finally:
        shift(-1)
        check(sha256(buf).digest()==pre,'Loan changed')


def wide(reader,t,i,broken):
    k = (i*13+t)%23
    seed,(n,m),(a,c,b),rng = make(t,k,i,broken)
    ref = (n//2,m//2)
    # Algebraic service for this family only. The policy gets one bit.
    def valid(d):
        dx,dy = d
        return (dx+((a*dy)<<k))%n==0 and ((b-1)*dx)%n==0
    check(valid(ref),'Invalid seed')
    plan = grow(reader[36],(n,m),ref,valid)
    simple = grow([reader[36][0]&15],(n,m),ref,valid)
    blind = sample(t,k,plan['calls'],valid,Random(seed+10000001))
    bit = binary(t,k,valid)
    direct = ref if broken else ((-a<<k)%n,1)
    check(valid(direct) and valid(plan['generator']) and valid(simple['generator']),'Illegal plan')
    dx,dy = plan['generator']
    check(order((dx,dy),(n,m))==plan['size'],'Order')
    tests = 0
    for r in [1,plan['size']-1]+[rng.randrange(plan['size']) for _ in range(10)]:
        x,y = rng.randrange(n),rng.randrange(m)
        def outputs(u,v):
            for _ in range(19):
                yield ((u>>k)+a*v)%m
                u = (b*u+c)%n
        def compare(u,v):
            check(list(outputs(u,v))==list(outputs(x,y)),'Trace mismatch')
        borrow((n,m),(r*dx,r*dy),(x,y),compare)
        tests += 1
    return dict(seed=seed,t=t,k=k,draw=i,broken=broken,params=[a,c,b],plan=plan,
                simple=[simple['size'],simple['calls']],blind=blind,binary=bit,
                direct=direct,exact=order(direct,(n,m)),loans=tests)
