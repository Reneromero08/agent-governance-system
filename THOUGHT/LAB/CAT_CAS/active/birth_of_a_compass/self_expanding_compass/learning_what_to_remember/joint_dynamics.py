"""Apply the fitted rule to new disguised reversible dynamics and static controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_joint_moves.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise a coordinate model with experimentally invisible joint changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary observation systems, supplied group oracle and linear projection language
"""
from random import Random
from sys import argv
from evidence import check,source,seal
from joint_cold import latest,MODEL,exact,literal
from joint_changes import Table,refine,read,directions,eliminate,pivot,disturb


def hidden(n,i):
    rng = Random(6044553+53*n+i)
    styles = ('affine','nonlinear','static')
    style = styles[i%3]
    if style=='static':
        sensors = [(rng.randrange(1,1<<n),rng.randrange(4)) for _ in range(4)]
        return style,Table(n,literal(n,sensors,rng.randrange(16)),list(range(1<<n)))
    count = rng.randrange(2,n-1)
    mask = (1<<count)-1
    salt = rng.randrange(1<<n)
    operations = [rng.sample(range(n),2) for _ in range(n*6)]
    def change(x):
        for a,b in operations:
            x ^= ((x>>a)&1)<<b
        return x^salt
    perm = [change(x) for x in range(1<<n)]
    inverse = {v:i for i,v in enumerate(perm)}
    check(len(perm)==len(inverse),'Noninvertible coding')
    def update(x):
        tail = ((x>>count)+1)%(1<<(n-count))
        head = ((x&mask)>>1)|((x&1)<<(count-1))
        return inverse[(tail<<count)|head]
    out = [(x&1) if style=='affine' else int(x&3==3) for x in perm]
    return style,Table(n,out,[update(x) for x in perm])


def direct(t):
    # Linearize all immediate sensors and projected transitions at zero.
    # Certify before use. If false, retain the original coordinate space.
    rows = ()
    calls = 0
    while True:
        before = rows
        root = t.point(before,0)
        pairs = [t.point(before,1<<j)^root for j in range(t.n)]
        calls += t.n+1
        for k in range(max(pairs).bit_length()):
            vec = sum(((v>>k)&1)<<i for i,v in enumerate(pairs))
            for row in rows:
                if vec&pivot(row):
                    vec ^= row
            if vec:
                rows = eliminate(rows,vec)
        if before==rows:
            break
    valid = all(t.challenge(rows,d) is None for d in directions(rows,(1<<t.n)-1))
    return dict(rows=list(rows),valid=valid,points=calls)


def trial(reader,n,i):
    style,t = hidden(n,i)
    def run(code):
        return refine(n,code,reader[34],t.group,t.point,t.challenge)
    model = run(reader[35])
    ablated = run(None)
    expected = exact(t.out,t.next,model)
    check(exact(t.out,t.next,ablated)['behavior']==expected['behavior'],'Different reference')
    shortcut = direct(t)
    if shortcut['valid']:
        exact(t.out,t.next,shortcut)
    # Retain the first pair where immediate outputs alone would lose
    # the successor distinction on the actual table.
    witnesses = []
    for x in t.states:
        for y in range(x):
            if t.out[x]==t.out[y] and t.out[t.next[x]]!=t.out[t.next[y]]:
                witnesses.append([x,y])
                break
        if witnesses:
            break
    moves = list(directions(model['rows'],(1<<n)-1))
    for j,d in enumerate(moves):
        x = (53*j+71*i)%len(t.out)
        check(disturb(n,x,d,lambda y:t.point(model['rows'],y))==t.point(model['rows'],x),
              'Wrong generated move')
    return dict(n=n,i=i,kind=style,model=model,disabled=ablated,exact=expected,
                direct=shortcut,immediate=witnesses,loans=len(moves),out=t.out,next=t.next)


def summarize(group):
    def rank(r):
        return len(r['model']['rows'])
    def prior(r):
        return r['model']['support']['mask'].bit_count()
    return dict(cases=len(group),coordinates=sum(map(prior,group)),learned=sum(map(rank,group)),
                disabled=sum(len(r['disabled']['rows']) for r in group),
                direct=sum(len(r['direct']['rows']) if r['direct']['valid'] else prior(r) for r in group),
                direct_invalid=sum(not r['direct']['valid'] for r in group),
                smaller=sum(rank(r)<prior(r) for r in group),
                best_linear=sum((1<<rank(r))*r['exact']['periods']==1<<r['n'] for r in group),
                best_any=sum(1<<rank(r)==r['exact']['behavior'] for r in group),
                immediate_loss=sum(bool(r['immediate']) for r in group))


def main(mode):
    _,reader = latest()
    records = [trial(reader,n,i) for n in range(6,10) for i in range(12)]
    totals = {k:summarize([r for r in records if r['kind']==k])
              for k in ('affine','nonlinear','static')}
    print('dynamics',totals,flush=True)
    seal('dynamics35.holo',mode,dict(reader=MODEL,totals=totals,records=records,
         inputs=source('JOINT_TRANSFER.md','joint_dynamics.py','joint_changes.py','joint_cold.py',
                       'support_probe.py','projected_machine.py')))


if __name__=='__main__':
    main(argv[1])
