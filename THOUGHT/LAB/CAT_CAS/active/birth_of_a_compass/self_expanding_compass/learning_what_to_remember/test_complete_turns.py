"""Regression, fresh clocks and misleading first observations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B test_complete_turns.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to expand an inherited family of invisible actions by composition
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paired binary registers with supplied arithmetic and an exact counterexample interface
"""
from random import Random
from evidence import take,check
from turn_cold import latest,MODEL
from turn_clocks import borrow
from joint_changes import Table
from complete_turns import solve

PRIOR = '3b7a81079523a6b18309cd60f1073ec4eb1da8abebb65b9af7252b96cb412443'


def machine(t,k,a,c,b,labels):
    n,m = 1 << (t+k),1 << t
    states = range(n*m)
    out = [labels[((s % n >> k)+a*(s//n))%m] for s in states]
    nxt = [n*(s//n)+(b*(s % n)+c)%n for s in states]
    return Table(2*t+k,out,nxt)


def test_plan(reader,table,width,expected):
    n,m = 1 << width,1 << (table.n-width)
    answer = solve(reader,table,width)
    plan = answer['plan']
    check(plan is not None,'Missing start')
    dx,dy = plan['generator']
    obtained = {((r*dx)%n,(r*dy)%m) for r in range(max(n,m))}
    check(obtained==expected and len(obtained)==plan['size'],'Different family')
    check(answer['extra_points']<=table.n,'Too many starting probes')
    # Check the whole ordered trajectory independently on each initial state.
    for state in table.states:
        u,v = state%n,state//n
        z = (u+dx)%n+n*((v+dy)%m)
        w = table.next[state]
        check(table.out[state]==table.out[z] and
              table.next[z]==(w%n+dx)%n+n*((w//n+dy)%m),'Changed future')
    def observed(x,y):
        check(table.out[x+n*y]==table.out[-1],'Loan changed output')
    borrow((n,m),(dx,dy),(n-1,m-1),observed)
    return answer


def main():
    _,reader = latest()
    panel = take('turns36.holo',PRIOR)
    check(panel['reader']==MODEL,'Reader drift')
    rescued = kept = probes = 0
    for item in panel['small']:
        t,k = item['t'],item['k']
        table = machine(t,k,*item['params'],item['labels'])
        result = test_plan(reader,table,t+k,set(map(tuple,item['exact'])))
        old = item['trial']['from_reader']['plan']
        if old is None:
            rescued += 1
            probes += result['extra_points']
        else:
            check(old==result['plan'] and not result['extra_points'],'Changed previous plan')
            kept += 1
    check((kept,rescued)==(30,18),'Unexpected regression count')
    print('original preserved',kept,'missing recovered',rescued,'additional points',probes,flush=True)
    rng = Random(3729053)
    fresh = negative = 0
    for t in (2,3,4,5,6):
        for k in (0,1,2):
            m,n = 1<<t,1<<(t+k)
            labels = list(range(m))
            rng.shuffle(labels)
            a,c = rng.randrange(1,m,2),rng.randrange(1,n,2)
            for b in (1,3):
                table = machine(t,k,a,c,b,labels)
                expected = {(((-a*j)%m)<<k,j) for j in range(m) if (b-1)*j%m==0}
                test_plan(reader,table,t+k,expected)
                fresh += 1
            # One successor now has two preimages. A translation commuting
            # with this transition must fix it, although outputs are unchanged.
            table = machine(t,k,a,c,1,labels)
            nxt = list(table.next)
            nxt[0] = nxt[1]
            decoy = Table(table.n,table.out,nxt)
            result = solve(reader,decoy,t+k)
            check(result['plan'] is None and result['checks']>0,'Accepted a false seed')
            negative += 1
    print('fresh exact',fresh,'invalid starts refused',negative,flush=True)


if __name__=='__main__':
    main()
