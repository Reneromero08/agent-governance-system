"""Choose a coordinate projection and direction using only virtual prefixes.

FRAME: bridge
CONSTRUCTION INPUTS: abstract two-law game, trained observer and bounded rank operations
VERIFICATION INPUTS: all-reply transfer and independent raw device checks
CARRIER: catalytic_tape
REPRO: python -B run_regions.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, induce a question generator from a local separation bound
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two-law families selected by a supplied geometric test and at most two errors
"""
from itertools import product
from random import Random
from evidence import check,ident
from build_query import Bank,response
from isolate_rivals import diagnose
from fit_preimage import evaluate
from region_questions import Local
from capacity_grammar import prices


def develop(reader):
    rng = Random(184173071)
    games = []
    for i in range(20000):
        n = rng.randrange(6,9)
        s = sum(1<<j for j in rng.sample(range(n),2))
        d = rng.randrange(2)
        qs = rng.sample(range(1,(1<<n)-1),rng.randrange(n+1,n+6))
        log = [(q,response(reader,s,d,q)) for q in qs]
        rows = []
        for a in range(1,1<<n):
            for f in range(2):
                c = 2
                for q,z in log:
                    c -= int(int(bool(a&q) if f else (a&q)==a)!=z)
                    if c<0:
                        break
                else:
                    rows.append((a,f,c))
        m = Bank(reader,n,rows)
        cert = diagnose(m,4)
        if cert and cert['lower']==5:
            games.append((n,log,rows))
            if len(games)==48:
                return games,i+1
    raise ValueError(('Insufficient development roots',len(games)))


def learn(reader):
    cases,attempts = develop(reader)
    training = [(Bank(reader,n,rows),set(dict(log))) for n,log,rows in cases]
    summaries = []
    for program in product(range(4),range(6),range(3)):
        score = [0]*4
        for m,used in training:
            driver = Local(reader,m,program,5)
            ok,solved,neg,tree = evaluate(driver,m.start,used,5)
            mass = sum(w*x.bit_count() for w,x in zip(prices(m.rec,5)[1:],m.start,strict=True))
            item = [ok,1000000*solved//mass,-driver.work()[2],1000000*neg//mass]
            score = [x+y for x,y in zip(score,item,strict=True)]
        summaries.append((program,score))
    best,value = max(summaries,key=lambda x:x[1])
    print('games',attempts,len(cases),'learned',best,value,'first',summaries[0],flush=True)
    return list(best),dict(model=ident(reader),attempts=attempts,games=cases,results=summaries,value=value)
