"""Cross-check every fitted search tree and compare ranked endpoints with literal completion.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_regions.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, induce a question generator from a local separation bound
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two-law families selected by a supplied geometric test and at most two errors
"""
from itertools import product
from random import Random
from sys import argv
from evidence import check,source,seal
from loan_cold import current,NET
from verify_reader import read,theorem,audit
from law_devices import PIN,load
from generation_controls import assess,remaining
from build_query import Bank
from isolate_rivals import diagnose
from fit_preimage import evaluate
from region_questions import Local,edge

MODEL = 'c905c237bbdc55953f9500b70af611e8b520e2709b7036ffbb00a846c931f436'
TRAIN = '72c57714c0efdbd8a9a9c4e9e4ea68c5ea6b0dadab4f6a43dbff46f9d3b62a66'
LAW = 'b14d46d44aeb80d101777a962febb8d6d43b663c69416658431803ccefbd7f0e'


def latest():
    return read(33,MODEL,NET)


def literal():
    trials = 0
    rng = Random(71838923)
    for length in range(1,11):
        order = list(range(length))
        for _ in range(80):
            rng.shuffle(order)
            fixed = rng.randrange(min(2,length)+1)
            free = order[fixed:]
            base = sum(1<<j for j in order[:fixed] if rng.randrange(2))
            group = [base|sum(((rank>>i)&1)<<j for i,j in enumerate(free))
                     for rank in range(1<<len(free))]
            blocked = set(rng.sample(group,rng.randrange(len(group))))
            legal = [q for q in group if q not in blocked]
            for side in (0,1):
                check(edge(base,free,blocked,side)==legal[-side],'Incorrect free endpoint')
                trials += 1
    return trials


def main(mode):
    reader,event,stamp = audit(33,MODEL,TRAIN,NET,current)
    owner = load()
    record,lock = theorem('RegionRank',LAW,['openLeaf','menu'],('size \u2264 8','size \u2264 7'))
    tests = literal()
    study = event['study']
    total = [0]*4
    for n,log,rows in study['games']:
        seen = remaining(owner,[(s,d,2) for s in range(1,1<<n) for d in range(2)],log)
        check([list(x) for x in seen]==rows,'Incorrect practice family')
        used = set(dict(log))
        m = Bank(reader,n,seen)
        check(diagnose(m,4)['lower']==5,'Wrong curriculum')
        driver = Local(reader,m,reader[33],5)
        ok,solved,neg,tree = evaluate(driver,m.start,used,5)
        a,_,b,c = assess(owner,seen,n,tree,used,5)
        check((ok,solved,neg)==(a,b,c),'Failed literal score')
        mass = sum(i.bit_count()<=e for _,_,e in seen for i in range(32))
        item = [a,1000000*b//mass,-driver.work()[2],1000000*c//mass]
        total = [x+y for x,y in zip(total,item,strict=True)]
    code,value = max(study['results'],key=lambda x:x[1])
    check(total==value==study['value'] and code==reader[33],'Fitted ranking changed')
    print('verified',tests,total,record['status'],stamp,flush=True)
    seal('rule33.holo',mode,dict(reader=MODEL,study=TRAIN,audit=stamp,cases=tests,total=total,
         proof=record,lock=lock,owner=PIN,inputs=source('region_cold.py','region_questions.py',
         'generation_controls.py','verify_reader.py','law_devices.py','isolate_rivals.py')))


if __name__=='__main__':
    main(argv[1])
