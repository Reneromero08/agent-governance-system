"""Verify the decision boundary, protected paths, and prior reader retention.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_authority.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when changing question generators preserves a guarantee
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied arithmetic and strategy language with two inversions
"""
from sys import argv
from evidence import check,seal,source
from preimage_cold import MODEL,latest
from verify_reader import audit,theorem,read
from law_devices import load,PIN
from generation_controls import forecast,assess,remaining
from build_query import Bank
from fit_preimage import evaluate
from change_generator import Switch

NET = '0d222f8625830b467b137e58a9bbc3a0d98c39c0c71f9a051c31ca1d6f4ea28a'
TRAIN = '55e2fd6c6674d05b6de3bd37b98fa41606e8223b8717a92850bb127f5fa84375'
LAW = '7fc7d1e78a84813377d61e073098182c5551f88a8e0b4174c15c8774aa73ed11'


def current():
    return read(30,NET,MODEL)


def lockstep(owner,seen,before,after):
    if not any(s.bit_count()<=2 for s,d,t in seen):
        return 0
    if isinstance(before,int):
        check(before==after,'Terminal changed')
        return 1
    check(isinstance(after,list) and before[0]==after[0],'Lost small-target path')
    return 1+sum(lockstep(owner,remaining(owner,seen,[(before[0],z)]),before[1+z],after[1+z])
                 for z in (0,1))


def verify(owner,reader,study):
    total = [0]*5
    protected = 0
    for pool in study['roots']:
        for n,k,log,rows in pool:
            seen = remaining(owner,[(a,d,2) for a in range(1,1<<n) for d in range(4)],log)
            check([list(x) for x in seen]==rows,'Virtual opening mismatch')
            m = Bank(reader,n,rows)
            used = set(dict(log))
            driver = Switch(reader,m,reader[30],k)
            ok,solved,neg,tree = evaluate(driver,m.start,used,k)
            ref,_ = forecast(m,reader[27],used,k,'learned')
            a,b,c,d = assess(owner,seen,n,tree,used,k)
            check(ref[0]==a and (a,c,d)==(ok,solved,neg),'Guarantee drift or simulator error')
            protected += lockstep(owner,seen,ref[-1],tree)
            volume = sum(v.bit_count()<=r for _,_,r in seen for v in range(1<<k))
            vals = [a,1000000*c//volume,1000000*d//volume,-sum(driver.cost[:2]),-driver.counts[1]]
            total = [x+y for x,y in zip(total,vals,strict=True)]
    check(total==study['value'],'Selection mismatch')
    return dict(protected=protected,total=total)


def main(mode):
    reader,event,stamp = audit(30,NET,TRAIN,MODEL,latest)
    check(reader[30]==[3,1,0,0,0,1,2,0] and reader[29][8:]==[6,4,0,0]
          and reader[25][5]==3,'Different proof conditions')
    report = verify(load(),reader,event['study'])
    record,guard = theorem('Authority',LAW,['locked','keep','release','trace'],
                           ('if has then 0 else 2','if has then 2 else 0'))
    print('authority',report,record['status'],stamp,flush=True)
    seal('rule30.holo',mode,dict(reader=NET,study=TRAIN,proof=record,lock=guard,audit=stamp,
         cases=report,owner=PIN,inputs=source('authority_cold.py','verify_reader.py',
         'change_generator.py','induce_authority.py','generation_controls.py','law_devices.py')))


if __name__=='__main__':
    main(argv[1])
