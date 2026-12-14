"""Audit the installed program, its virtual trials, and the abstract inspection bound.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_union.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, combine independent generators by searching for counterexamples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: three supplied proposal procedures and a bounded two-error game
"""
from sys import argv
from evidence import check,seal,source,ident
from authority_cold import current,NET
from verify_reader import read,theorem,audit
from combine_queries import Strategy,dispatch,external,WAVE
from fit_preimage import evaluate
from law_devices import load,PIN
from generation_controls import remaining,assess
from build_query import Bank
from capacity_cold import literal

MODEL = '722e6807a97cb433494e193470e5ea581d6fcdbad08befe16b8e9fe30c6be4e8'
TRAIN = 'fc8b02ca569d783ec48a453ed212adb4c91350c246384f6d5bfcea0ffc029b3a'
LAW = 'fe665463c5c15f47a50f6205f437c97335ace10b543639c1547fdca711b0947e'


def latest():
    return read(31,MODEL,NET)


def witness(owner,seen,k,tree,ok,path):
    check(bool(ok)==(path is None),'Wrong inspection')
    if path is None:
        return
    for q,z in path:
        check(k and z in (0,1) and isinstance(tree,list) and tree[0]==q,'Wrong counterexample')
        tree = tree[1+z]
        seen = remaining(owner,seen,[(q,z)])
        k -= 1
    labels = {s for s,d,r in seen}
    check(len(labels)>1 and any(s.bit_count()<=2 for s in labels)
          and literal(seen,k)>2**k,'No capacity obstruction')


def verify(owner,wave,reader,study):
    total = [0]*6
    for (n,k,log,rows),plans in zip(study['roots'],study['simulations'],strict=True):
        seen = remaining(owner,[(a,d,2) for a in range(1,1<<n) for d in range(4)],log)
        check([list(x) for x in seen]==rows,'Different initial family')
        m = Bank(reader,n,seen)
        used = set(dict(log))
        pick,bills = dispatch(reader,wave,m,used,k,reader[31])
        for arm,(ok,solved,neg,cost,stamp,path) in enumerate(plans):
            driver = Strategy(reader,wave,m,arm,k)
            tree = evaluate(driver,m.start,used,k)[-1]
            a,_,c,d = assess(owner,seen,n,tree,used,k)
            check((a,c,d,ident(tree))==(ok,solved,neg,stamp),'Changed simulation')
            witness(owner,seen,k,tree,a,path)
        for arm,path,cost in bills:
            check([cost,path]==plans[arm][3::2],'Different preview')
        ok,solved,neg = plans[pick][:3]
        check(ok==max(p[0] for p in plans),'Missed union')
        mass = sum(i.bit_count()<=r for _,_,r in seen for i in range(1<<k))
        item = [ok,1000000*solved//mass,-sum(sum(b[2][1:3]) for b in bills),
                -sum(b[2][0] for b in bills),-len(bills),1000000*neg//mass]
        total = [x+y for x,y in zip(total,item,strict=True)]
    check(total==study['value'],'Different value')
    return total


def main(mode):
    reader,event,stamp = audit(31,MODEL,TRAIN,NET,current)
    _,wave = external()
    check(reader[31]==[0,0,2,2,1] and event['owner']==WAVE,'Wrong rule')
    total = verify(load(),wave,reader,event['study'])
    record,guard = theorem('UnionRule',LAW,['union','limit','both'],
                           ('if a then a','if a then b'))
    print('verified',total,record['status'],stamp,flush=True)
    seal('rule31.holo',mode,dict(reader=MODEL,study=TRAIN,audit=stamp,owner=PIN,
         proof=record,lock=guard,total=total,inputs=source('union_cold.py','verify_reader.py',
         'capacity_cold.py','law_devices.py','combine_queries.py','generation_controls.py')))


if __name__=='__main__':
    main(argv[1])
