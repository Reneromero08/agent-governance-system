"""Check the learned decoder, including every observed word at three sizes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inverse.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate possible worlds by inverting learned sensor invariants
BRANCH_STATUS: OPEN
OFF_MOONSHOT: equivariant binary probes, fixed sensor, two inversions
"""
from sys import argv
from evidence import check,ident,seal,source
from generation_cold import latest,MODEL
from law_devices import load,bit,PIN
from inverse_language import opening,infer,recover_family
from verify_reader import audit,theorem,read

NET = '4fb7c33c5f7da214e8a17a9d5f6af57e65d5fff36889cedbb732a8cf908a9d00'
TRAIN = '2842a59a083196a09a9e22a568fb908feb33e689b1bbd499fcbc80ff5ebca20d'
LAW = 'fcec35e76595b1f1353ba37497c271f08eede513b1455b1d546f81a49ab7ef71'


def current():
    return read(28,NET,MODEL)


def exhaust(reader,owner,n):
    probes = opening(n,reader[28])
    check(len(set(probes))==len(probes)==2*n,'Repeated coordinate')
    rows = [(s,d,sum(bit(owner,d,s,q)<<j for j,q in enumerate(probes)))
            for s in range(1,1<<n) for d in range(4)]
    sizes = []
    for word in range(1<<(2*n)):
        log = [(q,word>>j&1) for j,q in enumerate(probes)]
        seen,effort = recover_family(reader,n,log)
        full = [(s,d,2-(word^w).bit_count()) for s,d,w in rows if (word^w).bit_count()<=2]
        check(seen==full and effort['generated']==4*(1+n+n*(n-1)//2),'Lost explanation')
        sizes.append(len(full))
    return [n,len(sizes),sum(sizes),sum(i==0 for i in sizes),max(sizes),ident(sizes)]


def main(mode):
    reader,event,stamp = audit(28,NET,TRAIN,MODEL,latest)
    check(reader[28]==[3,3,10,10,10] and reader[20][:2]==[4,6]
          and reader[26]==[2,2,6,0,3,2,202,2],'Other proof conditions')
    owner = load()
    # A single-state sensor and a constant truth table cannot encode membership.
    for constant in (0,7,((0,0),0),((0,0),1)):
        check(infer([constant])[0] is None,'Fabricated decoder')
    for d,candidates in enumerate(event['study']['candidates']):
        accepted = []
        for code in range(16):
            if all((code>>(bit(owner,d,s,1)+2*bit(owner,d,s,62)))&1==s&1
                   for s in range(1,64)):
                accepted.append(code)
        check(accepted==candidates,'Inexact machine closure')
    counts = [exhaust(reader,owner,n) for n in (3,4,5)]
    record,guard = theorem('Inverse',LAW,['invert','localBound','generate','exactFilter'],
                           ('spent xs + cost','spent xs * cost'))
    print('inverse',counts,record['status'],stamp,flush=True)
    seal('rule28.holo',mode,dict(reader=NET,study=TRAIN,proof=record,lock=guard,audit=stamp,
         words=counts,owner=PIN,controls=4,
         inputs=source('inverse_cold.py','law_devices.py','inverse_language.py','verify_reader.py')))


if __name__=='__main__':
    main(argv[1])
