"""Check every small Boolean preimage, forecast and the locked selection theorem.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_preimage.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invert learned sensor machines to construct separating questions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite fold machines, supplied ranking operators and two inversions
"""
from itertools import product
from random import Random
from sys import argv
from evidence import check,seal,source
from inverse_cold import NET,current
from law_devices import load,bit,PIN
from pair_language import machines,Fiber
from verify_reader import audit,theorem,read
from preimage_search import Driver,context
from fit_preimage import evaluate
from generation_controls import assess,remaining
from build_query import Bank

MODEL = '6936e2cb4edbbfbdb279de7da6a5579e1ad81ed15d60666a6b5a214bf8e4e430'
TRAIN = 'de5b287849251b044e52eb15f22dfa837ffe10d61ff565c5c80278f25f1d146d'
LAW = '0018cd4cf9b0f79551af7b9d08956385cbf71361e9739934fa0cebc46a7c3413'


def latest():
    return read(29,MODEL,NET)


def exhaust(reader,owner):
    bank = machines(reader)
    rng = Random(173944)
    stats = [0]*3
    for n in (3,4,5,8):
        full = (1<<n)-1
        for d,e in product(range(4),repeat=2):
            cases = product(range(1,full+1),repeat=2) if n<=4 else (
                (rng.randrange(1,full+1),rng.randrange(1,full+1)) for _ in range(12))
            for s,t in cases:
                used = set(rng.sample(range(1,full),rng.randrange(n+1)))
                legal = [(q,bit(owner,d,s,q)+2*bit(owner,e,t,q))
                         for q in range(1,full) if q not in used]
                for op in range(16):
                    f = Fiber(bank,n,(s,d,0),(t,e,0),op,used)
                    want = [q for q,w in legal if op>>w&1]
                    got = sorted(f.select(i) for i in range(f.size))
                    check(want==got,'Incomplete generated preimage')
                    stats[0] += 1
                    stats[1] += f.size
                    stats[2] += int(not f.size)
    return stats


def replay(reader,owner,study):
    counts = []
    for route,roots in enumerate(study['training']):
        total = [0]*5
        for n,k,log,rows in roots:
            seen = remaining(owner,[(s,d,2) for s in range(1,1<<n) for d in range(4)],log)
            m = Bank(reader,n,rows)
            check([list(x) for x in seen]==rows and route==context(m,k),'Invalid virtual root')
            used = set(dict(log))
            policy = Driver(reader,m,reader[29],k)
            ok,solved,negative,tree = evaluate(policy,m.start,used,k)
            a,b,c,d = assess(owner,seen,n,tree,used,k)
            check((ok,solved,negative)==(a,c,d),'Forecast disagreement')
            volume = sum(v.bit_count()<=r for _,_,r in seen for v in range(1<<k))
            for i,v in enumerate((a,1000000*c//volume,1000000*d//volume,
                                  -sum(policy.policy.work[:2]),-policy.counts[1])):
                total[i] += v
        check(total==study['choices'][route]['value'],'Wrong fit')
        counts.append(total)
    return counts


def main(mode):
    reader,event,stamp = audit(29,MODEL,TRAIN,NET,current)
    owner = load()
    counts = exhaust(reader,owner)
    replayed = replay(reader,owner,event['study'])
    record,guard = theorem('Preimage',LAW,['splitCount','unrank','distinct','noQuestion','persists'],
                           ('count l + j','count l * j'))
    print('preimage',counts,record['status'],stamp,flush=True)
    seal('rule29.holo',mode,dict(reader=MODEL,study=TRAIN,proof=record,lock=guard,audit=stamp,
         counts=counts,owner=PIN,replay=replayed,
         inputs=source('preimage_cold.py','law_devices.py','pair_language.py','verify_reader.py',
                       'preimage_search.py','fit_preimage.py','generation_controls.py')))


if __name__=='__main__':
    main(argv[1])
