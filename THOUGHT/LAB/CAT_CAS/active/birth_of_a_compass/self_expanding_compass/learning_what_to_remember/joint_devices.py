"""Score fixed five-question plans against an independent binary sensor.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_joint_moves.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise a coordinate model with experimentally invisible joint changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary observation systems, supplied group oracle and linear projection language
"""
from hashlib import sha256
from itertools import combinations
from random import Random
from sys import argv
from evidence import check,source,seal,ident
from joint_cold import latest,MODEL
from joint_questions import propose
from joint_changes import directions,disturb
from law_devices import load,PIN,bit,device

ERRORS = [p for d in (0,1,2) for p in combinations(range(5),d)]


def fixtures():
    for n in (16,32,64,128):
        for style in ('parity','mixed','saturated'):
            for i in range(8):
                seed = 38509817+1500*n+100*i+len(style)
                rng = Random(seed)
                def draw(k):
                    return sum(1<<j for j in rng.sample(range(n),k))
                if style=='saturated':
                    bank = [(1<<j,j%4) for j in range(n)]
                elif style=='mixed':
                    bank = [(rng.randrange(1,1<<n),2) for _ in range(4)]
                    bank += [(draw(2),3)]+[(draw(3),d) for d in (0,1,3)]
                else:
                    bank = [(rng.randrange(1,1<<n),2) for _ in range(8)]
                # Resample only the requested cut if it has no opposite side.
                count = 0
                while True:
                    count += 1
                    target = rng.randrange(1,(1<<n)-1)
                    labels = []
                    for s,d in bank:
                        k = (s&target).bit_count()
                        labels.append((k==s.bit_count(),k>0,k%2==1,k==1)[d])
                    if len(set(labels))==2:
                        break
                yield dict(n=n,style=style,i=i,seed=seed,bank=bank,target=target,draws=count)


def check_directions(n,bank,rows):
    count = 0
    for vector in directions(rows,(1<<n)-1):
        for s,rule in bank:
            # A fixed translation induces all choices on just the
            # affected mask. Check the exact attainable hit counts
            # before and after the flip, without expanding 2^n states.
            overlap = (s&vector).bit_count()
            if not overlap:
                continue
            width = s.bit_count()
            def vote(t):
                return (t==width,t>0,t%2==1,t==1)[rule]
            for j in range(overlap+1):
                for k in range(width-overlap+1):
                    check(vote(j+k)==vote(overlap-j+k),'Incorrect move')
        count += 1
    return count


def check_plan(owner,f,qs):
    check(qs[0]==f['target'] and 1<=len(qs)<=5 and len(set(qs))==len(qs)
          and all(0<q<(1<<f['n'])-1 for q in qs),'Invalid or repeated question')
    words = [sum(bit(owner,d,s,q)<<j for j,q in enumerate(qs)) for s,d in f['bank']]
    a,b = {w for w in words if w&1},{w for w in words if not w&1}
    check(a and b,'Trivial split')
    distance = min((u^v).bit_count() for u in a for v in b)
    return dict(distance=distance,complete=distance==5,words=words)


def physical(owner,f,qs):
    # Determine the decoding table for all 32 possible transcripts
    # before acquiring any data from a particular choice of world.
    table = {}
    for s,d in f['bank']:
        line = sum(bit(owner,d,s,q)<<j for j,q in enumerate(qs))
        for changes in ERRORS:
            seen = line^sum(1<<j for j in changes)
            check(table.setdefault(seen,line&1)==line&1,'Ambiguous yes/no demand')
    check(len(table)==32 and all(v==int(w.bit_count()>=3) for w,v in table.items()),
          'Different reply code')
    bills = sha256()
    runs = 0
    for i,(s,d) in enumerate(f['bank']):
        for j,changes in enumerate(ERRORS):
            ask,done = device(owner,f['n'],s,d,changes,f['seed']+10000*i+19*j,5)
            log = [(q,ask(q)) for q in qs]
            claim = int(sum(z for q,z in log)>=3)
            receipt = done()
            check(claim==bit(owner,d,s,f['target']) and
                  len(log)==receipt['issued']==receipt['disturbed']==5 and receipt['pre']==receipt['post'],
                  'Incorrect or unrestored paid schedule')
            bills.update(ident([log,receipt,claim]).encode())
            runs += 1
    return [runs,bills.hexdigest()]


def trial(reader,owner,f):
    n,bank,target = f['n'],f['bank'],f['target']
    plan = propose(reader,n,bank,target,f['seed'])
    grades = {k:check_plan(owner,f,v) for k,v in plan['lists'].items()}
    count = check_directions(n,bank,plan['model']['rows'])
    if f['style']=='saturated':
        check(not any(v['complete'] for v in grades.values()),'Impossible singleton split')
    for method in ('learned','direct','coordinates','sample'):
        check(grades[method]['complete']==(len(plan['lists'][method])==5),'Invalid claim')
    paid = [0,None]
    if grades['learned']['complete']:
        qs = plan['lists']['learned']
        for q in qs[1:]:
            check(disturb(n,target,q^target,lambda x:x)==q,'Incorrect generated question')
        paid = physical(owner,f,qs)
    return dict(fixture=f,plan=plan,grades=grades,moves=count,paid=paid)


def main(mode):
    _,reader = latest()
    owner = load()
    records = []
    for f in fixtures():
        records.append(trial(reader,owner,f))
        if f['i']==7:
            group = records[-8:]
            print('panel',f['n'],f['style'],
                  {k:sum(p['grades'][k]['complete'] for p in group) for k in group[0]['grades']},
                  sum(p['paid'][0] for p in group),flush=True)
    seal('cuts35.holo',mode,dict(records=records,reader=MODEL,owner=PIN,
         inputs=source('JOINT_TRANSFER.md','joint_devices.py','joint_questions.py','joint_changes.py',
                       'joint_cold.py','law_devices.py','meter.py','support_probe.py','projected_machine.py')))


if __name__=='__main__':
    main(argv[1])
