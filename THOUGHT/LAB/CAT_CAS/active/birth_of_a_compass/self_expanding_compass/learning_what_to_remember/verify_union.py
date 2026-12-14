"""Reconstruct the states by direct enumeration and certify the late three-way obstruction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule
"""
from itertools import combinations
from sys import argv
from evidence import ROOT,check,digest,ident,take,seal,source
from inquiry_cold import latest,WEIGHTS
from why_open import SCORE
from certify import proof,extract_locked_skeleton,verify_repair_preserves_lock

WHY = '0dcd5ae7a5ab0f3cb350b12141b233747277427762ff5862308b8f691dc04cde'
LAW = 'e249be3396ff8919db012eb6f066985f9ce95f870f3e2146c8b43b69389930cb'


def reply(s,d,q):
    return int(bool(q&s) if d else (q&s)==s)


def tail(seen,q,z):
    return [(s,d,left-int(z!=reply(s,d,q))) for s,d,left in seen
            if left or z==reply(s,d,q)]


def exact(seen,questions,k):
    outcomes = {s for s,_,_ in seen}
    if len(outcomes)<=1:
        return next(iter(outcomes),0)
    if not any(s.bit_count()<=2 for s in outcomes):
        return 0
    if not k:
        return None
    for (s,d,f),(a,b,g) in combinations(seen,2):
        if s!=a and min(s.bit_count(),a.bit_count())<=2 and f+g>=k:
            return None
    tried = set()
    for q in questions:
        word = tuple(reply(s,d,q) for s,d,_ in seen)
        if word in tried:
            continue
        tried.add(word)
        left = [x for x in questions if x!=q]
        plan = [q]
        for z in (0,1):
            child = exact(tail(seen,q,z),left,k-1)
            if child is None:
                break
            plan.append(child)
        if len(plan)==3:
            return plan
    return None


def test_tree(seen,queries,k,plan):
    if type(plan)==int:
        check(all((s==plan if plan else s.bit_count()>2) for s,_,_ in seen),'Bad leaf')
        return 1
    q,a,b = plan
    check(k>0 and q in queries,'Repeated probe or overspend')
    return sum(test_tree(tail(seen,q,z),queries-{q},k-1,child)
               for z,child in enumerate((a,b)))


def check_prefix(n,item,rows):
    past = item['prefix']
    k = item['remaining']
    check(past==rows[item['leaf']][0][:len(past)] and len(past)+k==n+5,'Bad history')
    allq = list(range(1,(1<<n)-1))
    left = [q for q in allq if q not in {m for m,_ in past}]
    seen = []
    for s in range(1,1<<n):
        for d in (0,1):
            bad = sum(reply(s,d,q)!=z for q,z in past)
            if bad<=1:
                seen.append((s,d,1-bad))
    pair_checks = []
    for x,y in combinations(seen,2):
        s,d,f = x
        a,b,g = y
        if s==a or min(s.bit_count(),a.bit_count())>2:
            continue
        split = [q for q in left if reply(s,d,q)!=reply(a,b,q)]
        count = 1+f+g
        check(count<=min(len(split),k),'Pair itself impossible at this prefix')
        pair_checks.append((x,y,split[:count]))
    witnesses = []
    for (a,d,f),(b,e,g) in combinations(seen,2):
        c = a|b
        if (not f and not g and d==e and max(a.bit_count(),b.bit_count())<=2
                and c not in (a,b) and (c,d,k-1) in seen):
            goals = [set(),set()]
            for q in allq:
                x,y,z = [reply(s,d,q) for s in (a,b,c)]
                check(z==(x|y if d else x&y) and z in (x,y),'Union law')
                if q in left:
                    if z!=x:
                        goals[0].add(q)
                    if z!=y:
                        goals[1].add(q)
            check(not goals[0]&goals[1] and min(map(len,goals))>=k,'No individual control')
            witnesses.append((a,b,c,d,[len(x) for x in goals]))
    check(witnesses and exact(seen,left,k) is None,'No joint obstruction')
    extra = exact(seen,left,k+1)
    leaves = test_tree(seen,set(left),k+1,extra) if extra is not None else 0
    print(n,item['leaf'],k,len(seen),len(pair_checks),witnesses,leaves,flush=True)
    return dict(n=n,index=item['leaf'],prefix=past,k=k,seen=seen,pairs=pair_checks,
                triples=witnesses,extra=extra,leaves=leaves)


def main(mode):
    _,reader = latest()
    check(reader[20][:2]==[4,6] and reader[22]==[1,2,2,0],'Other laws')
    data = take('score23.holo',SCORE)
    why = take('why23.holo',WHY)
    check(why['study']==SCORE and data['model']==WEIGHTS,'Different cold reader')
    tests = []
    for t in data['exhaustive']:
        if t['arm']!='learned':
            continue
        for item in why['results'][str(t['n'])]['misses']:
            tests.append(check_prefix(t['n'],item,t['history']))
    path = ROOT/'UnionTrap.lean'
    body = path.read_text()
    skeleton,guard = extract_locked_skeleton(body)
    check(digest(path.read_bytes())==LAW and skeleton.count('PROOF_SLOT:')==5 and
          verify_repair_preserves_lock(skeleton,body)[0] and not
          verify_repair_preserves_lock(skeleton,body.replace('k+1','k+2'))[0],'Law lock')
    required = ['UnionTrap.'+k for k in ('unionReply','budget','mimic','collision','impossible')]
    proved = proof(path,required)
    check(proved['status']=='lean_kernel_verified' and proved['sha256']==LAW,'Unverified')
    print('late',len(tests),sum(len(t['pairs']) for t in tests),
          sum(bool(t['extra']) for t in tests),proved['status'],flush=True)
    # The first verification used a Unicode comparison in the negative
    # test. Preserve that receipt and independently replay all results.
    original = '405584c98797084e79ca6afbd5e8bb8067166bf7b68a64ae8d15fa1e4ea43cf4'
    earlier = take('union23.holo',original)
    facts = dict(base=WHY,observations=tests,lock=guard,proof=proved)
    check(all(ident(earlier[k])==ident(v) for k,v in facts.items()),'Historical drift')
    seal('joint23.holo',mode,dict(**facts,first=original,
         inputs=source('verify_union.py','why_open.py','UnionTrap.lean')))


if __name__=='__main__':
    main(argv[1])
