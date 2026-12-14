"""Recompute the forecast by enumerating concrete worlds, not training bitsets.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_horizon.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to change how the next probe is chosen
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary set queries with a supplied two-error envelope
"""
from functools import cache
from sys import argv
from evidence import check,ident,source,seal
from check_tails import survivors
from unlabeled_meter import bit


@cache
def volume(k,credit):
    return sum(v.bit_count()<=credit for v in range(1<<k))


def split(seen,q,z):
    return tuple((s,d,t) for s,d,b in seen if (t:=b-int(z!=bit(s,q,d)))>=0)


def review(tree,seen,left,k):
    labels = {s for s,_,_ in seen}
    target = any(s.bit_count()<=2 for s in labels)
    mass = sum(volume(k,t) for s,d,t in seen)
    if isinstance(tree,int):
        check(tree==(next(iter(labels)) if len(labels)==1 else 0)
              and (not seen or tree or not k),'Broken terminal claim')
        solved = mass if tree else 0
        return int(not target or bool(tree)),solved if target else 0,solved,0
    q,l,r = tree
    check(k and len(labels)>1 and left>>q&1,'Invalid inquiry')
    children = [split(seen,q,z) for z in range(2)]
    check(sum(volume(k-1,t) for child in children for _,_,t in child)==mass,
          'Lost error sequence')
    a,b = [review(branch,child,left^(1<<q),k-1)
           for branch,child in zip((l,r),children,strict=True)]
    return min(a[0],b[0]),a[1]+b[1],a[2]+b[2],a[3]+b[3]-mass


def exact(seen,n,left,k):
    # Pure minimax. Worlds from two laws with the same support can share a
    # leaf. Different small supports need disjoint suffix strings. All large
    # supports may share refusal strings, so take their joint maximum lower bound.
    work = [0,0,0]
    def solve(rows,unused,h):
        work[0] += 1
        blocks = {}
        for s,_,t in rows:
            group = s if s.bit_count()<=2 else 0
            blocks[group] = max(blocks.get(group,0),volume(h,t))
        if len(blocks)<2:
            return True
        if sum(blocks.values())>1<<h:
            work[1] += 1
            return False
        tried = set()
        for q in range(1,(1<<n)-1):
            if not unused>>q&1:
                continue
            pattern = tuple(bit(s,q,d) for s,d,_ in rows)
            # Equal columns remain interchangeable on every subfamily.
            if pattern in tried:
                continue
            tried.add(pattern)
            work[2] += 1
            if all(solve(split(rows,q,z),unused^(1<<q),h-1) for z in (0,1)):
                return True
        return False
    return bool(solve(seen,left,k)),work


def validate(reader,n):
    from horizon_logic import Forecast,development,fixed,inherited,CONFLICT
    from fit_horizon import total,delta
    m,roots = development(reader,n)
    driver = Forecast(m)
    rules = [fixed(inherited(reader)),fixed(CONFLICT),reader[24]]
    examples = []
    rows = []
    for index,(history,state,left) in enumerate(roots):
        seen = survivors(n,history)
        check(left==m.allq^sum(1<<q for q,_ in history) and
              tuple(sum(1<<(2*s-2+d) for s,d,c in seen if c==j) for j in (2,1,0))==state,
              'Wrong development state')
        j = int(2*sum(s.bit_count()<=2 for s,_,_ in seen)>=len(seen))
        for k in range(2,7):
            results = [driver.plan(rule,state,left,k) for rule in rules]
            check(results[2]==results[j],'Rule does not implement the predicted split')
            for r in results[:2]:
                check(review(r[-1],seen,left,k)==r[:4],'Incorrect forecast')
            rows.append([r[:4] for r in results])
            bits = [r[0] for r in results]
            if len(set(bits))>1:
                examples.append((index,k,bits))
    cols = list(zip(*rows,strict=True))
    return dict(n=n,count=len(roots),roots=ident(roots),totals=[total(c) for c in cols],
                differences=[delta(cols[-1],c) for c in cols[:2]],scores=ident(rows),
                cases=examples,work=driver.work)


def main(mode):
    from horizon_cold import current,NEW,STUDY
    from evidence import take
    _,reader = current()
    study = take('discover24.holo',STUDY)['event']['study']
    results = []
    for n in (6,7):
        item = validate(reader,n)
        print(n,item['totals'],item['differences'],flush=True)
        if n==6:
            check(ident(study['roots'])==item['roots'] and
                  list(item['totals'][2])==study['value'] and
                  item['differences']==study['differences'],'Changed development outcome')
        results.append(item)
    seal('validate24.holo',mode,dict(reader=NEW,results=results,
         inputs=source('horizon_audit.py','horizon_cold.py','horizon_logic.py',
                       'check_tails.py','unlabeled_meter.py')))


if __name__=='__main__':
    main(argv[1])
