"""Explain the two practice refusals independently of any search policy.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_regions.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, induce a question generator from a local separation bound
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two-law families selected by a supplied geometric test and at most two errors
"""
from sys import argv
from evidence import check,seal,source,take,ident
from region_cold import latest,MODEL,TRAIN
from region_questions import Local
from combine_queries import external,dispatch,WAVE,Strategy
from horizon_audit import exact
from law_devices import load,PIN
from build_query import Bank
from generation_controls import remaining
from capacity_cold import literal
from isolate_rivals import diagnose

STRESS = '37d7a2f13eb92e7be0eb5354c0de6a206e94d165ccb066958bd2021c35e349fb'


def obstruction(owner,n,rows,used,k):
    # For each available query give an adversarial reply that defeats
    # any remaining strategy. Keep every legal query, even duplicates
    # of the same prediction column. Empty list denotes capacity loss.
    if literal(rows,k)>1<<k:
        return []
    if not k or len({s if s.bit_count()<=2 else 0 for s,_,_ in rows})<2:
        return None
    certificate = []
    for q in range(1,(1<<n)-1):
        if q in used:
            continue
        for z in (0,1):
            child = remaining(owner,rows,[(q,z)])
            witness = obstruction(owner,n,child,used|{q},k-1)
            if witness is not None:
                certificate.append([q,z,witness])
                break
        else:
            return None
    return certificate


def verify(n,seen,used,k,certificate):
    if not certificate:
        return int(literal(seen,k)>1<<k)
    check(k and {q for q,z,w in certificate}==set(range(1,(1<<n)-1))-used,
          'Unexamined response')
    size = 1
    for q,z,sub in certificate:
        active = []
        for a,d,r in seen:
            expected = int((a&q)!=0 if d else (a&q)==a)
            t = r-int(expected!=z)
            if t>=0:
                active.append((a,d,t))
        count = verify(n,active,used|{q},k-1,sub)
        check(count and z in (0,1),'Incorrect rejection')
        size += count
    return size


def main(mode):
    _,reader = latest()
    owner = load()
    _,wave = external()
    history = take('order33.holo',STRESS)
    games = take('discover33.holo',TRAIN)['event']['study']['games']
    cases = []
    for i,_,direct,other in history['misses']:
        n,log,rows = games[i]
        used = set(dict(log))
        seen = remaining(owner,[(s,d,2) for s in range(1,1<<n) for d in range(2)],log)
        check(n==6 and [list(x) for x in seen]==rows,'Different witness')
        m = Bank(reader,n,seen)
        check(diagnose(m,4)['lower']==5,'Unexpected bound')
        # Evaluate the two unmodified controllers without access to
        # the proof, the exact answers or a list of available masks.
        attempts = []
        for k in (5,6):
            a,bills = dispatch(reader,wave,m,used,k,reader[31])
            def tree(driver):
                from fit_preimage import evaluate
                from generation_controls import assess
                result = evaluate(driver,m.start,used,k)
                t = result[-1]
                ok,_,solved,neg = assess(owner,seen,n,t,used,k)
                check((ok,solved,neg)==result[:3],'Wrong plan')
                return [ok,t,driver.work()]
            attempts.append(dict(k=k,pick=a,bills=bills,local=tree(Local(reader,m,reader[33],k)),
                                 prior=tree(Strategy(reader,wave,m,a,k))))
        check(ident(attempts[0]['local'][1])==direct[2] and
              ident(attempts[0]['prior'][1])==other[2],'Changed practice outcome')
        left = sum(1<<q for q in range(1,(1<<n)-1) if q not in used)
        exacts = [exact(seen,n,left,k) for k in (4,5,6)]
        cert = obstruction(owner,n,seen,used,5)
        check([t[0] for t in exacts]==[False,False,True] and cert is not None,
              'Unexpected exact boundary')
        size = verify(n,seen,used,5,cert)
        print(i,'nodes',size,'exact',exacts,'policies',
              [(x['k'],x['local'][0],x['prior'][0]) for x in attempts],flush=True)
        cases.append(dict(index=i,attempts=attempts,exact=exacts,obstruction=cert,nodes=size))
    seal('limit33.holo',mode,dict(reader=MODEL,owner=PIN,wave=WAVE,training=TRAIN,stress=STRESS,
         records=cases,inputs=source('region_limit.py','region_questions.py','combine_queries.py',
         'horizon_audit.py','capacity_cold.py','generation_controls.py','fit_preimage.py',
         'law_devices.py','isolate_rivals.py')))


if __name__=='__main__':
    main(argv[1])
