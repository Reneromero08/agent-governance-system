"""Ask exactly the parent's questions. Grade the learned reader on complete families.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_closure.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recognize uniqueness by studying the inherited sensor model
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed noiseless anonymous devices with one binary answer per query
"""
from collections import Counter
from hashlib import sha256
from random import Random
from sys import argv
from evidence import check,take,source,seal,ident,pack
from closure_cold import twenty_one,READER
from closure_rules import decide
from sensor_program import mask,cost
from sensor_control import trial,explain,flag
from meter import meter

RAW = '408e2edb21cde93f7a4162b7cc37dd265d79fd0cda60e3bb05d5e933f6a656e9'


def audit(reader):
    totals = Counter()
    history = sha256()
    witness = {}
    def scene(n,s,older,log,expected,corrupt=False):
        seq = list(log.items())
        before = ident(seq)
        new,options,work = decide(reader,n,seq)
        ablated,_,weak_cost = decide(reader,n,seq,True)
        check(before==ident(seq) and seq==list(log.items()),'Observation changed')
        check(new==expected,'Exact checker disagreed')
        history.update(pack([n,seq,new,options,work]))
        for key,value in (('rows',1),('readings',len(seq)),('virtual',work),
                          ('no_edit_virtual',weak_cost),('old',older is not None),
                          ('new',new is not None),('gained',new is not None and older is None),
                          ('lost',older is not None and new!=older),
                          ('wrong',new is not None and new!=s),
                          ('ambiguous',new is None and any(options)),
                          ('impossible',not any(options)),('extra_bits',0),
                          ('false_without_edit',ablated is not None and ablated!=expected)):
            totals[key] += int(value)
        if new is not None and older is None:
            totals['size_'+str(new.bit_count())] += 1
            witness.setdefault('gained',[n,seq,options,new])
        if ablated is not None and ablated!=expected:
            witness.setdefault('unsafe',[n,seq,options,ablated])
        if not corrupt:
            check(older is None or new==older,'Lost decision')
            check(new is None or new==s,'New false answer')
        else:
            # Untrained control. Enumerate zero or one corrupted response at
            # any position, refusing unless every feasible set agrees.
            supports = set()
            for i in range(-1,len(seq)):
                corrected = [(q,b^int(j==i)) for j,(q,b) in enumerate(seq)]
                _,branches,c = decide(reader,n,corrected)
                totals['robust_work'] += c
                supports.update(x for branch in branches for x in branch)
            check(supports,'Missing possible device')
            if len(supports)==1:
                check(s in supports,'Bad corruption control')
                totals['robust_resolved'] += 1
            else:
                totals['robust_open'] += 1
    def finish():
        return dict(counts=dict(totals),digest=history.hexdigest(),witness=witness)
    return scene,finish


def test(reader,n,corrupt=False):
    score,end = audit(reader)
    for s in range(1,1<<n):
        for d in (0,1):
            old,only,_,log,bill = trial(n,reader,'new',s,d,910051+257*s+d,0 if corrupt else -1)
            check(bill['issued']==len(log)<=cost(n),'Budget')
            score(n,s,old,log,only,corrupt)
    return end()


def external(reader):
    panel = take('sensor_transfer.holo',RAW)['external']
    score,end = audit(reader)
    for _,n,_,method,s,old,only,stored,log,bill in panel['records']:
        if method!='new':
            continue
        query = dict(log)
        target,fam = explain(n,query)
        check(target==only and ident(fam)==ident(stored) and bill['tape']['issued']==len(query),
              'Independent trace drift')
        score(n,s,old,query,target)
    return end()


def random_panels(reader,kind):
    # The questions are generated independently of the support. A full
    # singleton/complement scan is also included and charged separately.
    score,end = audit(reader)
    for n in ((17,41,97) if kind=='scan' else (13,29,103,509,1024)):
        rng = Random(809201+n)
        for j in range(60):
            full = (1<<n)-1
            if kind=='scan':
                qs = [q for i in range(n) for q in (1<<i,full^(1<<i))]
                rng.shuffle(qs)
            else:
                width = (n-1).bit_length()
                order = list(range(n))
                rng.shuffle(order)
                qs = []
                for p in range(width):
                    q = mask(i for i,x in enumerate(order) if x>>p&1)
                    qs.extend([q,full^q])
                for _ in range(width):
                    q = rng.randrange(1,full)
                    if q not in qs:
                        qs.append(q)
            s = mask(rng.sample(range(n),1+j%min(17,n)))
            random_bits = [rng.randrange(2) for _ in qs]
            def response(i,_):
                return random_bits[i] if kind=='arbitrary' else flag(s,qs[i],j%2)
            ask,bill = meter(len(qs),661002+n*100+j,len(qs),response)
            log = {q:ask(i,0) for i,q in enumerate(qs)}
            check(bill()['issued']==len(log),'Repeated panel query')
            only,_ = explain(n,log)
            # Arbitrary words have no hidden state. Score the family
            # conditional on the observed word, including contradictions.
            score(n,only if kind=='arbitrary' else s,None,log,only)
    return end()


def main(mode):
    _,reader = twenty_one()
    rows = {str(n):test(reader,n) for n in range(7,13)}
    rows['foreign'] = external(reader)
    rows['flip'] = test(reader,8,True)
    for name in ('binary','scan','arbitrary'):
        rows[name] = random_panels(reader,name)
    for k,v in rows.items():
        t = v['counts']
        print(k,[t.get(j,0) for j in ('rows','old','new','wrong','false_without_edit',
                                      'impossible','robust_open')],flush=True)
    seal('closure_transfer.holo',mode,dict(results=rows,policy=ident(reader),source=RAW,
         reader=READER,inputs=source('score_closure.py','closure_rules.py','sensor_control.py',
                                     'sensor_program.py','closure_cold.py','run_closure.py')))


if __name__=='__main__':
    main(argv[1])
