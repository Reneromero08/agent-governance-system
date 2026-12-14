"""Compare the installed projection policy with direct and pre-inspected controls.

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
from evidence import check,ident,source,seal,take
from region_cold import latest,MODEL
from law_devices import load,PIN
from build_query import Bank,live,update
from generation_controls import remaining,assess,follow
from fit_preimage import evaluate
from region_questions import Local
from combine_queries import Strategy,dispatch,external,WAVE,volume
from isolate_rivals import diagnose
from horizon_devices import device
from bundle_machine import wiring
from future_questions import Model
from policy_trial import Trial
from union_trial import add

PAST = '24e73fdefb5738435eed8bbdd1c74e98ff04b72affed6b68ac399c1cefc0fec1'
ARMS = ('local','union','beam','fixed','random','simple','guard')


def check_local(reader,m,used):
    # Refute the policy on live-target paths. The verifier never has
    # access to the actual follow-ups and never receives a true label.
    driver = Local(reader,m,reader[33],5)
    def visit(state,used,k):
        if not live(state)&m.small or m.answer(state):
            return True
        if k==0 or m.price(state,k)>1<<k:
            return False
        q = driver.query(state,used,k)
        col = m.column(q)
        return all(visit(update(state,x),used|{q},k-1) for x in (~col,col))
    ok = visit(m.start,used,5)
    work = driver.work()
    check(work[0]<=5*volume(m,m.start,5),'Exceeded bound')
    return ok,work


def test(reader,wave,owner,m,used,opening=None):
    # Finalize both preview decisions before any online call. Prices
    # below allocate each preview only to the method that uses it.
    accept,check_cost = check_local(reader,m,used)
    choice,proofs = dispatch(reader,wave,m,used,5,reader[31])
    union_cost = add([b[2] for b in proofs])
    zero = [0]*4
    def control(a):
        if a=='guard':
            a = 'local' if accept else 'union'
        if a in ('beam','union'):
            return Strategy(reader,wave,m,choice if a=='union' else 0,5)
        code = {'simple':[0,0,2],'fixed':[2,0,2]}.get(a,reader[33])
        return Local(reader,m,code,5,a=='random')
    seen = m.rows(m.start)
    trials = {}
    for a in ARMS:
        preview = (union_cost if a=='union' else zero if a!='guard' else
                   add([check_cost,zero if accept else union_cost]))
        trace = None
        if opening:
            read,bill = opening()
            driver = control(a)
            claim,final = driver.act(used,5,read)
            truth,tail,stamp,cells = bill()
            labels = {s for s,d,t in final}
            check(truth in labels and claim==(truth if len(labels)==1 else 0)
                  and final==remaining(owner,seen,tail) and len(tail)==driver.work()[0]<=5,
                  'Different literal action')
            trace = [tail,claim,stamp,cells,driver.work(),ident(final)]
        driver = control(a)
        ok,solved,neg,tree = evaluate(driver,m.start,used,5)
        x,_,y,z = assess(owner,seen,m.n,tree,used,5)
        check((ok,solved,neg)==(x,y,z),'Incorrect forecast')
        if trace:
            follow(tree,*trace[:2])
        trials[a] = dict(win=ok,tree=tree,estimate=driver.work(),preview=preview,actual=trace)
    check(accept==trials['local']['win'] and trials['guard']['win']==max(
        trials['local']['win'],trials['union']['win']),'Guard miss')
    return dict(accepted=accept,selected=choice,proofs=proofs,trials=trials)


def historic(reader,wave,owner):
    for row in take('star_fresh.holo',PAST)['rows']:
        if not row['record']:
            continue
        m = Bank(reader,row['n'],row['seen'])
        check(diagnose(m,4)==row['record']['proof'],'Changed detection')
        result = test(reader,wave,owner,m,set(dict(row['prefix'])))
        check(result['trials']['union']['tree']==row['record']['upper'][1],'Lost earlier tree')
        yield dict(seed=row['seed'],result=result)


def banks(factory,n):
    for i,(d,f,t,r) in enumerate(product(range(2),range(3),range(4),range(4))):
        seed = 109540000+n*1000+i
        rng = Random(seed)
        active = sorted(rng.sample(range(n),(1,2,2,3)[r]))
        family = ('xor_syndrome','mod_weighted_poly','nonlinear_threshold')[f]
        mode = ('independent_causal','twin_coupled')[d]
        bank = factory.IndependentSwitchBank(n,active,family,seed,mode=mode)
        flips = ([],[rng.randrange(5)],sorted(rng.sample(range(5),2)),
                 sorted(rng.sample(range(n+9),2)))[t]
        yield bank,seed,d,t,flips

def fresh(reader,wave,owner,factory):
    wire = wiring(reader[:14])
    for n in range(8,13):
        base = Trial(reader,Model(reader,n,n+5),'learned')
        for bank,seed,d,t,flips in banks(factory,n):
            start,bill = device(reader,wire,bank,seed,d,flips)
            _,prefix,_ = base.play(start)
            used = set(dict(prefix))
            seen = remaining(owner,[(s,d,2) for s in range(1,1<<n) for d in range(2)],prefix)
            m = Bank(reader,n,seen)
            cert = diagnose(m,4)
            result = None
            if cert:
                def opening():
                    read,finish = device(reader,wire,bank,seed,d,flips)
                    check(all(read(q)==z for q,z in prefix),'Changed prefix')
                    def done():
                        truth,log,stamp,cells = finish()
                        return truth,log[len(prefix):],stamp,cells
                    return read,done
                result = test(reader,wave,owner,m,used,opening)
            truth,log,stamp,cells = bill()
            check(log==prefix and any(s==truth for s,f,r in seen),'Invalid raw opening')
            yield dict(seed=seed,n=n,prefix=prefix,seen=seen,receipt=stamp,cells=cells,
                       flips=flips,pattern=t,proof=cert,result=result)
        print('panel',n,flush=True)


def summarize(rows):
    reports = [p['result']['trials'] for p in rows if p['result']]
    stats = {}
    for a in ARMS:
        group = [t[a] for t in reports]
        item = dict(guaranteed=sum(p['win'] for p in group),
                    complete=add([p['estimate'] for p in group]),
                    preview=add([p['preview'] for p in group]))
        if group and group[0]['actual'] is not None:
            played = [p['actual'] for p in group]
            item.update(correct=sum(bool(p[1]) for p in played),paid=sum(len(p[0]) for p in played),
                        work=add([p[4] for p in played]))
        stats[a] = item
    return dict(total=len(rows),eligible=len(reports),stats=stats)


def main(mode):
    _,reader = latest()
    factory,wave = external()
    owner = load()
    inputs = source('REGION_TRIAL.md','region_trial.py','region_questions.py','run_regions.py',
                    'isolate_rivals.py','region_cold.py','generation_controls.py','build_query.py',
                    'fit_preimage.py','horizon_devices.py','law_devices.py','combine_queries.py',
                    'preimage_search.py','policy_trial.py','bundle_machine.py','future_questions.py',
                    'meter.py','union_trial.py')
    for name,count,stream in [('past33',57,historic(reader,wave,owner)),
                              ('score33',480,fresh(reader,wave,owner,factory))]:
        rows = list(stream)
        check(len(rows)==count==len({p['seed'] for p in rows}),'Wrong test size')
        report = summarize(rows)
        print(name,report,flush=True)
        seal(name+'.holo',mode,dict(reader=MODEL,past=PAST,owner=PIN,wave=WAVE,inputs=inputs,
                                    total=report,records=rows))


if __name__=='__main__':
    main(argv[1])
