"""Score a pre-answer budget prediction and an independently verified upper bound.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_star.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, detect a geometric obstruction and price the next observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched two-law binary games and four specific representative worlds
"""
from itertools import product
from random import Random
from sys import argv
from evidence import check,ident,source,take,seal
from loan_cold import NET,current
from star_audit import audit
from isolate_rivals import pack
from combine_queries import Strategy,dispatch,external,WAVE
from fit_preimage import evaluate
from law_devices import load,PIN
from build_query import Bank
from generation_controls import assess,follow,remaining
from horizon_devices import device
from bundle_machine import wiring
from future_questions import Model
from policy_trial import Trial

HISTORY = {
    'past31':'7554bc79f66c7b667d0fff485de15767e8df134aee4b2314447b439093b910c1',
    'raw31':'44cf71aca84ec574f928d375f7654880c7878022bc2d5aece58c7a35d7ac807c',
    'raw32':'c6d2c0b302022d7672ec779d267de7b8c4d442f22a9c0841882cb7b716b2f993',
    'score31':'4f8231d9bef5166db7e14053f84f1bac7dd45b5be0bba8f756c1ceacf52dee81',
    'wide31':'1f41432b8203634fb2c01185b4d067ae0a97d724c4296f9464fc96ccf7c86bc6',
}


def screen(m):
    if not m.small or m.answer(m.start) or m.price(m.start,4)>16:
        return None,[0]*3
    result = pack(m)
    return (result if result['lower']>4 else None),[1,result['cells'],result['tried']]


def plan(reader,wave,owner,m,used,k,pick):
    driver = Strategy(reader,wave,m,pick,k)
    ok,solved,neg,tree = evaluate(driver,m.start,used,k)
    a,_,b,c = assess(owner,m.rows(m.start),m.n,tree,used,k)
    check((ok,solved,neg)==(a,b,c),'Strategy verification failed')
    return [ok,tree,driver.work()]


def evidence(reader,wave,owner,m,used,result,prior,bills):
    check(prior==reader[31][-1] and len(bills)==2 and all(b[1] is not None for b in bills),
          'Negative certificate changed policy')
    a,preview = dispatch(reader,wave,m,used,5,reader[31])
    actual = audit(owner,m.n,m.rows(m.start),result)
    plans = [plan(reader,wave,owner,m,used,4,i) for i in range(3)]
    check(not any(p[0] for p in plans),'Contradicted lower bound')
    upper = plan(reader,wave,owner,m,used,5,a)
    return dict(proof=result,actual=actual,skip=sum(p[2][0] for p in bills),
                lower_trees=[ident(p) for p in plans],choice=a,bills=preview,upper=upper)


def historical(reader,wave,owner,tag):
    for row in take(tag+'.holo',HISTORY[tag])['records']:
        n = row['n']
        m = Bank(reader,n,row['seen'])
        used = set(dict(row['prefix']))
        result,cost = screen(m)
        record = None
        if result:
            a,bills = dispatch(reader,wave,m,used,4,reader[31])
            known = row['observation'][:2] if tag=='raw32' else [row['selected'],row['bills']]
            check(ident([a,bills])==ident(known),'Different previous forecast')
            record = evidence(reader,wave,owner,m,used,result,a,bills)
        yield dict(seed=row['seed'],cost=cost,record=record)


def banks(factory,n):
    for i,(d,f,t,r) in enumerate(product(range(2),range(3),range(4),range(4))):
        seed = 107150000+n*1000+i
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
            def opening():
                read,bill = device(reader,wire,bank,seed,d,flips)
                _,prefix,_ = base.play(read)
                return prefix,read,bill
            prefix,read,bill = opening()
            used = set(dict(prefix))
            seen = remaining(owner,[(s,d,2) for s in range(1,1<<n) for d in range(2)],prefix)
            m = Bank(reader,n,seen)
            result,cost = screen(m)
            if result:
                arm,extra = reader[31][-1],[]
                pick,forecasts = dispatch(reader,wave,m,used,5,reader[31])
            else:
                arm,extra = dispatch(reader,wave,m,used,4,reader[31])
            def play(a,k,ask,finish):
                driver = Strategy(reader,wave,m,a,k)
                claim,final = driver.act(used,k,ask)
                truth,log,stamp,cells = finish()
                tail = log[len(prefix):]
                labels = {s for s,_,_ in final}
                check(prefix==log[:len(prefix)] and len(tail)<=k and truth in labels
                      and final==remaining(owner,seen,tail) and claim==(truth if len(labels)==1 else 0),
                      'Incorrect paid trajectory')
                return [tail,claim,stamp,cells,driver.work()]
            normal = play(arm,4,read,bill)
            record = None
            plus = None
            old,bills = dispatch(reader,wave,m,used,4,reader[31])
            check(arm==old,'Fallback drift')
            if result:
                prior,read,bill = opening()
                check(prior==prefix and play(old,4,read,bill)==normal,'Changed paid action')
                prior,read,bill = opening()
                check(prior==prefix,'Mismatched five-step prefix')
                plus = play(pick,5,read,bill)
                record = evidence(reader,wave,owner,m,used,result,old,bills)
                check(record['choice']==pick and forecasts==record['bills'],'Different fifth plan')
                follow(record['upper'][1],*plus[:2])
            else:
                check(extra==bills,'Different default')
            grade = plan(reader,wave,owner,m,used,4,old)
            follow(grade[1],*normal[:2])
            yield dict(seed=seed,n=n,prefix=prefix,seen=seen,flips=flips,arm=arm,cost=cost,
                       bills=bills,win=int(bool(m.small))*grade[0],normal=normal,
                       record=record,plus=plus)
        print('sealed device panel',n,flush=True)

def summary(rows,fresh=False):
    flagged = [p for p in rows if p['record']]
    result = dict(cases=len(rows),work=list(map(sum,zip(*(p['cost'] for p in rows),strict=True))),
                  flagged=len(flagged),five=sum(p['record']['upper'][0] for p in flagged),
                  saved=sum(p['record']['skip'] for p in flagged))
    if fresh:
        result.update(at_four=sum(p['win'] for p in rows),
                      calls=sum(t[2][0] for p in rows for t in p['bills']),
                      answers=sum(bool(p['normal'][1]) for p in rows),
                      followups=sum(len(p['normal'][0]) for p in rows),
                      compared=[[sum(bool(p[key][1]) for p in flagged),
                                 sum(len(p[key][0]) for p in flagged)] for key in ('normal','plus')])
    return result


def main(mode):
    _,reader = current()
    factory,wave = external()
    owner = load()
    seen = {}
    common = dict(reader=NET,owner=PIN,wave=WAVE,history=HISTORY,
                  inputs=source('STAR_TRIAL.md','star_trial.py','star_audit.py','isolate_rivals.py',
                  'run_star.py','combine_queries.py','generation_controls.py','build_query.py',
                  'fit_preimage.py','loan_cold.py','horizon_devices.py','law_devices.py',
                  'policy_trial.py','bundle_machine.py','future_questions.py','meter.py'))
    for tag in HISTORY:
        rows = list(historical(reader,wave,owner,tag))
        stats = summary(rows)
        print(tag,stats,flush=True)
        seen[tag] = dict(rows=rows,total=stats)
    seal('star_past.holo',mode,dict(common,results=seen))
    rows = list(fresh(reader,wave,owner,factory))
    check(len(rows)==480==len({p['seed'] for p in rows}),'Bad panel')
    stats = summary(rows,True)
    print('fresh',stats,flush=True)
    seal('star_fresh.holo',mode,dict(common,rows=rows,total=stats))


if __name__=='__main__':
    main(argv[1])
