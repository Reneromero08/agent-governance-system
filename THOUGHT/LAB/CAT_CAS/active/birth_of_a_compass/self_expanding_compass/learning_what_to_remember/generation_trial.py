"""Freeze a four-reading comparison and a three-reading small exact ceiling.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_generation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to construct questions from a capacity invariant
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied partial assignment language, binary queries, two inversions
"""
from itertools import product
from random import Random
from sys import argv
from evidence import check,ident,digest,seal,take,source
from generation_cold import latest,MODEL
from generation_controls import ARMS,acquire,forecast,follow,remaining,totals,tight
from horizon_devices import PIN,FOREIGN,load_outside,device,inputs,replay
from horizon_audit import survivors,exact,review
from policy_trial import Trial
from bundle_machine import wiring
from future_questions import Model
from build_query import Bank
from law_devices import load
from capacity_cold import literal

WAVE = '89fd078b3ce05987c9a0faf15ac8b24791051e32ef0feb7ea5a5dbd97e0d627b'
PRIOR = '11076ee987a705aa79e822050f16b5033f0768c03e4c22286df0b094304f1b69'
ALL = ARMS+['neon']


def external():
    owner,_ = load_outside()
    path = FOREIGN/'compass_reader25_capacity_veto_and_ceiling.py'
    check(digest(path.read_bytes())==WAVE,'External comparison changed')
    import compass_reader25_capacity_veto_and_ceiling as neon
    check(str(path)==neon.__file__,'Module collision')
    return owner,neon


def panels(owner,n):
    for i,(d,f,t,r) in enumerate(product(range(2),range(3),range(4),range(4))):
        seed = 95190000+n*1000+i
        rng = Random(seed)
        active = sorted(rng.sample(range(n),(1,2,2,3)[r]))
        family = ('xor_syndrome','mod_weighted_poly','nonlinear_threshold')[f]
        mode = ('independent_causal','twin_coupled')[d]
        bank = owner.IndependentSwitchBank(n,active,family,seed,mode=mode)
        flips = ([],[rng.randrange(5)],sorted(rng.sample(range(5),2)),
                 sorted(rng.sample(range(n+9),2)))[t]
        yield bank,seed,d,t,flips


def grade(reader,neon,dense,owner,prefix,seen,k,opening=None):
    n = dense.n
    m = Bank(reader,n,seen)
    used = set(dict(prefix))
    state,left = inputs(dense,prefix)
    t = int(bool(m.small))
    price = literal(seen,k)
    check(m.price(m.start,k)==price,'Wrong capacity')
    scores,results = {},{}
    for arm in ALL:
        claim = cells = 0
        tail = ()
        stamp = None
        cost = [0]*7
        if opening:
            read,done = opening()
            check(all(read(q)==z for q,z in prefix),'Changed prefix')
            if arm=='neon':
                agent = neon.CapacityVetoHybrid(dense)
                tree = agent.build_tree(state,used,k)
                claim = replay(tree,read)
            else:
                claim,cost,final = acquire(m,reader[27],used,k,read,arm)
            s,log,stamp,cells = done()
            tail = log[len(prefix):]
            check(claim in (0,s) and len(tail)<=k,'False claim')
            if arm!='neon':
                check(final==remaining(owner,seen,tail) and s in {a for a,d,c in final},
                      'Wrong residual family')
        if arm=='neon':
            if not opening:
                agent = neon.CapacityVetoHybrid(dense)
                tree = agent.build_tree(state,used,k)
            values = review(tree,seen,left,k)
            effort = [agent.nodes,agent.veto_activations,agent.admissible_found,agent.fallback_pivots]
        else:
            (*values,tree),effort = forecast(m,reader[27],used,k,arm)
            check(tuple(values)==review(tree,seen,left,k),'Wrong forecast')
        if opening:
            follow(tree,tail,claim)
        check(not values[0] or price<=1<<k,'Contradicted capacity')
        scores[arm] = [t*values[0],int(bool(claim)),len(tail),cells,*cost]
        results[arm] = [values,ident(tree),effort,tail,claim,stamp]
    limit = None
    if n==8 and k==3 and t:
        feasible,bill = exact(seen,n,left,k)
        check(feasible or not any(v[0] for v in scores.values()),'Contradicted minimax')
        limit = [int(feasible),bill]
    return dict(n=n,k=k,prefix=prefix,seen=seen,price=price,target=t,limit=limit,
                results=results,scores=scores)


def main(mode):
    _,reader = latest()
    factory,neon = external()
    owner = load()
    wire = wiring(reader[:14])
    before = take('score25.holo',PRIOR)
    proof = tight(reader,owner)
    print('near limit',proof['total'],flush=True)
    rows,old,work = [],[],[]
    for n in range(8,13):
        dense = Model(reader,n,n+5)
        parent = Trial(reader,dense,'learned')
        for bank,seed,d,pattern,flips in panels(factory,n):
            def opening():
                return device(reader,wire,bank,seed,d,flips)
            read,bill = opening()
            _,prefix,_ = parent.play(read)
            _,log,receipt,_ = bill()
            check(prefix==log,'Invalid prefix')
            seen = survivors(n,prefix)
            for k in ((3,4) if n==8 else (4,)):
                row = grade(reader,neon,dense,owner,prefix,seen,k,opening)
                rows.append(dict(row,seed=seed,pattern=pattern,flips=flips,payment=receipt))
        work.append(parent.report())
        for p in before['records']:
            if p['n']==n:
                row = grade(reader,neon,dense,owner,p['prefix'],[tuple(v) for v in p['family']],4)
                old.append(dict(row,seed=p['seed'],prior=p['trials'][2]['results'][3][0]))
        sample = [r for r in rows if r['n']==n and r['k']==4]
        print(n,sum(r['target'] for r in sample),
              {a:v[:3] for a,v in totals(sample,ALL).items()},flush=True)
    fresh = [r for r in rows if r['k']==4]
    check(len(fresh)==len(old)==480 and len(rows)==576,'Wrong panel')
    print('fresh',totals(fresh,ALL),flush=True)
    print('old guarantees',sum(r['prior'] for r in old),
          {a:v[0] for a,v in totals(old,ALL).items()},flush=True)
    seal('score27.holo',mode,dict(reader=MODEL,owner=PIN,wave=WAVE,prior=PRIOR,near=proof,
         arms=ALL,rows=rows,old=old,prefix_cost=work,total=totals(fresh,ALL),
         inputs=source('GENERATION_TRIAL.md','generation_trial.py','generation_controls.py',
         'generation_cold.py','fit_generation.py','build_query.py','policy_trial.py',
         'future_questions.py','horizon_devices.py','horizon_audit.py','bundle_machine.py',
         'law_devices.py','meter.py','check_tails.py','capacity_cold.py')))


if __name__=='__main__':
    main(argv[1])
