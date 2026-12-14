"""Run the inherited decision and candidate fallback before checking their forecasts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_capacity.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recognize when a desired guarantee has become impossible
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary set queries with a supplied two-error envelope
"""
from itertools import product
from random import Random
from sys import argv
from evidence import check,ident,source,seal
from capacity_cold import MODEL,latest,literal
from capacity_grammar import certificate
from capacity_choice import choose
from horizon_logic import inherited,fixed,CONFLICT,Forecast,Model,select
from horizon_devices import PIN,load_outside,device,inputs,online,baseline,replay
from horizon_audit import survivors,review,split,exact
from policy_trial import Trial
from bundle_machine import wiring

ORDER = ['score23','conflict','reader24','reader25','simple','preview','conditional']


def panels(owner,n):
    for i,(d,f,t,r) in enumerate(product(range(2),range(3),range(4),range(4))):
        seed = 93520000+n*1000+i
        rng = Random(seed)
        active = sorted(rng.sample(range(n),(1,2,2,3)[r]))
        family = ('xor_syndrome','mod_weighted_poly','nonlinear_threshold')[f]
        mode = ('independent_causal','twin_coupled')[d]
        bank = owner.IndependentSwitchBank(n,active,family,seed,mode=mode)
        flips = ([],[rng.randrange(5)],sorted(rng.sample(range(5),2)),
                 sorted(rng.sample(range(n+11),2)))[t]
        yield bank,seed,d,t,flips


def trial(reader,m,prefix,seen,k,opening):
    def new():
        ask,bill = opening()
        check(all(ask(q)==z for q,z in prefix),'Different raw prefix')
        return ask,bill

    # All actions of the proposed rule are paid by this point, before
    # the exact comparison and before running any competing forecasts.
    state,left = inputs(m,prefix)
    code = choose(reader,m,state,k)
    ask,finish = new()
    answer,used = online(m,fixed(code),prefix,k,ask)
    proposed = answer,finish(),used
    load = certificate(reader[25],m,state,k)
    check(load==literal(seen,k),'Wrong price')
    excluded = int(load>1<<k)
    t = sum(s.bit_count()<=2 for s,d,v in seen)
    prior = int(2*t>=len(seen))
    bank = [inherited(reader),CONFLICT,tuple(reader[25][6:])]
    check(select(reader[24],m,state,k)==bank[prior] and
          code==bank[2 if excluded else prior],'Unexpected strategy')
    plans,work = [],[]
    for score in bank[:2+excluded]:
        driver = Forecast(m)
        *values,tree = driver.plan(fixed(score),state,left,k)
        check(review(tree,seen,left,k)==tuple(values) and not (values[0] and excluded),
              'Incorrect simulated or excluded guarantee')
        plans.append((values,tree))
        work.append(driver.work)
    preview = int(plans[1][0][0]>plans[0][0][0])
    choices = [0,1,prior,2 if excluded else prior,0 if excluded else prior,
               preview,2 if excluded else preview]
    outputs,stats = {},[]
    for j,slot in enumerate(choices):
        values,tree = plans[slot]
        if j==3:
            claim,record,scans = proposed
        else:
            read,bill = new()
            if j<2:
                claim,scans = baseline(reader,m,('learned','conflict')[slot],prefix,k,read)
            elif j in (5,6) and slot!=2:
                claim = replay(tree,read)
                scans = list(map(sum,zip(*work[:2],strict=True)))
            else:
                rule = reader[24] if j==2 else fixed(bank[slot])
                claim,scans = online(m,rule,prefix,k,read)
            record = bill()
        truth,history,invoice,cells = record
        tail = history[len(prefix):]
        check(len(tail)<=k and claim in (0,truth),'False claim or too many questions')
        entry = (claim,invoice,tail,cells)
        check(entry==outputs.setdefault(slot,entry),'Replay disagreement')
        survivors_now = seen
        for q,z in tail:
            check(isinstance(tree,list) and q==tree[0],'Wrong decision')
            survivors_now = split(survivors_now,q,z)
            tree = tree[1+z]
        check(claim==tree and truth in {s for s,_,_ in survivors_now},'Inconsistent answer')
        stats.append([int(t>0 and values[0]),int(bool(claim)),len(tail),cells,*scans])
    check(stats[2][0]==stats[3][0]==stats[4][0] and stats[5][0]==stats[6][0],
          'Loss of guarantee')
    limit = None
    if m.n==8 and k==3 and t:
        feasible,cost = exact(seen,m.n,left,k)
        check((not feasible or not excluded) and
              (feasible or not any(x[0] for x in stats)),'Exact contradiction')
        limit = [int(feasible),cost]
    return dict(k=k,price=load,excluded=excluded,slots=choices,results=stats,
                forecasts=[(u,ident(p)) for u,p in plans],work=work,limit=limit,
                traces=[outputs[j] for j in range(len(plans))])


def totals(rows):
    return [list(map(sum,zip(*(t['results'][j] for t in rows),strict=True)))
            for j in range(len(ORDER))]


def test(owner,wire,reader,n):
    m = Model(reader,n,n+5)
    parent = Trial(reader,m,'learned')
    rows = []
    for bank,seed,d,pattern,flips in panels(owner,n):
        def opening():
            return device(reader,wire,bank,seed,d,flips)
        ask,finish = opening()
        _,prefix,_ = parent.play(ask)
        _,log,invoice,_ = finish()
        check(log==prefix,'Mismatched receipt')
        seen = survivors(n,prefix)
        trials = [trial(reader,m,prefix,seen,k,opening) for k in range(2,7)]
        rows.append(dict(n=n,seed=seed,pattern=pattern,flips=flips,prefix=prefix,
                         bill=invoice,family=seen,trials=trials))
    return rows,parent.report()


def main(mode):
    _,reader = latest()
    owner,_ = load_outside()
    wire = wiring(reader[:14])
    total,work = [],[]
    for n in range(8,13):
        rows,effort = test(owner,wire,reader,n)
        total.extend(rows)
        work.append(effort)
        print(n,[x[:3] for x in totals([t for p in rows for t in p['trials']])],flush=True)
    check(len({r['seed'] for r in total})==len(total)==480,'Missing device')
    result = totals([t for p in total for t in p['trials']])
    print('combined',result,flush=True)
    seal('score25.holo',mode,dict(reader=MODEL,generator=PIN,arms=ORDER,records=total,
         prefix_work=work,total=result,inputs=source('CAPACITY_PLAN.md','capacity_trial.py',
         'capacity_grammar.py','capacity_choice.py','capacity_cold.py','horizon_devices.py',
         'horizon_logic.py','horizon_audit.py','check_tails.py','unlabeled_meter.py',
         'policy_trial.py','future_questions.py','continue_reading.py','meter.py',
         'bundle_machine.py')))


if __name__=='__main__':
    main(argv[1])
