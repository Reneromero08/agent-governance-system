"""A prospective paired trial, with all challenge metadata confined to the evaluator.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_horizon.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to change how the next probe is chosen
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary set queries with a supplied two-error envelope
"""
from sys import argv
from evidence import ident,source,check,seal,take
from horizon_cold import NEW,STUDY,current
from horizon_devices import (load_outside,OWNER,PIN,fixtures,device,baseline,inputs,
                             online,sample_tree,replay)
from horizon_logic import Model,Forecast,select,fixed,inherited,CONFLICT
from horizon_audit import split,review,exact,survivors
from bundle_machine import wiring
from policy_trial import Trial

ARMS = ('parent','conflict','learned','random','preview','neon')


def budget(reader,m,neon,open_device,prefix,seen,k):
    state,left = inputs(m,prefix)
    arms = []
    rule = reader[24]
    t = sum(s.bit_count()<=2 for s,_,_ in seen)
    chosen = int(2*t>=len(seen))
    check(select(rule,m,state,k)==(inherited(reader),CONFLICT)[chosen] and rule[2]==0,
          'Different rule')
    # The learned arm buys its observations before the evaluator simulates
    # any hypothetical replies. Metadata cannot enter its decision.
    def opening():
        ask,bill = open_device()
        check(all(ask(q)==z for q,z in prefix),'Mismatched prefix')
        return ask,bill
    ask,bill = opening()
    claim,effort = online(m,rule,prefix,k,ask)
    live = claim,bill(),effort
    work = []
    plans = []
    for score in (inherited(reader),CONFLICT):
        driver = Forecast(m)
        *utility,tree = driver.plan(fixed(score),state,left,k)
        check(tuple(utility)==review(tree,seen,left,k),'Unverified branch prediction')
        work.append(driver.work)
        plans.append((utility,tree))
    third = sample_tree(neon,m.n,prefix,k)
    plans.append((review(third,seen,left,k),third))
    preview = int(plans[1][0][0]>plans[0][0][0])
    coin = int(ident([prefix,k,'coin'])[:2],16)%2
    choices = [0,1,chosen,coin,preview,2]
    raw = []
    for i,j in enumerate(choices):
        if i==2:
            outcome,record,receipt = live
        else:
            read,finish = opening()
            if j<2:
                outcome,receipt = baseline(reader,m,('learned','conflict')[j],prefix,k,read)
            else:
                outcome,receipt = replay(third,read),None
            record = finish()
        truth,history,billhash,cells = record
        tail = history[len(prefix):]
        check(outcome in (0,truth) and len(tail)<=k,'False claim or overspend')
        utility,node = plans[j]
        actual = seen
        for q,z in tail:
            check(isinstance(node,list) and node[0]==q,'Unexpected action')
            node = node[1+z]
            actual = split(actual,q,z)
        check(node==outcome and truth in {s for s,_,_ in actual},'Wrong leaf')
        raw.append((outcome,billhash,tail,cells,receipt))
        arms.append([int(bool(t) and utility[0]),int(bool(outcome)),len(tail),cells])
    check(all(raw[i]==raw[choices[i]] for i in (2,3,4)),
          'Selected reading trace or invoice drift')
    limit = None
    if m.n==8 and k==3 and t:
        possible,scans = exact(seen,m.n,left,k)
        check(possible or not any(a[0] for a in arms),'Contradicted exact upper bound')
        limit = int(possible),scans
    return dict(k=k,choices=choices,results=arms,traces=[raw[j] for j in (0,1,5)],
                forecasts=[(u,ident(p)) for u,p in plans],work=work,limit=limit)


def panels(reader,wire,owner,neon,n):
    m = Model(reader,n,n+5)
    short = Trial(reader,m,'learned')
    records = []
    for bank,seed,d,pattern,flips in fixtures(owner,n):
        def opening():
            return device(reader,wire,bank,seed,d,flips)
        ask,finish = opening()
        _,prefix,_ = short.play(ask)
        _,log,bill,_ = finish()
        check(log==prefix,'Wrong base replay')
        seen = survivors(n,prefix)
        trials = [budget(reader,m,neon,opening,prefix,seen,k) for k in range(2,7)]
        records.append(dict(seed=seed,n=n,pattern=pattern,flips=flips,prefix=prefix,
                            bill=bill,family=seen,targets=sum(s.bit_count()<=2 for s,_,_ in seen),
                            trials=trials))
    return records,short.report()


def totals(rows):
    return [[sum(b['results'][j][slot] for b in rows) for slot in range(4)]
            for j in range(len(ARMS))]


def main(mode):
    _,reader = current()
    study = take('discover24.holo',STUDY)['event']['study']
    check(study['fixed']==list(fixed(CONFLICT)) and
          reader[24][3:8]==list(inherited(reader)) and reader[24][8:]==list(CONFLICT),
          'Control arm mismatch')
    owner,neon = load_outside()
    wire = wiring(reader[:14])
    records,work = [],[]
    for n in range(8,12):
        rows,log = panels(reader,wire,owner,neon,n)
        print(n,totals([r for p in rows for r in p['trials']]),flush=True)
        records += rows
        work.append(log)
    check(len({p['seed'] for p in records})==len(records)==384,'Missing world')
    overall = totals([r for p in records for r in p['trials']])
    print('combined',overall,flush=True)
    seal('score24.holo',mode,dict(reader=NEW,generator=PIN,opponent=OWNER,
         arms=ARMS,total=overall,records=records,prefix_work=work,
         inputs=source('HORIZON_PLAN.md','horizon_trial.py','horizon_logic.py',
                       'horizon_devices.py','horizon_audit.py','horizon_cold.py',
                       'policy_trial.py','continue_reading.py','check_tails.py',
                       'future_questions.py','unlabeled_meter.py','bundle_machine.py',
                       'meter.py','match_extra.py')))


if __name__=='__main__':
    main(argv[1])
