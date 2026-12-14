"""Use only names and paid queries. Freeze all predictions before ranking is scored.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_guards.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to validate a conditional deduction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic panels with paid sensor comparisons
"""
from sys import argv
from itertools import product
from random import Random
from evidence import check,seal,source,ident
from guard_panels import assignments,budgets,panel
from sensor_switch import apparatus
from inference import survey
from apply_audit import acquire
from messages import policy
from guard_cold import thirteen,THIRTEEN

ARMS = ('old','literal','diagonal','both','learned','leaner')


def direct(n,cap,seed,ask,adaptive):
    # Manual alternative. Measure singletons first. For a successful
    # diagonal, a directional test can certify a whole row or column.
    # Pay for those checks only there. No deduction based on a swap.
    stream = list(product(range(n),repeat=2))
    Random(seed+1111).shuffle(stream)
    stream.sort(key=lambda ab:ab[0]!=ab[1])
    readings,flags = [],[]
    measured,positive,known = [0]*n,[0]*n,[0]*n
    def paid():
        return len(readings)+len(flags)
    for i,j in stream:
        if paid()==cap:
            break
        if known[i]>>j&1:
            continue
        z = ask(i,j)
        readings.append((i,j,z))
        measured[i] |= 1<<j
        known[i] |= 1<<j
        positive[i] |= z<<j
        if adaptive and i==j and z:
            for r in range(2):
                if paid()==cap:
                    break
                v = ask(n*(r+1)+i,n*(2-r)+i)
                flags.append([r,i,1-r,i,v])
                if v:
                    for k in range(n):
                        a,b = (i,k) if r==0 else (k,i)
                        known[a] |= 1<<b
                        positive[a] |= 1<<b
    return dict(known=known,positive=positive,measured=measured,trace=ident(readings),sensor=flags,
                paid=paid(),derived=sum(v.bit_count() for v in known)-len(readings))


def predict(n,cap,seed,reader,arm,ask):
    veto,packing,prior,edit = reader[-4:]
    if arm in ('old','literal'):
        state = survey(n,ask,cap,seed,prior if arm=='old' else None)
    elif arm in ('diagonal','leaner'):
        state = direct(n,cap,seed,ask,arm=='leaner')
    else:
        state = acquire(n,cap,ask,seed,prior,edit,arm)
    plan = policy(state['positive'],n,veto,packing,n)
    return dict(state=state,plan=plan)


def main(mode):
    _,reader = thirteen()
    results = []
    for task in assignments():
        family,n,seed,rate = task
        world = panel(*task)
        for label,cap in budgets(n):
            arms = {}
            for arm in ARMS:
                ask,loan = apparatus(world,cap,seed)
                calls = []
                def witness(i,j):
                    bit = ask(i,j)
                    calls.append((i*3*n+j)*2+bit)
                    return bit
                run = predict(n,cap,seed,reader,arm,witness)
                run['calls'] = calls
                run['loan'] = loan()
                check(run['loan']['issued']==run['state']['paid']<=cap,'Charge mismatch')
                arms[arm] = run
            results.append(dict(task=task,budget=label,cap=cap,arms=arms,book=world.digest))
    seal('guarded.holo',mode,dict(reader=THIRTEEN,cases=results,source=source(
        'guard_sense.py','guard_panels.py','meter.py','inference.py','messages.py',
        'sensor_switch.py','guards.py','apply_audit.py','guard_cold.py','GUARD_PLAN.md')))


if __name__=='__main__':
    main(argv[1])
