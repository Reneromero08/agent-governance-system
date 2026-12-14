"""Seal the acquired evidence and conditional policies before opening any menu.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B play.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to change which histories can share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous panels with binary calibration feedback
"""
from random import Random
from sys import argv
from evidence import check,ident,seal,source
from inference import survey
from meter import meter
from messages import policy
from panels import cases,build
from certify import twelve,TWELVE

RATES = (2,3,4)
ARMS = ('scratch','literal','prior','mirror','learned','manual','no_edit','capacity')


def hand(n,ask,cap,seed):
    # A strong competing implementation derived from the joint-measurement
    # contract. Check the same small pilot and then test singletons first.
    values,paid = {},[]
    for i in range(4):
        for j in range(4):
            values[i,j] = ask(i,j)
            paid.append((i,j,values[i,j]))
    safe = all(values[i,j]==values[j,i] and
               (values[i,j] or not (values[i,i] or values[j,j]))
               for i in range(4) for j in range(4))
    stream = [(i,j) for i in range(n) for j in range(n)]
    Random(seed+1111).shuffle(stream)
    if safe:
        stream.sort(key=lambda ab:ab[0]!=ab[1])
        for i in range(4):
            if values[i,i]:
                for k in range(n):
                    values[i,k] = values[k,i] = 1
    for i,j in stream:
        if len(paid)==cap:
            break
        if (i,j) in values:
            continue
        z = ask(i,j)
        paid.append((i,j,z))
        values[i,j] = z
        if safe:
            values[j,i] = z
            if i==j and z:
                for k in range(n):
                    values[i,k] = values[k,i] = 1
    pos,known,seen = [0]*n,[0]*n,[0]*n
    for (i,j),z in values.items():
        known[i] |= 1<<j
        pos[i] |= z<<j
    for i,j,_ in paid:
        seen[i] |= 1<<j
    return dict(positive=pos,known=known,measured=seen,trace=ident(paid),paid=len(paid),
                derived=len(values)-len(paid),unseen=n*n-len(values),attempts=None,
                conflicts=[] if safe else ['pilot'])


def acquire(n,cap,seed,ask,method,program):
    if method=='manual':
        return hand(n,ask,cap,seed)
    return survey(n,ask,cap,seed,program if method=='learned' else None,method)


def game(family,n,seed,rate,reader):
    # Build and retain the hidden world only in the outer harness.
    world = build(family,n,seed)
    cap = (n*n*rate+5)//6
    limit = 32 if family=='B4' else (1<<(n.bit_length()-2))
    surveys,controllers = {},{}
    veto,packing,planner = reader[-3:]
    for method in ('prior','mirror','manual','learned'):
        ask,loan = meter(n,seed,cap,world.review)
        signals = acquire(n,cap,seed,ask,method,planner)
        receipt = loan()
        check(receipt['issued']==signals['paid']<=cap,'Trial count')
        surveys[method] = dict(data=signals,loan=receipt)
    for name in ARMS:
        method = {'scratch':'prior','literal':'prior','no_edit':'learned',
                  'capacity':'learned'}.get(name,name)
        data = surveys[method]['data']
        mode = {'scratch':'blank','literal':'old','no_edit':'old'}.get(name,'new')
        budget = n if name=='capacity' else limit
        params = [0,0,0,0,0,3] if name=='scratch' else packing
        plan = policy(data['positive'],n,veto,params,budget,mode)
        check(len(plan['ranks'])<=budget and len(plan['codes'])==n,'Communication cap')
        controllers[name] = dict(plan=plan,calibration=method)
    return dict(family=family,actions=n,seed=seed,rate=rate,cap=cap,limit=limit,
                instruments=world.digest,surveys=surveys,controllers=controllers)


def schedules():
    for family,n,seed in cases():
        for rate in (RATES if family in ('linear','ring') else (3,)):
            yield family,n,seed,rate


def main(mode):
    _,reader = twelve()
    index = []
    for family in ('linear','ring','ordered','hidden','B3','B4'):
        results = [game(*task,reader) for task in schedules() if task[0]==family]
        pin = seal('memory_'+family+'.holo',mode,dict(reader=TWELVE,runs=results))
        index.append((family,pin,len(results)))
    seal('catalogue.holo',mode,dict(index=index,reader=TWELVE,sources=source(
         'collect.py','panels.py','messages.py','inference.py','meter.py','certify.py','PLAN.md')))


if __name__=='__main__':
    main(argv[1])
