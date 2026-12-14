"""Ask the new encoder where records run out, then fit a way to extend the evidence.

FRAME: bridge
CONSTRUCTION INPUTS: prior instructions, anonymized histories and paid binary feedback
VERIFICATION INPUTS: hidden partitions, unavailable labels and fresh menus after policy freeze
CARRIER: catalytic_tape
REPRO: python -B play.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to change which histories can share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous panels with binary calibration feedback
"""
from itertools import product
from sys import argv
from evidence import check,ident,seal,source
from inference import infer,encode,decode,survey,FORMS
from meter import synthetic,meter
from messages import policy
from reborn import eleven,ELEVEN
from write_memory import update


def rehearse(veto,packing,seed,method,program=None):
    n = 12+seed%7
    world = synthetic(n,seed)
    cap = (n*n+1)//2
    ask,receipt = meter(n,seed,cap,world.review)
    run = survey(n,ask,cap,seed,program,method)
    archive = policy(run['positive'],n,veto,packing,n)
    # When all trial slots have been used, a separate laboratory rehearsal
    # grades the prior ranking on this development world. Charge it separately.
    wrong,regret = 0,0
    for i,code in enumerate(archive['codes']):
        losses = 0
        for a in archive['ranks'][code]:
            z = world.audit(i,a)
            wrong += int((run['known'][i]>>a)&1 and (run['positive'][i]>>a)&1!=z)
            if z:
                regret += losses
            else:
                losses += 1
    state = dict(trace=run,policy=ident(archive),world=world.digest,calibration=receipt(),
                 seed=seed,wrong=wrong,regret=regret,rehearsal=n*n)
    return state


def cost(records):
    return [sum(row[k] for row in records) for k in ('wrong','regret')]+[
           sum(row['trace'][k] for row in records) for k in ('unseen','paid','attempts')]


def learn(mode):
    net,code = eleven()
    veto,packing = code[-2:]
    pilots = list(range(103122,103134))
    baseline = [rehearse(veto,packing,s,'old') for s in pilots]
    check(all(r['trace']['unseen'] for r in baseline) and cost(baseline)[1]>0,
          'No empirical boundary')
    # At the boundary, request tiny fresh workspaces to study which ordered
    # pairs predict each other. The only learning signal is the paid bit.
    samples,charges = [],[]
    for i in range(12):
        seed = 77013+i
        world = synthetic(6,seed)
        ask,audit = meter(6,seed,36,world.review)
        samples.append([(a,b,ask(a,b)) for a,b in product(range(6),repeat=2)])
        charges.append(audit())
    table,counts = infer(samples)
    packed = encode(table)
    check(decode(packed)==table,'Encoding mismatch')
    trials = []
    for order in range(4):
        proposal = packed+[order]
        paths = [rehearse(veto,packing,s,'learned',proposal) for s in pilots]
        trials.append(dict(code=proposal,cost=cost(paths),digest=ident(paths)))
    best = min(trials,key=lambda x:x['cost'])
    check(best['cost']<cost(baseline),'No acquisition gain')
    selected = best['code']
    forecast = dict(errors=0,unread_limit=max(0,max(x['trace']['unseen'] for x in baseline)),
                    consequence='more known outcomes and fewer wrong menu choices at the same cap')
    validation = {}
    for label,p in (('old',None),('new',selected),('mirror',None)):
        paths = [rehearse(veto,packing,s,label,p) for s in range(810550,810566)]
        validation[label] = dict(cost=cost(paths),runs=paths)
    result = validation['new']['cost']
    old = validation['old']['cost']
    check(not result[0] and result[1]<old[1] and result[2]<old[2] and result[3]<=old[3],
          'Transfer test failed')
    event = dict(previous=ident(code),code=selected,pilot=baseline,source=source('learn_trials.py',
                 'inference.py','meter.py','messages.py','write_memory.py'),development=samples,
                 charges=charges,patterns=FORMS,counts=counts,architecture=trials,
                 forecast=forecast,validation=validation)
    print('costs',cost(baseline),[r['cost'] for r in trials],flush=True)
    print('validation',selected,{j:r['cost'] for j,r in validation.items()},flush=True)
    packet = update(net,code,event,12,ELEVEN,mode)
    seal('trials.holo',mode,packet)


if __name__=='__main__':
    learn(argv[1])
