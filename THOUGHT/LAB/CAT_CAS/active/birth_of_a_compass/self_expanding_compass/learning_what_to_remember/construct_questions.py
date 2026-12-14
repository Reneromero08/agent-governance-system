"""Try to repair an observed loss of coverage by changing the formula used for probing.

FRAME: bridge
CONSTRUCTION INPUTS: six-name worlds simulated by reader 22 and an arithmetic scoring grammar
VERIFICATION INPUTS: separately enumerated replies and full posterior at every development leaf
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule
"""
from random import Random
from evidence import check,ident
from future_questions import Model,ids,inherited,VOLUME,BALANCE,CONFLICT

OPTIONS = ((0,1,2,3,5,8,13,21,34),)*3+(tuple(range(13)),)*2+(tuple(range(6)),)


def draw(rng):
    return tuple(rng.choice(xs) for xs in OPTIONS)


def explore(model,local):
    # Grow scores from the direct volume rule, allowing unbalanced splits
    # and different penalties for plausible targets and blockers.
    rng = Random(574806)
    log = {}
    for i in range(72):
        if i==0:
            new = VOLUME
        else:
            while True:
                if local:
                    parent = rng.choice(sorted(log,key=lambda c:(log[c]['rank'],c))[:4])
                    child = list(parent)
                    k = rng.choice([1,1,2,3])
                    for j in rng.sample(range(6),k):
                        child[j] = rng.choice(OPTIONS[j])
                    new = tuple(child)
                else:
                    new = draw(rng)
                if new not in log and any(new[:3]) and any(new[3:5]):
                    break
        log[new] = model.sweep(new)
    best = min(log,key=lambda c:(log[c]['rank'],c))
    print('mutation' if local else 'uniform',best,log[best]['rank'],flush=True)
    return best,[(c,v['rank'],v['nodes'],v['scans'],v['witness']) for c,v in log.items()]


def propose(reader):
    model = Model(reader,6,11)
    diagnostic = inherited(reader,model)
    clean,right,wrong,revised = diagnostic['counts']
    check(diagnostic['witness'] and wrong>0 and revised<right,'Unexplained coverage change')
    print('observability',diagnostic,flush=True)
    basic = [model.sweep(choice) for choice in (VOLUME,BALANCE,CONFLICT,'fixed')]
    print('controls',[r['rank'] for r in basic],flush=True)
    edited,attempts = explore(model,True)
    random,alternatives = explore(model,False)
    pool = [VOLUME,BALANCE,CONFLICT,edited,random]
    tests = list(zip(pool,basic[:3]+[model.sweep(edited),model.sweep(random)],strict=True))
    code,summary = min(tests,key=lambda z:z[1]['rank'])
    check(summary['robust'] and (summary['small']-summary['rank'][1])*clean>
          revised*summary['small'],'No gain')
    result = model.sweep(code,record=True)
    plan = dict(model=ident(reader),loss=diagnostic,controls=basic,local=attempts,
                random=alternatives,finalists=[(p,r['rank']) for p,r in tests],
                selected=code,prediction=result)
    print('winner',code,summary['rank'],len(result['leaves']),flush=True)
    return list(code),plan


def qualify(reader,plan):
    from model_check import literal,expand
    from error_language import interpret
    total = work = wrong = 0
    for log,state,prediction in plan['prediction']['leaves']:
        worlds = literal(6,log,lambda f:len(f)<=1)
        forecast = {(i%2,1+i//2) for i in ids(state[0]|state[1])}
        out,rows,checks = interpret(reader,6,log)
        check(worlds==forecast==expand(6,log,rows),'Wrong future')
        targets = {s for _,s in worlds}
        truth = next(iter(targets)) if len(targets)==1 else None
        wrong += out!=truth or out!=prediction
        work += checks
        total += 1
    check(not wrong,'False positive or missed opportunity')
    return [total,work,wrong]
