"""Recover a price correction and select a constructor from earlier decisions.

FRAME: bridge
CONSTRUCTION INPUTS: solved public tables, population counts and earlier programs
VERIFICATION INPUTS: direct play and exact comparisons, no current instance at construction
CARRIER: catalytic_tape
REPRO: python -B run_path.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict the cost of rewriting an inherited question tree
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from itertools import combinations,product
from random import Random
from probe_history import check,ident
from path_cost import Model,execute,play,confirm,price
from deploy_menu import build


def dataset(seed):
    rng = Random(seed)
    width = rng.randint(7,13)
    a = rng.choice([1,2,2,3])
    population = list(combinations(range(width),a))
    rng.shuffle(population)
    rows = population[:rng.randint(11,40)]
    if seed%3:
        rows.append(())
    rng.shuffle(rows)
    t = [[int(j in r) for r in rows] for j in range(width)]
    n = len(rows)
    w = [rng.randint(1,3) for _ in rows]
    if seed%4:
        j = rows.index(()) if () in rows and seed%2 else rng.randrange(n)
        w[j] += rng.choice([n//2,n,n*2,3*n])
    else:
        w = [1]*n
    return t,w,(n-1).bit_length()+1


def teaching(model,seed):
    rng = Random(seed)
    rows = []
    for _ in range(9):
        word = tuple(sorted(rng.sample(range(len(model.t)),rng.randint(1,len(model.t)))))
        data = model.features(word)
        if data is None:
            continue
        x,height = data
        actual = play(model.t,execute(model,word))
        check(height==max(actual),'Bad predicted depth')
        movement = price(actual,model.w)-model.old
        rows.append([x,movement])
    return rows


def infer(rows):
    # The old price adds the root and charges every inherited decision.
    alive = list(product((-1,0,1),repeat=5))
    witness = []
    for x,charge in rows:
        remaining = [p for p in alive if sum(a*b for a,b in zip(p,x,strict=True))==charge]
        if len(remaining)<len(alive):
            witness.append([x,charge,len(remaining)])
        alive = remaining
    check(len(alive)==1,'Ambiguous model')
    return [v+1 for v in alive[0]],witness


def learn(prior):
    train,valid = [],[]
    receipts = []
    failed = []
    for i in range(48):
        t,w,d = dataset(710591+i)
        plan = build(t,True,d,prior,'revised')
        receipts.append([ident([t,w,d]),ident(plan['plan']),plan['expanded'],plan['total_work']])
        if plan['unresolved']:
            failed.append([i,t,w,d,plan['unresolved']])
            continue
        m = Model(t,w,d,prior,plan['plan'])
        check(price(play(t,m.tree),w)==m.old,'Wrong initial bill')
        (train if i<36 else valid).append(m)
    fit = [row for j,m in enumerate(train) for row in teaching(m,177739+j)]
    coeff,examples = infer(fit)
    held = [row for j,m in enumerate(valid) for row in teaching(m,992213+j)]
    check(all(y==sum((a-1)*b for a,b in zip(coeff,x,strict=True)) for x,y in held),'Prediction failed')
    def score(group,script):
        out = [m.choose(coeff+list(script)) for m in group]
        return [sum(x[f] for x in out) for f in ('change','visits','offers')]
    search = sorted([score(train,c),list(c)] for c in product(range(5),range(3),range(2)))
    best,script = search[0]
    code = coeff+script
    validation = score(valid,script)
    check(max(best[0],validation[0])<0,'No improvement')
    receipts2 = []
    for m in train+valid:
        decision = m.choose(code)
        bills,key = confirm(m,decision)
        receipts2.append([m.old,price(bills,m.w),decision['query'],key])
    result = dict(code=code,cases=receipts,open=failed,counts=[len(train),len(valid)],
                  learning=[len(fit),len(held)],old_errors=[sum(x[0]!=y for x,y in r) for r in (fit,held)],
                  signatures=ident([fit,held]),evidence=examples,proposals=search,accepted=receipts2,
                  before=[sum(m.old for m in g) for g in (train,valid)],validation=validation,
                  work=[sum(s[0][i] for s in search) for i in (1,2)])
    print({k:result[k] for k in ('code','counts','learning','old_errors','before','validation','work')},
          'best',search[0],'witnesses',examples,flush=True)
    return result
