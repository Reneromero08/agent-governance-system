"""Self-challenge the inherited controller, test the proposed repair and estimate completion frequency.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recover a way of composing short partial measurements and predict where it will stop
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary measurement search on simulated ports and network topologies
"""
from collections import Counter,defaultdict
from random import Random

from forge import (LIMIT,SLOTS,check,combine,dual,forecast,programs,represent,by_weight,
                   random_case)
from plan_search import choose,execute


def circuit(seed,m,r,k):
    # No graph labels or circuit scores. Hide a feasible upper bound
    # among random mixtures. Only the measurement banks enter the reader.
    rng = Random(seed)
    n = r+2
    basis = [1<<j for j in range(n)]
    for _ in range(8*n):
        a,b = rng.sample(range(n),2)
        basis[a] ^= basis[b]
    D = basis[:2]
    A = [v^combine(D,rng.randrange(4)) for v in basis[2:]]
    A += [rng.randrange(1,1<<n) for _ in range(m-r)]
    rng.shuffle(A)
    while True:
        positions = rng.sample(range(m),k)
        x = combine(A,sum(1<<j for j in positions))
        if x not in (0,D[0],D[1],D[0]^D[1]):
            return [n,D,dual(D+[x],n),A],positions


def trigger(sensor,period,prices):
    log = []
    for j in range(36):
        problem,_ = circuit(517020+j,65+3*(j%6),28+j%10,1+j%5)
        recipe = represent(problem,sensor,period)
        costs = [forecast([w],recipe.dimensions) for w in prices]
        if min(costs)<=LIMIT:
            continue
        charge,answer = by_weight(recipe,LIMIT)
        log.append(dict(shape=recipe.dimensions,prices=costs,visits=charge,mask=answer))
        if answer is None:
            # Failure is relative to the visit budget. Feasibility is
            # witnessed by the incumbent, not a generator's planted mask.
            check(recipe.incumbent and charge==LIMIT,"Unexplained refusal")
            return problem,dict(history=log,problem=problem,reference=recipe.incumbent,
                                obstruction="feasible_but_exhausted")
    raise ValueError("No failure to explain")


def feature(recipe,plan):
    # No outcomes are used when assigning a future instance to a bin.
    if plan["path"]!="prefix" or recipe.incumbent.bit_count()<=plan["reach"]:
        return "guaranteed"
    size = len(recipe.responses)
    return f'{min(6,plan["reach"])}-{int(2*len(recipe.moves)>=size)}'


def estimate(model,recipe,plan):
    bucket = feature(recipe,plan)
    n,y = model["total"]
    base = (y+1)/(n+2)
    if bucket=="guaranteed":
        return [1.,base,bucket]
    count,wins = model["bins"].get(bucket,[0,0])
    return [(wins+4*base)/(count+4),base,bucket]


def calibrate(sensor,period,prices,code):
    data = defaultdict(lambda:[0,0])
    logs = []
    for i in range(96):
        m = (43,56,68,79,92,104,132,156)[i%8]
        if i%8==0:
            raw = random_case(8,m-8,801319+i)
        else:
            raw,_ = circuit(869145+i,m,min(m-18,25+i%25),1+(i//8+i)%6)
        rec = represent(raw,sensor,period)
        plan = choose(rec,prices,code,"learned",i)
        category = feature(rec,plan)
        outcome = execute(rec,plan,code)
        success = int(outcome["mask"] is not None)
        check(category!="guaranteed" or success,"Broken prediction")
        data[category][0] += 1
        data[category][1] += success
        logs.append([category,success,outcome["visits"],outcome["peak"]])
    return dict(total=[len(logs),sum(t[1] for t in logs)],bins=dict(data),
                visits=sum(t[2] for t in logs),peak=max(t[3] for t in logs),log=logs)


def discover(sensor,period,prices):
    problem,obstruction = trigger(sensor,period,prices)
    code,rule,work = programs(problem,sensor,period)
    recipe = represent(problem,sensor,period)
    plan = choose(recipe,prices,code,"learned",0)
    outcome = execute(recipe,plan,code)
    check(outcome["mask"] is not None,"Witness unresolved, no write")
    lhood = calibrate(sensor,period,prices,code)
    return dict(witness=obstruction,rule=rule,work=work,code=code,plan=plan,
                repair=outcome,calibration=lhood)
