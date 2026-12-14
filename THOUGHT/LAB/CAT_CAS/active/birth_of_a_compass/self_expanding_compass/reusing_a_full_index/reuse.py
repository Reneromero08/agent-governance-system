"""Compose exact cardinality exclusions under a slot limit and keep all incumbent guarantees.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, diagnose a storage failure and reconstruct a search schedule using the inherited joining rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite memory scheduling in a binary observation language
"""
from cursors import (LIMIT,SLOTS,apply,check,choose,combine,cost,coverage,cursor,execute,
                     predict,represent,shells)


def layer(m,k,s,join,code,arm):
    # The direct scan is also an admissible instruction.
    counts = lambda a: cost(join[2],m,a)
    options = [(counts(k),0,k)]
    for a in range(1,k):
        b = k-a
        x,y = counts(a),counts(b)
        if not s or coverage(join[3],a,b)!=k:
            continue
        if arm=="once" and x>s:
            continue
        if arm=="fixed":
            if a!=k//2:
                continue
            price = x+((x+s-1)//s)*y
        else:
            price = predict(code[4:],x,y,s)
        options.append((price,a,b))
    return min(options)


def schedule(recipe,join,code,previous,budget,s,arm):
    upper = recipe.incumbent.bit_count()
    if arm=="parent" or previous["reach"]>=upper or not code:
        return None
    left = budget
    reach = 0
    operations = []
    for k in range(1,upper):
        price,a,b = layer(len(recipe.responses),k,s,join,code,arm)
        operations.append([price,a,b])
        if price>left:
            break
        left -= price
        reach = k
    if reach==upper-1:
        reach = upper
    # The old scan can hit one layer above its full-scan guarantee.
    # A strictly larger guarantee covers this possibility as well.
    if reach<=previous["reach"]:
        return None
    return dict(reach=reach,complete_bill=budget-left,operations=operations)


def stream(A,k):
    for idx in shells(len(A),k):
        x = mask = 0
        for j in idx:
            x ^= A[j]
            mask |= 1<<j
        yield x,mask


def fixed_batches(x,y,s):
    for p in range(0,x,s):
        yield p,min(s,x-p),0,y


def try_layer(recipe,join,code,s,budget,op,arm):
    price,a,b = op
    A,t = recipe.responses,recipe.target
    m = len(A)
    charge = peak = rounds = 0
    if not a:
        for x,mask in stream(A,b):
            if charge>=budget:
                return [charge,peak,rounds,None]
            charge += 1
            if x==t:
                return [charge,peak,rounds,mask]
    else:
        count = cost(join[2],m,a)
        length = cost(join[2],m,b)
        width = max(x.bit_length() for x in A)
        plan = (fixed_batches(count,length,s) if arm=="fixed" else
                cursor(code[:4],count,length,s))
        left = stream(A,a)
        consumed = 0
        for pos,n,j,span in plan:
            check(0<n<=s and pos==consumed and j==0 and span==length,"Uncovered batch")
            rounds += 1
            seen = {}
            for _ in range(n):
                if charge>=budget:
                    return [charge,peak,rounds,None]
                u,mask = next(left)
                charge += 1
                consumed += 1
                peak = max(peak,consumed-pos)
                seen.setdefault(u,mask)
            for v,mask in stream(A,b):
                if charge>=budget:
                    return [charge,peak,rounds,None]
                charge += 1
                other = seen.get(apply(join[0],t,v,width))
                if other is not None:
                    hit = apply(join[1],other,mask,m)
                    check(hit.bit_count()==a+b,"Earlier layer was not exhausted")
                    return [charge,peak,rounds,hit]
        check(consumed==count,"Missing row")
    check(charge==price,"Predicted bill was wrong")
    return [charge,peak,rounds,None]


def new_search(recipe,join,code,plan,budget,s,arm):
    log = []
    visits = peak = 0
    hit = None
    for op in plan["operations"]:
        consumed,slots,passes,hit = try_layer(recipe,join,code,s,budget-visits,op,arm)
        visits += consumed
        peak = max(peak,slots)
        log.append([consumed,passes,slots])
        if hit is not None or consumed<op[0]:
            break
    if hit is None and plan["reach"]==recipe.incumbent.bit_count():
        hit = recipe.incumbent
    check(peak<=s and visits<=budget and (hit is None or
          combine(recipe.responses,hit)==recipe.target),"Invalid result")
    return dict(mask=hit,visits=visits,peak=peak,log=log)


def run(recipe,models,join,code,s=SLOTS,budget=LIMIT,full=False):
    previous = choose(recipe,models,join,"learned",0,budget,s)
    cache = {}
    arms = {}
    variants = ("parent","learned","fixed","once") if full else ("parent","learned")
    for name in variants:
        plan = schedule(recipe,join,code,previous,budget,s,name)
        if plan is None:
            if "parent" not in cache:
                cache["parent"] = execute(recipe,previous,join,budget,s)
            result = cache["parent"]
        else:
            result = new_search(recipe,join,code,plan,budget,s,name)
        arms[name] = dict(plan=plan,**result)
    if full:
        direct = choose(recipe,models,join,"sparse",0,budget,s)
        arms["direct"] = dict(plan=None,**execute(recipe,direct,join,budget,s))
    return dict(previous=previous,slots=s,budget=budget,arms=arms)
