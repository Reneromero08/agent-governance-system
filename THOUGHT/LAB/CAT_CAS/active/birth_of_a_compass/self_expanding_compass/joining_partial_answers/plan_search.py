"""Choose table depth by a predicted prefix guarantee, preserving the previous exhaustive searches.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recover a way of composing short partial measurements and predict where it will stop
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary measurement search on simulated ports and network topologies
"""
from random import Random
from forge import (apply,by_weight,check,combine,cost,coverage,forecast,shells,tabulate,translated,
                   LIMIT,SLOTS)


def depths(m,budget,slots,code):
    # A prefix with 0 stored entries recovers the old enumeration.
    prefix = [0]
    for k in range(1,m+1):
        price = prefix[-1]+cost(code[2],m,k)
        if price>budget:
            break
        prefix.append(price)
    options = []
    for a,build in enumerate(prefix):
        if build>slots:
            break
        b = max(i for i,t in enumerate(prefix) if t+build<=budget)
        reach = min(m,coverage(code[3],a,b))
        options.append(dict(write=a,scan=b,reach=reach,build=build,price=build+prefix[b]))
    return options


def choose(recipe,models,code,arm,seed,budget=LIMIT,slots=SLOTS):
    m,r = len(recipe.responses),len(recipe.family.pivots)
    prices = [forecast([w],recipe.dimensions) for w in models]
    if arm not in ("scratch","sparse"):
        fits = [j for j in range(2) if prices[j]<=budget and (j==0 or (2<<r)<=slots)]
        if fits:
            j = min(fits,key=prices.__getitem__)
            return dict(path=("translate","table")[j],reach=recipe.incumbent.bit_count(),
                        price=prices[j],write=0)
    options = depths(m,budget,slots,code)
    if arm in ("old","sparse"):
        chosen = options[0]
    elif arm in ("learned","scratch"):
        chosen = min(options,key=lambda p:(-p["reach"],p["price"],p["build"]))
    elif arm=="half":
        chosen = max((p for p in options if 2*p["build"]<=budget),key=lambda p:p["write"])
    elif arm=="random":
        chosen = Random(153670+seed).choice(options)
    else:
        raise ValueError("Unknown arm")
    return dict(path="prefix",**chosen)


def indexed(recipe,plan,code,budget,slots):
    key,merge = code[:2]
    A = recipe.responses
    target = recipe.target
    m = len(A)
    width = max(x.bit_length() for x in A)
    seen = {}
    visits = 0
    a = plan["write"]
    for building,depth in ((True,a),(False,recipe.incumbent.bit_count())):
        for size in range(1,depth+1):
            for subset in shells(m,size):
                if visits==budget:
                    return [visits,len(seen),None]
                visits += 1
                signature = mask = 0
                for i in subset:
                    signature ^= A[i]
                    mask |= 1<<i
                if building:
                    if signature==target:
                        return [visits,len(seen),mask]
                    if signature not in seen:
                        check(len(seen)<slots,"Index exceeded slot budget")
                        seen[signature] = mask
                else:
                    if not a:
                        if signature==target:
                            return [visits,0,mask]
                        continue
                    other = seen.get(apply(key,target,signature,width))
                    if other is not None:
                        result = apply(merge,other,mask,m)
                        check(result.bit_count()==a+size,"Missed earlier solution")
                        return [visits,len(seen),result]
    raise ValueError("No incumbent witness")


def execute(recipe,plan,code,budget=LIMIT,slots=SLOTS):
    if plan["path"]=="prefix":
        visits,peak,mask = indexed(recipe,plan,code,budget,slots)
        check(not mask or mask.bit_count()>plan["reach"] or visits<=plan["price"],
              "Bad guarantee")
        check(mask or plan["reach"]<recipe.incumbent.bit_count(),"Broken promise")
    else:
        if plan["path"]=="translate":
            peak = 0
            visits,mask = translated(recipe,budget)
        else:
            # One dictionary and one snapshot of the previous level.
            r = len(recipe.family.pivots)
            peak = (1<<r)+(1<<(r-int(not recipe.family.free)))
            visits,mask = tabulate(recipe,budget)
        check(mask and plan["price"]==visits,"Price mismatch")
    check(visits<=budget and peak<=slots and
          (mask is None or combine(recipe.responses,mask)==recipe.target),"Invalid proposal")
    return dict(visits=visits,peak=peak,mask=mask)


def launch(recipe,models,code,seed,budget=LIMIT,slots=SLOTS):
    arms = {}
    cache = {}
    for name in ("learned","old","scratch","sparse","half","random"):
        plan = choose(recipe,models,code,name,seed,budget,slots)
        spec = (plan["path"],plan["write"])
        if spec not in cache:
            cache[spec] = execute(recipe,plan,code,budget,slots)
        arms[name] = dict(plan=plan,**cache[spec])
    return arms
