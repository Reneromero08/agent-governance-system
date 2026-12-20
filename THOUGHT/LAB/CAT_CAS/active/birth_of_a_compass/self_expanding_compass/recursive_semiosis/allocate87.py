"""Public allocations and mixed-radix storage for one group.

FRAME: bridge
CONSTRUCTION INPUTS: historical anonymous rows and goals, visible source context, public stakes and shared budget, later anonymous readings
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run87.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, allocate a shared memory by prospective repair loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from math import prod
from random import Random
from reader86 import encode

ARMS = ("pool","uniform","guard","simple","priority","unweighted","bound","slots","full","none")
FAIL = (0,1,3)


def stakes(b,t,g):
    high = Random(870000+100*b+6*t+g).sample(range(8),2)
    return [32 if i in high else 1 for i in range(8)]


def optimize(costs):
    cap = 1<<len(costs)
    states = {1:(0,())}
    for row in costs:
        nxt = {}
        for p,(v,plan) in states.items():
            for radix,loss in enumerate(row,1):
                key = p*radix
                if key<=cap:
                    candidate = (v+loss,plan+(radix,))
                    if key not in nxt or candidate<nxt[key]:
                        nxt[key] = candidate
        states = nxt
    return min((v,p,r) for p,(v,r) in states.items())[2]


def schedule(items,weights,arm):
    # Each item has (code, erasure loss, one-bit loss) for plan and bound.
    n = len(items)
    offset = 3 if arm in ("bound","simple","priority") else 0
    codes = [1 if arm=="guard" else item[offset] for item in items]
    losses = []
    for item,w in zip(items,weights,strict=True):
        if arm=="unweighted":
            w = 1
        zero,one = item[offset+1:offset+3]
        if arm=="priority":
            zero,one = 2,1
        losses.append((w*zero,w*one,0))
    if arm in ("uniform","simple","guard","full","none"):
        widths = ({"full":3,"none":1}.get(arm,2),)*n
    elif arm=="slots":
        gains = sorted((row[k+1]-row[k],k,i)
                       for i,row in enumerate(losses) for k in range(2))
        widths = [1]*n
        for _,k,i in gains[:n]:
            if widths[i]!=k+1:
                raise ValueError("missing prefix")
            widths[i]+=1
    else:
        widths = optimize(losses)
    if arm!="full" and prod(widths)>1<<n:
        raise ValueError("over capacity")
    return tuple((r, c if r==2 else 4 if r==3 else 3)
                 for r,c in zip(widths,codes,strict=True))


def pack(layout,outcomes):
    number = 0
    for (r,c),h in zip(layout,outcomes,strict=True):
        digit = FAIL.index(h) if r==3 else encode(c,h)
        if not 0<=digit<r:
            raise ValueError("digit")
        number = number*r+digit
    return number


def decode(layout,number):
    result = []
    for r,c in reversed(layout):
        number,digit = divmod(number,r)
        result.append((c,FAIL[digit] if r==3 else digit))
    if number:
        raise ValueError("invalid payload")
    return result[::-1]
