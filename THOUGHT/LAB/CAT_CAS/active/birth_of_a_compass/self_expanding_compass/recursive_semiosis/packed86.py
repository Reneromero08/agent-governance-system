"""Replay each policy separately from one bit, without the response or code tag.

FRAME: bridge
CONSTRUCTION INPUTS: historical anonymous rows and goals, visible source context, one bit, later anonymous readings
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run86.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, anticipate the repair cost of merging failure patterns
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from random import Random
import json
from run86 import HERE, TEST, environment, source, scene, check, decoder, select
from reader86 import planner, ORDER
from audit84 import extensions


def packed(arm):
    blocks = json.loads((HERE/"source86.json").read_text())
    context,stream = [],[]
    for b,block in enumerate(blocks,64):
        stream.extend(map(int,block["streams"][arm]))
        for slot,(a,h) in enumerate(block["records"]):
            if h!=2:
                j,pos = divmod(slot,len(TEST))
                context.append((b,786004+12*b+j,*TEST[pos],a,block["mapping"],block["role"]))
    check(len(stream)==len(context))
    return context,bytes(sum(v<<i for i,v in enumerate(stream[n:n+8])) for n in range(0,len(stream),8))


def cheap(rows,role):
    x,v = rows[0]
    mass = extensions(dict(rows),list(dict(rows)))
    def choose(t,g,a):
        u = x^(1<<a)
        p,q = [mass(t,((u,v[t]^d),)) for d in (0,1)]
        r,s = [mass(g,((u,v[g]^d),)) for d in (0,1)]
        # Merge 00/01, 01/11 or 00/11. No future state required.
        limits = (p*min(r,s)*(7 if role else 1),
                  s*min(p,q)*(1 if role else 7),8*min(p*r,q*s))
        return min(ORDER,key=limits.__getitem__)
    return choose


def replay(context,stream,arm):
    last = None
    for n,(b,seed,t,g,a,mapping,role) in enumerate(context):
        if last!=seed:
            w,order = scene(seed)
            rows = source(w,order)
            compute = cheap(rows,role) if arm else planner(rows,role)
            last = seed
        code = compute(t,g,a) if arm else compute(t,g,a)[0][0]
        bit = (stream[n//8]>>(n%8))&1
        _,truth,prior = environment(b)
        rng = Random(seed*100+6*t+g)
        target = (t,g)[prior^int(rng.randrange(8)==0)]
        guard = rng.choice(sorted(set(range(6))-{t,g}))
        z = next(y for y in order if (order[0]^y).bit_count()==(3 if b<96 else 5)
                 and all((y^v).bit_count()>1 for v,_ in rows))
        fn = decoder(rows,z,[w[z][i] for i in truth],mapping)
        yield code,select(fn(t,g,a,truth.index(target),truth.index(guard)),code,bit)


if __name__=="__main__":
    for arm in (1,0):
        context,bits = packed(arm)
        answers = list(replay(context,bits,arm))
        logs = json.loads((HERE/"traces86.json").read_text())
        predictions = json.loads((HERE/"predictions86.json").read_text())
        check([i for _,i in answers]==[r[6][arm] for name in ("near86","far86") for r in logs[name]])
        for (code,_),(b,seed,t,g,*_) in zip(answers,context,strict=True):
            slot = ((b-64)*8 + seed-(786004+12*b))*24+TEST.index((t,g))
            check(code==predictions[slot][0][arm])
        print(arm,len(answers),"codes and actions verified",len(bits),"bytes plus context",flush=True)
