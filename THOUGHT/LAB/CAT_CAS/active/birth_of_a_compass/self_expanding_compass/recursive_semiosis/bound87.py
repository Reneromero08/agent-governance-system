"""Standalone allocation from source counts, with no synthetic locations or width tags.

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
from fractions import Fraction
import json
from random import Random
from audit84 import extensions
from allocate87 import schedule,decode,stakes
from source85 import HERE,scene,source,environment,TEST,check
from reader85 import decoder,select


def cheap(rows,role):
    x,v = rows[0]
    mass = extensions(dict(rows),list(dict(rows)))

    def item(t,g,a):
        u = x^(1<<a)
        p,q = [mass(t,((u,v[t]^d),)) for d in (0,1)]
        r,s = [mass(g,((u,v[g]^d),)) for d in (0,1)]
        outcomes = (p*r,p*s,q*s)
        D = 8*sum(outcomes)
        wt,wg = (1,7) if role else (7,1)
        zero = wt*min(p*(r+s),q*s)+wg*min(p*r,(p+q)*s)
        costs = (wg*p*min(r,s),wt*s*min(p,q),8*min(p*r,q*s))
        code = min((1,0,2),key=costs.__getitem__)
        return None,None,None,code,Fraction(zero,D),Fraction(costs[code],D)
    return item


def predict(b,mapping,role,contexts,bits):
    machines = []
    for j in range(8):
        seed = 786004+12*b+j
        w,order = scene(seed)
        rows = source(w,order)
        machines.append((seed,rows,cheap(rows,role)))
    offset = 0
    for (t,g),ctx in zip(TEST,contexts,strict=True):
        weights = [stakes(b,t,g)[j] for j,a in ctx]
        items = [machines[j][2](t,g,a) for j,a in ctx]
        layout = schedule(items,weights,"bound")
        n = len(ctx)
        codes = decode(layout,int(bits[offset:offset+n] or "0",2))
        offset += n
        for (j,a),(code,bit),(r,_) in zip(ctx,codes,layout,strict=True):
            yield machines[j][:2],t,g,a,r-1,code,bit
    check(offset==len(bits))


if __name__=="__main__":
    blocks = json.loads((HERE/"source87.json").read_text())
    traces = json.loads((HERE/"traces87.json").read_text())
    count = 0
    for name,start,d in (("near87",128,3),("far87",160,5)):
        rows_out = iter(traces[name])
        for b in range(start,start+32):
            q = blocks[b-128]
            bits = q["streams"]["bound"]
            mapping = q["mapping"]
            decisions = list(predict(b,mapping,q["role"],q["contexts"],bits))
            _,truth,bias = environment(b)
            fns = {}
            for (seed,rows),t,g,a,width,code,bit in decisions:
                if seed not in fns:
                    world,order = scene(seed)
                    z = next(y for y in order if (order[0]^y).bit_count()==d and
                             all((v^y).bit_count()>1 for v,_ in rows))
                    fns[seed] = decoder(rows,z,[world[z][i] for i in truth],mapping)
                rng = Random(100*seed+6*t+g)
                target = (t,g)[bias^int(rng.randrange(8)==0)]
                guard = rng.choice(sorted(set(range(6))-{t,g}))
                score = fns[seed](t,g,a,truth.index(target),truth.index(guard))
                row = next(rows_out)
                check(width==row[7][6] and select(score,code,bit)==row[8][6])
                count+=1
        check(next(rows_out,None) is None)
    print(count,"bound widths and actions checked")
