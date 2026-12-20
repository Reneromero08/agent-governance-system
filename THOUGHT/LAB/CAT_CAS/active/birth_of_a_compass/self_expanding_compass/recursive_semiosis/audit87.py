"""Directly integrate all three hypotheses on sample cases and audit every decision.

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
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from random import Random
from audit84 import extensions
from run87 import ARMS, HERE, TEST, check, environment, scene, source, decoder, select
from allocate87 import stakes, schedule, FAIL
from risk87 import planner, encode
from math import prod
from source85 import choose
def direct(rows,t,g,a,role):
    x,origin = rows[0]
    u = x^(1<<a)
    rng = Random(860000+x)
    zs = []
    for d in (3,5):
        eligible = [y for y in range(256) if (x^y).bit_count()==d and
                    min((y^v).bit_count() for v,_ in rows)>=2]
        zs.extend(rng.sample(eligible,2))
    mass = extensions(dict(rows),[v for v,_ in rows])
    failures = (0,1,3)
    S = {h:{t:((u,origin[t]^(h//2)),),g:((u,origin[g]^(h%2)),)} for h in failures}
    F = sum(mass(t,o[t])*mass(g,o[g]) for o in S.values())
    losses = [Fraction(0)]*4
    if not F:
        return [0.0]*4
    for k in sorted(set(range(6))-{t,g}):
        raw = [0]*4
        for z in zs:
            for new in (t,g):
                weight = 7 if new==(t,g)[role] else 1
                other = g if new==t else t
                norm = 0
                for v,b,c in product(range(2),repeat=3):
                    J = {}
                    for h,o in S.items():
                        left = o[new]+((z,v),)
                        factor = mass(other,o[other]+((z,b),))
                        norm += factor*mass(new,left)*mass(k,((z,c),))
                        J[h] = [factor*mass(new,left+((y,1-v),))*mass(k,((z,c),(y,c)))
                                for y in (z^(1<<i) for i in range(8))]
                    perfect = sum(max(row) for row in J.values())
                    raw[3]+=weight*(perfect-max(map(sum,zip(*J.values()))))
                    for code,separate in enumerate((3,0,1)):
                        merged = [J[h] for h in failures if h!=separate]
                        best = max(J[separate])+max(map(sum,zip(*merged)))
                        raw[code] += weight*(perfect-best)
                check(norm==F*mass(k,()))
        for code in range(4):
            losses[code]+=Fraction(raw[code],128*F*mass(k,()))
    mass.cache_clear()
    return losses




def audit():
    blocks = json.loads((HERE/"source87.json").read_text())
    hidden = iter(json.loads((HERE/"verification87.json").read_text()))
    logs = json.loads((HERE/"traces87.json").read_text())
    counts = json.loads((HERE/"counts87.json").read_text())
    fit = json.loads((HERE/"fit81.json").read_text())["full"]
    for name,start,d in (("near87",128,3),("far87",160,5)):
        traces = iter(logs[name])
        c = Counter()
        for b in range(start,start+32):
            block = blocks[b-128]
            _,truth,preferred = environment(b)
            role,mapping = block["role"],block["mapping"]
            machines = []
            for j in range(8):
                seed = 786004+12*b+j
                w,order = scene(seed)
                rows = source(w,order)
                x = order[0]
                z = next(v for v in order if (x^v).bit_count()==d and
                         all((v^r).bit_count()>1 for r,_ in rows))
                act = {(t,g):first[0] for t,g,_,_,first in choose(rows,fit,False)}
                fn = decoder(rows,z,[w[z][i] for i in truth],mapping)
                machines.append((seed,w,rows,z,act,fn,planner(rows,role)))
            offset = 0
            inspected = False
            for pair,ctx in zip(TEST,block["contexts"],strict=True):
                t,g = pair
                expected,hs,items = [],[],[]
                for j,(_,w,rows,z,actions,_,plan) in enumerate(machines):
                    a = actions[pair]
                    x = rows[0][0]
                    y = w[x^(1<<a)]
                    h = 2*(y[t]^w[x][t])+(y[g]^w[x][g])
                    if h!=2:
                        expected.append([j,a])
                        hs.append(h)
                        item = plan(t,g,a)
                        items.append(item)
                        if not inspected:
                            losses = direct(rows,t,g,a,role)
                            check((losses[3],min(losses[:3]))==item[1:3])
                            inspected = True
                check(ctx==expected and hs==next(hidden))
                weights = [stakes(b,t,g)[j] for j,a in ctx]
                n = len(ctx)
                layouts = []
                for arm in ARMS:
                    layout = schedule(items,weights,arm)
                    if arm!="full":
                        check(prod(r for r,_ in layout)<=2**n)
                    payload = sum((FAIL.index(h) if r==3 else encode(code,h))*
                                  prod(k for k,_ in layout[i+1:])
                                  for i,((r,code),h) in enumerate(zip(layout,hs,strict=True)))
                    k = 2 if arm=="full" else 1
                    check(payload==int(block["streams"][arm][k*offset:k*(offset+n)] or "0",2))
                    layouts.append(layout)
                offset+=n
                for pos,(j,a) in enumerate(ctx):
                    seed,w,_,z,_,fn,_ = machines[j]
                    rng = Random(100*seed+6*t+g)
                    target = pair[preferred^int(rng.randrange(8)==0)]
                    guard = rng.choice(sorted(set(range(6))-{t,g}))
                    T,G = truth.index(target),truth.index(guard)
                    M = fn(t,g,a,T,G)
                    actions,values,widths = [],[],[]
                    tier = "high" if weights[pos]==32 else "ordinary"
                    c[tier]+=1
                    for arm,layout in zip(ARMS,layouts,strict=True):
                        r,code = layout[pos]
                        i = select(M,code,encode(code,hs[pos]))
                        y = w[z^(1<<i)]
                        ok = int(w[z][target]!=y[target] and w[z][guard]==y[guard])
                        actions.append(i)
                        values.append(ok)
                        widths.append(r-1)
                        c[arm]+=weights[pos]*ok
                        c[arm+"_"+tier]+=ok
                        c[arm+"_"+tier+str(r-1)]+=1
                    check(next(traces)==[seed,t,g,z,T,G,weights[pos],widths,actions,values])
            check(inspected)
        check(next(traces,None) is None and all(counts[name][k]==v for k,v in c.items()))
        print(name,"verified",c["high"]+c["ordinary"],flush=True)
    check(next(hidden,None) is None)


if __name__=="__main__":
    audit()
