"""Directly integrate all three hypotheses on sample cases and audit every decision.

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
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from random import Random
from audit84 import extensions
from run86 import ARMS, HERE, TEST, check, environment, scene, source, decoder, select
from reader86 import encode, ORDER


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
    losses = [Fraction(0)]*3
    if not F:
        return [0.0]*3
    for k in sorted(set(range(6))-{t,g}):
        raw = [0]*3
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
                    for code,separate in enumerate((3,0,1)):
                        merged = [J[h] for h in failures if h!=separate]
                        best = max(J[separate])+max(map(sum,zip(*merged)))
                        raw[code] += weight*(perfect-best)
                check(norm==F*mass(k,()))
        for code in range(3):
            losses[code]+=Fraction(raw[code],128*F*mass(k,()))
    mass.cache_clear()
    return list(map(float,losses))


def audit():
    predictions = iter(json.loads((HERE/"predictions86.json").read_text()))
    blocks = json.loads((HERE/"source86.json").read_text())
    traces = json.loads((HERE/"traces86.json").read_text())
    counts = json.loads((HERE/"counts86.json").read_text())
    for name,start in (("near86",64),("far86",96)):
        logs = iter(traces[name])
        c = Counter()
        for b in range(start,start+32):
            block = blocks[b-64]
            _,truth,preferred = environment(b)
            records = iter(block["records"])
            index = 0
            for j in range(8):
                seed = 786004+12*b+j
                w,order = scene(seed)
                x = order[0]
                rows = source(w,order)
                z = next(y for y in order if (x^y).bit_count()==(3 if start==64 else 5)
                         and all((y^r).bit_count()>1 for r,_ in rows))
                fn = decoder(rows,z,[w[z][i] for i in truth],block["mapping"])
                for pos,(t,g) in enumerate(TEST):
                    a,h = next(records)
                    codes,losses,worst = next(predictions)
                    if j==0 and pos==b%len(TEST):
                        check(direct(rows,t,g,a,block["role"])==losses)
                    check(h==sum((w[x][i]^w[x^(1<<a)][i])*k for i,k in ((t,2),(g,1))))
                    if h==2:
                        continue
                    row = next(logs)
                    rr = Random(100*seed+6*t+g)
                    target = (t,g)[preferred^int(rr.randrange(8)==0)]
                    guard = rr.choice(sorted(set(range(6))-{t,g}))
                    T,G = truth.index(target),truth.index(guard)
                    check(row[:6]==[seed,t,g,z,T,G])
                    chosen = min(ORDER,key=losses.__getitem__)
                    check(losses[codes[0]]==losses[chosen])
                    bit = int(block["streams"][0][index])
                    check(bit==encode(codes[0],h))
                    scores = fn(t,g,a,T,G)
                    check(select(scores,codes[0],bit)==row[6][0])
                    for arm,i,win in zip(ARMS,row[6],row[7],strict=True):
                        y = w[z^(1<<i)]
                        check(win==int(y[target]!=w[z][target] and y[guard]==w[z][guard]))
                        c[arm]+=win
                    c["codes_differ"]+=int(codes[0]!=codes[1])
                    if losses[worst]>0:
                        c["positive"]+=1
                        c["worst_"+str(worst)]+=1
                        c["best_"+str(codes[0])]+=1
                    if row[7][0] and not row[7][3] and not row[7][5] and not c["example"]:
                        print("witness",row,codes,losses,h,block["role"])
                        c["example"]+=1
                    index+=1
        check(next(logs,None) is None and all(c[k]==counts[name][k] for k in ARMS))
        print(name,c,flush=True)
    check(next(predictions,None) is None)


if __name__=="__main__":
    audit()
