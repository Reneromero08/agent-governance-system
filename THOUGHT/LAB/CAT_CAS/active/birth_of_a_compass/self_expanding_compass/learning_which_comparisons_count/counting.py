"""Find an empirical model of incomplete searches and optimize it on small proxy shapes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn what makes a partial search informative and use that model to change the search order
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite search orders in a binary measurement language
"""
from fractions import Fraction
from itertools import combinations,product
from math import comb
from rank_orders import order,check,validate


def masks(m,k,program,num):
    return [sum(1<<j for j in z) for z in order(m,k,program,num)]


def simulate(left,right,m):
    # Identity responses. A hidden target has weight five. Probe
    # an actual index for each possible target, including misses.
    keys = set(left)
    hits = work = 0
    for z in combinations(range(m),5):
        t = sum(1<<j for j in z)
        for b in right:
            work += 1
            if t^b in keys:
                hits += 1
                break
    return hits,work


def metric(program,L,R):
    gate,read = program
    values = set()
    for a,b in product(L,R):
        if (True,a&b==0,a&b!=0,(a&b).bit_count()==1)[gate]:
            values.add(((a,b),a,b,a^b)[read])
    return len(values)


def infer():
    rules = list(product(range(4),repeat=2))
    trace = []
    cost = 0
    for m,i,j in ((6,1,1),(6,4,5),(7,2,7),(8,13,18),(9,3,24),(10,6,17)):
        left,right = masks(m,2,0,i),masks(m,3,0,j)
        hits,work = simulate(left,right,m)
        cost += work
        predictions = [metric(r,left,right) for r in rules]
        rules = [r for r,v in zip(rules,predictions,strict=True) if v==hits]
        trace.append([m,i,j,hits,work,predictions,[list(r) for r in rules]])
    check(len(rules)==1,"Hit model ambiguous")
    law, = rules
    # New input shapes and different ordering programs.
    count = 0
    for m,i,j in product((11,12),(7,19,42),(9,32)):
        a,b = masks(m,2,(m+i)%8,i),masks(m,3,(j+m)%8,j)
        hits,work = simulate(a,b,m)
        check(hits==metric(law,a,b),"Unstable explanation")
        cost += work
        count += 1
    return list(law),trace,cost,count


def branch(gate,x,y,i,j):
    return int((False,2*i>=x,3*i>=2*x,4*i>=3*x,10*j>=y,6*j>=y,4*j>=y,
                i*y>=3*j*x)[gate])


def pick(code,x,y,i,j):
    if not code:
        return [0,0]
    at = 1+2*branch(code[0],x,y,i,j)
    return code[at:at+2]


def learn(contrast):
    check(set(contrast)=={"a","b","slots","unread","usual","extended","x","y"} and
          not contrast["usual"] and contrast["extended"] and (contrast["a"],contrast["b"])==(2,3)
          and contrast["slots"]<contrast["x"] and 0<contrast["unread"]<contrast["y"],
          "No incomplete-layer evidence")
    law,trace,work,extra = infer()
    options = list(product(range(8),repeat=2))
    records = []
    comparisons = 0
    for m,h,v in product((10,12,14),(40,55,70,90),(4,9,16,25)):
        x,y = comb(m,2),comb(m,3)
        i,j = x*h//100,y*v//100
        left = [masks(m,2,k,i) for k in range(8)]
        right = [masks(m,3,k,j) for k in range(8)]
        forecast = [metric(law,left[p],right[q]) for p,q in options]
        comparisons += i*j*len(options)
        records.append(dict(shape=[x,y,i,j],total=comb(m,5),scores=forecast))
    fits = []
    for gate in range(8):
        total = 0
        code = [gate]
        for flag in (0,1):
            subset = [z for z in records if branch(gate,*z["shape"])==flag]
            weights = [sum(Fraction(z["scores"][k],z["total"]) for z in subset)
                       for k in range(len(options))]
            best = max(weights)
            total += best
            code.extend(options[weights.index(best)])
        fits.append((total,code))
    value,code = max(fits,key=lambda r:r[0])
    base = sum(Fraction(z["scores"][0],z["total"]) for z in records)
    check(value>base,"No proxy improvement")
    return dict(model=law,code=code,constant=fits[0][1],refutations=trace,probes=work,
                validate=validate(),extrapolations=extra,comparisons=comparisons,records=records,
                base=str(base/len(records)),fits=[[str(v/len(records)),c] for v,c in fits])
