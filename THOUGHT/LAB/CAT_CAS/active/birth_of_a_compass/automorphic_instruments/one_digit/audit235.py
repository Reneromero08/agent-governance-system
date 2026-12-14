"""Check all public prefix rotations and the smallest retrospective query certificates.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit235.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 orient a Gaussian catalogue from two individually balanced prime pairs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed differences of two Gaussian prime pairs under independent row order
OFF-FRAME: calibrates a relative sign from measured magnitudes on a supplied branch
"""

from collections import Counter
from fractions import Fraction as Q
from itertools import permutations,product
from math import comb

from bound235 import load,pins
from read235 import SHELL,first,extend,box
from peel227 import need,save,mode,encoded

SRC = ("bound235.json","blind235.json","panel235.json","grade235.json","read235.py",
       "bound235.py","blind234.py","peel227.py","audit235.py")


def rotations():
    # Public, independent shift in 0..24 of any of the 25 possible messages.
    # Split the last nine 4-bit words into the 18 strings 01110..11111.
    words = [format(i,"04b") for i in range(7)]+[format(i,"05b") for i in range(14,32)]
    need(len(set(words))==25 and all(not x.startswith(y) for x in words for y in words
                                      if x!=y),"Ambiguous prefix")
    cost = []
    for symbol in range(25):
        used = 0
        for shift in range(25):
            text = words[(symbol+shift)%25]
            decoded = next(i for i,w in enumerate(words) if text.startswith(w))
            need((decoded-shift)%25==symbol,"Decode")
            used += len(text)
        cost.append(used)
    need(set(cost)=={118},"Price")
    return dict(words=words,sums=cost)


def boundary():
    # Number of subsets needing a sign at all, counted by membership imbalance.
    return {str(k):comb(6,k)*2**k*2**(6-k)-int(k==0) for k in range(7)}


def mincost(group,readers,stress):
    # Retrospective. Work with direct-frame observations. Enumerate
    # the actual opposite-frame candidate permutations, including ties.
    # A mask of possible permutations remains for each individual pair
    # of row depths. The intersection of all nine masks must be empty.
    nodes = []
    for rows,r in zip(group,readers,strict=True):
        table = []
        for row in rows:
            x,c = first(row,r,stress)
            intervals = [SHELL]
            for j in (1,2,3):
                intervals.append(extend(row,r,stress,j,intervals[-1]))
            table.append((box(x,c),intervals))
        nodes.append(table)
    a,b = nodes
    def mirror(u,v):
        return u[0]+v[0]<=0<=u[1]+v[1]
    pi = [p for p in permutations(range(3)) if all(mirror(a[i][0],b[j][0])
                                                    for i,j in enumerate(p))]
    need(pi,"First prime alone violated balance")
    boxes = []
    for i in range(3):
        cells = []
        for j in range(3):
            free = sum(1<<k for k,p in enumerate(pi) if p[i]!=j)
            all_bits = (1<<len(pi))-1
            cells.append([[all_bits if mirror(u,v) else free for v in b[j][1]] for u in a[i][1]])
        boxes.append(cells)
    def forced(d):
        bits = all_bits
        for i,u in enumerate(d[:3]):
            for j,v in enumerate(d[3:]):
                bits &= boxes[i][j][u][v]
        return not bits
    if not forced((3,)*6):
        return None
    return min(sum(d) for d in product(range(4),repeat=6) if forced(d))


def study(p,reads,b,g,trial):
    stress = trial=="pressure"
    hist = Counter()
    extra = matched = optimum = 0
    for rows,pair in zip(p["triple"],b["triple"],strict=True):
        m = mincost(rows,reads,stress)
        decision,actual = pair[0]["weak"]
        need((m is not None)==bool(decision),"Counterfactual mismatch")
        hist[str(m)] += 1
        if m is not None:
            need(2<=m<=actual,"Impossible optimum")
            matched += int(actual==m)
            optimum += m
            extra += actual
    active = [f[0]["coin"]["active"] for f in b["sample"]]
    hyper = g["public"]["rates"]
    for d in (1,3,7,15):
        miss = sum(comb(24-h,d) for h in active)
        need(miss==hyper[str(d)]["possible"]-hyper[str(d)]["total"],"Subset count")
    return dict(hist=hist,matched=matched,optimum=optimum,spent_on_success=extra,
                active=active)


def run(write):
    src = pins(*SRC)
    d,b,p,g = [load(k) for k in SRC[:4]]
    scores = {t:study(p,d["readers"],r,g["results"][t],t) for t,r in b["results"].items()}
    print(scores)
    table = boundary()
    need(sum(table.values())==4095 and table["0"]==63,"Masks")
    save("audit235.json",encoded(dict(inputs=src,code=rotations(),masks=table,
                                      cases=scores)),write)


if __name__=="__main__":
    run(mode())
