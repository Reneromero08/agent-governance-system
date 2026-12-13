"""Check minimality independently by merging answer cells that share an input signature.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn from the mistakes of the ranking that selects the next sign operation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from revision import check
from sign_worlds import sources
from ceiling import analyze

PIN = "ef6504cf13d1b7ade148d917e5ab5ec2fdfc384fd5152c3547eeefdaf2b17e60"


def colorings(w,subset):
    # Collapse answers (including their replicas) connected by equality
    # of an observed signature. Every permissible bit is constant on each
    # resulting component. Enumerate both colors, up to global exchange.
    cells = [4*g+y for g,y in w.roles]
    label = list(range(32))
    seen = {}
    for i,c in enumerate(cells):
        sig = tuple(w.decks[k][i] for k in subset)
        a,b = label[c],label[seen.setdefault(sig,c)]
        if a!=b:
            label = [b if v==a else v for v in label]
    blocks = sorted(set(label),key=lambda x:-label.count(x))
    weights = [sum(1<<i for i,b in enumerate(label) if b==a) for a in blocks]
    mask = [15<<(4*g) for g in range(8)]
    if any((c&m).bit_count()>2 for c in weights for m in mask):
        return
    def fill(j,p,q):
        if j==len(weights):
            yield p
            return
        for a,b in ((p|weights[j],q),(p,q|weights[j])):
            if all((a&m).bit_count()<=2 and (b&m).bit_count()<=2 for m in mask):
                yield from fill(j+1,a,b)
    yield from fill(1,weights[0],0)


def verify(w,item):
    # Mono columns per answer and opposed outputs per pair are both
    # required in a single follow-up that works in every context.
    possible = {}
    cells = sorted(set(w.roles))
    decks = [[{col[k] for k,c in enumerate(w.roles) if c==r} for r in cells]
             for col in w.decks]
    for g in range(8):
        for i,j in combinations(range(4*g,4*g+4),2):
            possible[g,(1<<i)|(1<<j)] = {q for q,col in enumerate(decks) if not col[i]&col[j]}
    def works(color):
        return set.intersection(*(possible[g,color&(15<<(4*g))] for g in range(8)))
    minimum = item["minimum"]
    check(minimum==len(item["subset"]) and minimum>0,"Missing witness")
    # By extension, any function using still fewer inputs could also
    # be represented on at least one subset of size minimum minus one.
    tests = 0
    shapes = set()
    for subset in combinations(range(len(w.decks)),minimum-1):
        tests += 1
        shapes.update(colorings(w,subset))
    check(tests==item["lower"][-1] and analyze(w)(list(range(10)))[1]==[1,1],
          "Wrong baseline or subset count")
    check(all(works(p) and works(~p) for p in shapes),"Found a smaller diagnostic")
    return tests,len(shapes)


def run():
    raw = (Path(__file__).resolve().parent/"support.json").read_bytes()
    check(sha256(raw).hexdigest()==PIN,"Different minimum claim")
    items = json.loads(raw)["rows"]
    result = []
    for (level,seed,w),row in zip((a for a in sources() if a[0]==4),items,strict=True):
        check(row["seed"]==seed,"Wrong source")
        result.append(verify(w,row))
    print("Subset checks",sum(a for a,b in result),"distinct balanced cuts per case",
          Counter(b for a,b in result))


if __name__=="__main__":
    run()
