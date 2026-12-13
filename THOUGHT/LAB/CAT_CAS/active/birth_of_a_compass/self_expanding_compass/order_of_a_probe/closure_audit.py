"""Retrospective upper bounds on a single extra question from the full sign product family.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, detect a lost distinction in earlier trials and learn how to expose it on new menus
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from collections import Counter,defaultdict
from dataclasses import replace
from hashlib import sha256
from itertools import combinations,product
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"learning_to_inquire"))
from panels_inquiry import draw
sys.path.insert(0,str(ROOT.parent/"self_challenge"))
from ceiling import analyze as verify

PLAN = "6b3942dfcfc38f11da654b0a36cf417c78a8a2cccf428361ca9d05f7794f4788"


def require(x):
    if not x:
        raise ValueError("Mismatch in the closure audit")


def packed(values):
    return sum(int(v)<<k for k,v in enumerate(values))


def analyze(w):
    n = len(w.roles)
    require(n==16 and set(Counter(w.roles).values())=={2})
    require(set(w.roles)==set(product(range(2),range(4))))
    mask = (1<<n)-1
    def normalize(col):
        return col^mask if col&1 else col
    source = [packed(v!=c[0] for v in c) for c in w.decks]
    require(len(source)==10)
    conflicting = [(i,j) for i,j in combinations(range(n),2)
                   if w.roles[i][0]==w.roles[j][0] and w.roles[i]!=w.roles[j]]
    def pending(col):
        return [(i,j) for i,j in conflicting if not ((col>>i)^(col>>j))&1]
    def works(col,pairs):
        return all(((col>>i)^(col>>j))&1 for i,j in pairs)
    def adaptive(first):
        left = pending(first)
        return all(any(works(q,branch) for q in source) for branch in (
                    [(i,j) for i,j in left if (first>>i)&1==b] for b in (0,1)))
    # No single cut separates more than half the rows against the other
    # half within each context. Equality in the conflict count further
    # requires zero split between copies of each answer.
    modes = list(combinations(range(4),2))
    maximal = {normalize(packed(y in selections[g] for g,y in w.roles))
               for selections in product(modes,repeat=2)}
    require(len(maximal)==18 and all(len(pending(z))==16 for z in maximal))
    require(all((c in maximal)==(len(pending(c))==16) and len(pending(c))>=16 for c in source))
    require(any(works(a,pending(b)) for a,b in combinations(source,2)))
    require(all(adaptive(q) for q in source if q in maximal))
    # An extra bit can only spoil waiting by winning first place. It
    # cannot obstruct an already valid continuation. If chosen first
    # it is constant in each branch so offers no new second split.
    decisive = {q for q in maximal if not adaptive(q)}
    for q in maximal:
        # No new row distinctions unavailable to the original inputs.
        # Existence of an extension is weaker than learning that map.
        lookup = {}
        for k in range(n):
            x = tuple(c>>k&1 for c in source)
            require(lookup.setdefault(x,q>>k&1)==q>>k&1)
        col = tuple(q>>k&1 for k in range(n))
        z = replace(w,decks=(col,)+w.decks,prices=(1,)+w.prices)
        _,won,_ = verify(z)(list(range(11)))
        require(won==[int(q not in decisive),1])
    layers = defaultdict(set)
    for k in range(1,len(source)+1):
        for indices in combinations(range(len(source)),k):
            v = 0
            for i in indices:
                v ^= source[i]
            layers[k].add(v)
    span = set.union(*layers.values())|{0}
    require(all((a^q) in span for a in span for q in source))
    count = [len(layers[i] & decisive) for i in range(1,len(source)+1)]
    return dict(span=len(span),maxima=len(maximal),useful=len(decisive),
                representable=len(span & decisive),by_length=count,
                least=next((i for i,c in enumerate(count,1) if c),None))


def main():
    raw = (ROOT/"plans.holo").read_bytes()
    require(sha256(raw).hexdigest()==PLAN)
    rows = json.loads(raw)["geometry"]["coordinates"]["data"]["rows"]
    results = []
    for i,row in enumerate(rows[192:]):
        seed = 841030000+i
        require(row["level"]==3 and row["seed"]==seed and row["opportunities"]==dict(
                offers=495,split=495,decisive=0))
        w = draw(2,seed)
        audit = analyze(w)
        require(audit["by_length"][1]==0)
        results.append(dict(seed=seed,**audit))
    require(len(results)==64)
    totals = dict(full=sum(q["representable"]>0 for q in results),
                  arbitrary=sum(q["useful"]>0 for q in results))
    print(totals,Counter(q["least"] for q in results),Counter(q["useful"] for q in results))
    return dict(source=PLAN,totals=totals,rows=results)


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]))
    data = json.dumps(main(),sort_keys=True,separators=(",",":"))+"\n"
    path = ROOT/"closure.json"
    if sys.argv[1]=="record" and not path.exists():
        with path.open("x") as stream:
            stream.write(data)
    require(path.read_text()==data)
