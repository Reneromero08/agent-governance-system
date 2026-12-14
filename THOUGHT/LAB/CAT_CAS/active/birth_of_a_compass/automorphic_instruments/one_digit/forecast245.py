"""Count public code lengths on every quartet using compiled integer tests.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh forecast245.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize shared measurements to schedule a zero-error rank code
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four-packet calibration on the 76 archived Picard levels
OFF-FRAME: separates specified rival assignments under the saved probe 7 model
"""
from collections import Counter,defaultdict
from itertools import combinations
from math import comb
import numpy as np

from bound235 import load,pins
from codes245 import obstruction,book,proof,public_price,mask
from fit244 import CUT,wave
from inspect240 import columns
from peel227 import encoded,save,need,mode,lock,digest
from screen242 import source
from train245 import FILE,SOURCES,public,features,BUDGET,C

OUT = "forecast245.json"
PANELS = ("early","late","mixed","historical","all")
NAMES = ("active","passive")


def frozen():
    t = load(FILE)
    need(t["inputs"]==pins(*SOURCES) and lock(FILE)==encoded(t),"Calibration changed")
    models = [t["fit"][k] for k in NAMES]
    tables = [public_price(m,t["edges"]) for m in models]
    return t["edges"],models,tables


def compiled(centers,models):
    # Apply precisely the emitted expressions. Their sparse support permits
    # pretabulation in pairs using Python integers, with no float thresholds.
    n = len(centers)
    values = sorted(C*x for x in centers)
    need(len(set(values))==n,"Unresolved tie")
    tables = defaultdict(lambda:np.zeros((n,n),dtype=np.uint16))
    tests = [f for m in models for f in m["atoms"]]
    need(len(tests)<=16,"Mask overflow")
    for k,f in enumerate(tests):
        i,j = (idx for idx,a in enumerate(f[:4]) if a)
        off = sum(a*x for a,x in zip(f[4:],BUDGET,strict=True))
        tab = tables[i,j]
        flag = 1<<k
        for a,b in combinations(range(n),2):
            if f[i]*values[a]+f[j]*values[b]+off>=0:
                tab[a,b] |= flag
    # Vectorize over all ordered third and fourth positions at once.
    # Array values encode memberships only, never coordinates.
    counts = np.zeros(1<<len(tests),dtype=np.int64)
    u,v = np.triu_indices(n,1)
    for b in range(1,n-2):
        start = int(np.searchsorted(u,b+1))
        for a in range(b):
            ix = [a,b,u[start:],v[start:]]
            pattern = 0
            for (i,j),table in tables.items():
                pattern = pattern | table[ix[i],ix[j]]
            counts += np.bincount(pattern,minlength=len(counts))
    need(int(counts.sum())==comb(n,4),"Combinatorial coverage")
    m = len(models[0]["atoms"])
    return Counter({(i%2**m,i//2**m):int(k) for i,k in enumerate(counts) if k})


def summary(counts,tables):
    costs,passive = Counter(),Counter()
    stats = Counter()
    union = set()
    for (i,j),n in sorted(counts.items()):
        a,b = tables[0][i],tables[1][j]
        union.update(a)
        costs[book(a)["bits"]] += n
        passive[book(b)["bits"]] += n
        stats["contexts_wrong"] += n*(a!=b)
        stats["missing_edges"] += n*len(a-b)
        stats["spurious_edges"] += n*len(b-a)
        code = book(b)["code"]
        stats["unsafe_contexts"] += n*any(code[u]==code[v] for u,v in a)
    total = sum(counts.values())
    return dict(total=total,widths=dict(costs),passive_widths=dict(passive),
                public_bits=sum(k*n for k,n in costs.items()),
                active_nonzero=total-costs[0],fixed=proof(frozenset(union)),
                passive_errors=dict(stats),joint=[[i,j,n] for (i,j),n in sorted(counts.items())])


def forecast():
    edges,models,tables = frozen()
    checks = [obstruction(m,edges) for m in models]
    gas,_ = source("mixed")
    _,sha = wave(len(gas)//2)
    need(sha==load("grade244.json")["wave"],"Wave tape changed")
    tags = {}
    used = set()
    for tag in ("nominal","stress"):
        centers = public(columns(gas,(7,),tag=="stress"))
        train = compiled(centers[:CUT],models)
        late = compiled(centers[CUT:],models)
        full = compiled(centers,models)
        used.update(i for i,j in full)
        mixed = full-train-late
        need(train+late+mixed==full,"Split counts")
        records = {}
        for p,panel in zip(PANELS,(train,late,mixed,late+mixed,full),strict=True):
            r = summary(panel,tables)
            records[p] = r
            print(tag,p,r["widths"],r["public_bits"],"fixed",r["fixed"]["bits"],
                  "passive",r["passive_errors"],flush=True)
        tags[tag] = dict(panels=records,reports=digest(encoded(centers)))
    books = {i:dict(edges=len(tables[0][i]),**proof(tables[0][i])) for i in sorted(used)}
    need(all(t["capacity_lower"]==t["symbols"] for t in books.values()),"Check lower bound")
    print("Algebra",checks,"books",[(k,r["symbols"]) for k,r in books.items()])
    return dict(inputs=pins(FILE,"forecast245.py","codes245.py","reader244.py",
                            "screen242.py","grade244.json","gas242.json","companion242.json"),
                certificate=checks,wave=sha,books=books,results=tags)


if __name__=="__main__":
    write = mode()
    save(OUT,encoded(forecast()),write)
