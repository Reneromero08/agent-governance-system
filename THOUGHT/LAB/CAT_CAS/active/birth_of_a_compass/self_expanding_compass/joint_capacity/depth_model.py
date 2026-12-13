"""Generate public counter predictions and isolate a changed branch before selecting any observation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which lost distinctions to follow when individual omissions fail to diagnose a stalled schedule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synchronous software stopping trees with binary depth counters and independently checked observation budgets
"""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

from queues import generate

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"timed_receipts"))
from choose_time import PARENT,build,check,cli,digest,ident,model,pack,previous,prior,reopen
from fast_tree import corners,dictionary,parts
from required_bits import price_classes
from geometry import envelope,open_record,transition

EARLIER = "b8d832ccfcea5f664b49914e3fb667914d0a70e7d251023698ea84748448ac58"


def save(name,raw,write):
    path = ROOT/name
    if write and not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)
    check(path.read_bytes()==raw,"Replay mismatch "+name)
    print(name,digest(raw),flush=True)
    return digest(raw)


def replace_pairs(tree):
    # Resplit just the three-world groups at the second layer.
    # At spacing one the first live world has no live neighbour.
    # A legal pair action then hits only that world, separating
    # both its signs while leaving both signs of the remainder.
    s = 1<<tree["rank"]
    old = tree["nodes"]
    entries = dictionary()["entries"]
    mask = previous()[1][0]
    nodes = []
    pending = [(0,None,None,0,None)]
    depths = []
    replaced = 0
    while pending:
        source,parent,port,depth,new = pending.pop()
        index = len(nodes)
        if parent is not None:
            nodes[parent]["next"][port] = index
        if source is not None:
            rec = old[source]
            new = int(rec["family"],16)
            if new.bit_count()==6 and rec["act"][0]==2:
                source = None
                replaced += 1
        out = dict(family=hex(new))
        nodes.append(out)
        if new.bit_count()==1:
            depths.append(depth)
            continue
        out["next"] = [None]*4
        if source is not None:
            out["act"] = rec["act"]
            for z,i in reversed(list(enumerate(rec["next"]))):
                if i is not None:
                    pending.append((i,index,z,depth+1,None))
            continue
        w = ((new&-new).bit_length()-1)//2
        a,b = (w%s)&~1,(w//s)&~1
        sites = corners(s,1,a,b)
        j = next(i for i,t in enumerate(entries) if mask>>t["orbit"]&1
                 and t["prediction"][sites.index(w)]==2)
        cells = parts(new,sites,entries[j]["prediction"])
        check([v.bit_count() for v in cells]==[new.bit_count()-2,1,1,0],"Bad local split")
        out["act"] = 1,a,b,j
        for z,v in reversed(list(enumerate(cells))):
            if v:
                pending.append((None,index,z,depth+1,v))
    check(replaced==s*s//16 and len(depths)==2*s*s,"Wrong population")
    return dict(rank=tree["rank"],nodes=nodes,maximum=max(depths),total=sum(depths),replaced=replaced)


@lru_cache(None)
def search(r,changed):
    tree = build(r,previous()[1])
    return replace_pairs(tree) if changed else tree


@lru_cache(None)
def inspect(r,changed):
    tree = search(r,changed)
    n = 4**r
    # Compare the reader's inherited model with its public plan
    # before applying the model to a new installation.
    forecast = model(r)
    fixed = np.zeros(tree["maximum"],dtype=np.uint16)
    pairs = Counter()
    todo = [(0,0)]
    both = ((1<<(2*n))-1)//3
    while todo:
        i,d = todo.pop()
        node = tree["nodes"][i]
        if "act" not in node:
            continue
        todo.extend((j,d+1) for j in node["next"] if j is not None)
        g = int(node["family"],16)
        if g&(g>>1)&both:
            fixed[d] += g.bit_count()
        else:
            a,b = (g&-g).bit_length()-1,g.bit_length()-1
            check(g.bit_count()==2 and a%2==b%2,"Unrecognized decision cost")
            pairs[d,a//2,b//2] += 2
    known = Counter({e:prior()[1][1] for e in forecast.edges})
    actual = Counter()
    for (d,x,y),amount in pairs.items():
        actual[x,y] += amount
    check(actual and set(actual.values())=={prior()[1][1]},"Unknown charge")
    if actual!=known:
        forecast.edges = sorted(actual)
        sites = set(actual)
        forecast.tie = sum(all((min(x^u,y^u),max(x^u,y^u)) in sites for x,y in sites)
                           for u in range(n))
    labels = price_classes(forecast)
    check(forecast.tie==2 and len(set(labels))==n//2,"Changed quotient")
    detail = dict(tree=ident(tree["nodes"]),nodes=len(tree["nodes"]),steps=len(fixed),
                  predicted=len(known),actual=len(actual),reconstructed=actual!=known,
                  missing=ident(sorted((known-actual).items())),base=int(fixed.sum()),
                  classes=ident(labels),pairs=ident(sorted(actual.items())))
    return fixed,pairs,detail


def service(r,changed,job):
    fixed,pairs,detail = inspect(r,changed)
    q,flip = job
    x = np.arange(4**r,dtype=np.uint16)
    f = np.zeros(len(x),dtype=np.uint8)
    for a,b in q:
        f ^= ((x>>a)&(x>>b)&1).astype(np.uint8)
    for i in range(2*r):
        if flip>>i&1:
            f ^= (x>>i&1).astype(np.uint8)
    table = np.repeat(fixed[:,None],len(x),axis=1)
    for (d,a,b),weight in pairs.items():
        table[d] += weight*(f[x^a]^f[x^b])
    total = table.sum(axis=0)
    check(not np.ptp(total),"Price depends on placement")
    return table,int(total[0])


def compress(r,table):
    # Extract candidate affine coefficients from public predictions
    # at zero and the coordinate vectors. Reject a discrepancy on
    # any other possible translation.
    n = 4**r
    axis = [1<<i for i in range(2*r)]
    bank = {}
    observed = {}
    tests = 0
    for d in np.flatnonzero(np.ptp(table,axis=1)).tolist():
        row = table[d]
        for j in range((2*n).bit_length()):
            bits = row>>j&1
            if not np.ptp(bits):
                continue
            tests += 1
            offset = int(bits[0])
            mask = sum(k for k in axis if int(bits[k])!=offset)
            if mask not in observed:
                observed[mask] = np.array([(w&mask).bit_count()&1 for w in range(n)],dtype=np.uint16)
            check(mask and not mask&(1<<(r-1)) and np.array_equal(bits,observed[mask]^offset),
                  "Non-affine or finer observation")
            bank.setdefault(mask,[d,j,offset])
    return [[m,*addr] for m,addr in bank.items()],tests


def predict(spec):
    r,changed,kind,seed = spec
    jobs = generate(*spec)
    rows = []
    for job in jobs:
        array,total = service(r,changed,job)
        channels,tests = compress(r,array)
        rows.append(dict(price=total,contrast=channels,count=tests,
                         prediction=digest(array.astype("<u2",copy=False).tobytes())))
    return dict(spec=spec,public=inspect(r,changed)[2],jobs=ident(jobs),rows=rows)


def bank(data):
    return [[c[0] for c in row["contrast"]] for row in data["rows"]]
