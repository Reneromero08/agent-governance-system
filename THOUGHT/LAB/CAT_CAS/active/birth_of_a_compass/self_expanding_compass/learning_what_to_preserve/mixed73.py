"""Analyst diagnostic. Does one additional anonymous column pay on new mixed clocks?

FRAME: bridge
CONSTRUCTION INPUTS: anonymous agreement grids, public row families, parent program, permitted repairs and sampled witness pairs
VERIFICATION INPUTS: sealed decisions, complete drifts, one substitution anywhere, rival policies and restoration
CARRIER: catalytic_tape
REPRO: python -B run73.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can a reader learn which constraints to preserve during repair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic instruments with an opaque calibration channel and a reversible neural register
"""
from collections import Counter,defaultdict
from itertools import combinations
from math import factorial
from random import Random
import json
import sys
from hashlib import sha256
from audit73 import HERE,absolute,compare,PARENT
from worlds73 import draw,keys,device,blind,legal
from induce73 import relations,proposals,stable
from menu73 import TRIALS
from matrix73 import Universe
from grade72 import physical
from reuse73 import search

EXTRA = 73911500


def blocks(tokens):
    classes = defaultdict(list)
    for i,t in enumerate(tokens):
        classes[t].append(i)
    return list(classes.values())


def coordinates(grid):
    # The learner still sees only equality within columns.
    return blocks(zip(*grid,strict=True))


def sensor(z,k,salt):
    # One additional context. No arithmetic labels are released.
    labels = Random(salt).sample(range(len(z)),len(z))
    return [labels[k*v%len(z)] for v in z]


def permitted(rates,bundles,pi):
    # Each old intercept bundle must be assigned whole to some rate group.
    category = {t:i for i,group in enumerate(rates) for t in group}
    inverse = {label:i for i,label in enumerate(pi)}
    return all(len({category[inverse[j]] for j in bundle})==1 for bundle in bundles)


def sample(rates,bundles,seed):
    n = sum(map(len,rates))
    rng = Random(seed)
    width = len(bundles)//len(rates)
    assert len(bundles)==len(rates)*width
    out = [tuple(range(n))]
    for _ in range(TRIALS):
        pi = [None]*n
        order = rng.sample(bundles,len(bundles))
        for j,group in enumerate(rates):
            labels = sum(order[j*width:(j+1)*width],[])
            assert len(labels)==len(group)
            rng.shuffle(labels)
            for t,value in zip(group,labels,strict=True):
                pi[t] = value
        assert sorted(pi)==list(range(n))
        if tuple(pi) not in out:
            out.append(tuple(pi))
    return out


def twins():
    q = 12
    g = [6*(i%2) for i in range(q)]
    z = list(range(q))
    w = z.copy()
    w[2],w[6] = w[6],w[2]
    pi = [1,0,2,3,4,5,7,6,8,9,10,11]
    assert legal(z,g) and legal(w,g)
    assert legal([z[i] for i in pi],g) and not legal([w[i] for i in pi],g)
    assert sensor(z,2,73)!=sensor(w,2,73)
    # Enumerate possible destination six-sets. Every lift of a set
    # to an address permutation has the same legality on that layout.
    rates = coordinates(blind(g,Random(19)))
    old = blocks(sensor(z,2,73))
    assert len(old)==6
    configs = list(combinations(range(q),6))
    count = common = 0
    for group in configs:
        a = list(group)
        b = sorted(set(range(q))-set(group))
        perm = [x for pair in zip(a,b) for x in pair]
        count += legal([z[i] for i in perm],g)
        assert permitted(rates,old,perm)==legal([z[i] for i in perm],g)
        universal = True
        # Every within-rate index pair can be a bundle in a valid layout.
        for same in rates:
            for i,j in combinations(same,2):
                if (i in a)!=(j in a):
                    universal = False
        common += universal
    assert (len(configs),count,common)==(924,20,2)
    print("blind twins and twelve-symbol allocations",len(configs),count,common)


def replay_rejections():
    # Replay the exact development stream, including its RNG prefix.
    rng = Random(732528)
    for q in (9,12,16,18):
        _,g,z = device(q,rng,PARENT)
        grid = blind(g,rng)
        if q==9:
            continue
        edits,_ = proposals(grid,9,79791,1500)
        stream = [v for v in edits if v]+[rng.sample(range(q),q) for _ in range(1500)]
        if q==16:
            continue
        rates = coordinates(grid)
        bundles = blocks(sensor(z,len(rates),73))
        c = relations(grid)[9]
        recovered = 0
        for pi in stream:
            truth = legal([z[i] for i in pi],g)
            assert permitted(rates,bundles,pi)==truth
            recovered += int(truth and not stable(c,pi))
        print("mixed",q,"newly certified",recovered,"of",len(stream))


def study(mode):
    twins()
    replay_rejections()
    rows = []
    tally = defaultdict(Counter)
    paired = Counter()
    for key in keys((12,18),16,EXTRA):
        q = key[0]
        world = draw(*key,EXTRA,PARENT)
        U = Universe(world)
        rec = dict(key=key,failed=U.failed.bit_count())
        rows.append(rec)
        if not U.failed:
            continue
        rates = coordinates(world["grid"])
        k = len(rates)
        h = q//k
        u,g,z = world["device"]
        assert (q,k,h) in ((12,2,6),(18,3,6))
        bundles = blocks(sensor(z,k,world["salt"]+1))
        assert len(bundles)==h and all(len(b)==k for b in bundles)
        for name,parts in (("groups",rates),("bundles",bundles)):
            perms = sample(rates,parts,world["salt"])
            assert all(permitted(rates,bundles,pi) and U.compatible(pi) for pi in perms)
            U.cache = {}
            n,probes,work,out = search(U,perms,"carry")
            rec[name] = [n,probes,work,out]
            stats = tally[q,name]
            stats.update(n=1,draws=len(perms)-1,won=int(bool(out)),changed=int(bool(out) and out[0]!=0),
                         tests=n,extra=q*int(name=="bundles"),pair_contacts=work)
            if out:
                index,w = out
                pi = perms[index]
                assert not compare(list(absolute(world,pi,w)))
                f = [(z[j]-u[i])%q for i,j in enumerate(pi)]
                result = physical(world["task"],(u,g),f,dict(ok=1,actions=[U.bank[j] for j in w]))
                stats["histories"] += result["events"]
        paired[bool(rec["groups"][-1]),bool(rec["bundles"][-1])] += 1
    payload = json.dumps(rows,sort_keys=True,separators=(",",":")).encode()+b"\n"
    path = HERE/"mixed73.json"
    if mode=="record" and not path.exists():
        with path.open("xb") as f:
            f.write(payload)
    assert path.read_bytes()==payload
    print("paired",dict(paired))
    for label,row in sorted(tally.items()):
        print(label,dict(row))
    for k in (2,3):
        ratio = factorial(6)//factorial(6//k)**k//factorial(k)
        print("clock",6*k,"space factor",ratio)
    print(sha256(payload).hexdigest())


if __name__=="__main__":
    assert sys.argv[1:] in (["record"],["check"])
    study(sys.argv[1])
