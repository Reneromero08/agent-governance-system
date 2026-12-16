"""After-lock audit of the count generator and a minimum adversarial panel.

FRAME: bridge
CONSTRUCTION INPUTS: unsigned separation masks, arbitrary fault budget, small training records and a local update language
VERIFICATION INPUTS: sealed partitions, physical populations, trial outcomes, held-out decisions and independent upper bounds
CARRIER: catalytic_tape
REPRO: python -B invariant77.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize useful questions before seeing the record
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite calibrated catalogues, independent settings and a reversible weight register
"""
from collections import Counter
from itertools import combinations,permutations
from functools import lru_cache
import json
import sys
from hashlib import sha256
from repair77 import KEY,HERE,freeze,open_all,certificate,signed,symmetric,exhaust
from score76 import inst
from world76 import value

LOCK = "c01de2ca38f447e79cad978f559f18d4537909b7ba26ccbf872b4f09aa7e7336"


def generate(width,laws):
    # This is an analyst's construction after inspecting the plans.
    for tried,(i,j) in enumerate(combinations(range(width),2),1):
        counts = [[w.count(i),w.count(j)] for w in laws]
        if all(abs(a-b)==1 for a,b in counts):
            return tried,counts,[[[k,1],[k,-2]] for k in (i,j)]
    raise AssertionError("outside the single-port construction")


def orbits(env):
    # One pair per simultaneous conjugation orbit. Every plan
    # here uses only products, inversion and equality.
    m,inv = env
    done = set()
    for a in range(len(m)):
        for b in range(len(m)):
            if (a,b) in done:
                continue
            def move(x,g):
                return m[m[g][x]][inv[g]]
            members = {(move(a,g),move(b,g)) for g in range(len(m))}
            assert not members&done
            done.update(members)
            yield (a,b),len(members)
    assert len(done)==len(m)**2


def failed(env,pair,laws,plan):
    m,_ = env
    n = max(max(w) for w in laws)+1
    instructions = [inst(n,arm,pair,env) for arm in plan["moves"]]
    for t,w in enumerate(laws):
        u,v = [value(w,x,m) for x in instructions]
        label = plan["decoder"][int(u!=v)]
        if label!=plan["question"][2 if pair[0]==pair[1] else t]:
            return True
    return False


def minimum(patterns):
    full = 0
    for x in patterns:
        full |= x
    maximal = [x for x in patterns if all(x==y or x&y!=x for y in patterns)]
    choices = {i:[x for x in maximal if x>>i&1] for i in range(full.bit_length()) if full>>i&1}

    @lru_cache(None)
    def cover(left):
        if not left:
            return []
        # The least frequent uncovered failure must be caught by
        # some selected challenge. Try just the ways to catch it.
        options = min((row for i,row in choices.items() if left>>i&1),key=len)
        return min(([x]+cover(left&~x) for x in options),key=len)

    selected = cover(full)
    # Independent lower bound. Under every challenge at most one
    # plan in a pairwise incompatible subcollection can fail.
    profiles = {}
    for i in range(full.bit_length()):
        if full>>i&1:
            hit = sum(1<<j for j,x in enumerate(maximal) if x>>i&1)
            profiles.setdefault(hit,i)
    masks = sorted(profiles,key=int.bit_count)
    def pack(index,used,remaining):
        if remaining==0:
            return []
        for j in range(index,len(masks)):
            x = masks[j]
            if used&x:
                continue
            tail = pack(j+1,used|x,remaining-1)
            if tail is not None:
                return [profiles[x]]+tail
        return None
    lower = pack(0,0,len(selected))
    if lower is not None:
        assert all(sum(x>>i&1 for i in lower)<=1 for x in patterns)
    else:
        # Check every subset one below the proposed optimum.
        for batch in combinations(maximal,len(selected)-1):
            left = full
            for s in batch:
                left &= ~s
            assert left
    left = full
    for x in selected:
        left &= ~x
    assert left==0
    return dict(failed=full.bit_count(),patterns=len(patterns),maximal=len(maximal),
                subproblems=cover.cache_info().misses,panel=[patterns[x] for x in selected],
                incompatible=lower)


def run(mode):
    def load(name,h):
        data = (HERE/name).read_bytes()
        assert sha256(data).hexdigest()==h
        return json.loads(data)
    source = load("repair_questions77.json",LOCK)
    older = load("return_questions77.json",KEY)
    models = open_all()[1]["proposals"]
    env = symmetric(5)
    representatives = list(orbits(env))
    masks = [0]*len(representatives)
    census = Counter()
    rows = []
    cost = 0
    for i,d in zip(source["indices"],source["data"],strict=True):
        p = older["plans"][i]
        laws,width = models[i]["laws"],len(models[i]["menu"][0])
        tried,counts,moves = generate(width,laws)
        cost += tried
        chosen = d["picks"]["learned"]
        assert moves==d["records"][chosen]["moves"] and p["question"]==[0,0,1]
        assert d["records"][chosen]["decoder"]==[1,0]
        for j,t in enumerate(d["records"]):
            plan = {**p,**t}
            yes = certificate(width,laws,plan)
            misses = [sum(exhaust(width,laws,plan,g)) for g in (symmetric(4),signed(),env)]
            uncovered = 0
            for k,(pair,size) in enumerate(representatives):
                if failed(env,pair,laws,plan):
                    masks[k] |= 1<<len(rows)
                    uncovered += size
            # Compare orbit calculation against every pair and both sources.
            assert uncovered<=misses[-1]<=2*uncovered
            assert yes==(not misses[-1])
            census[(yes,bool(t["error"]),*(bool(z) for z in misses))] += 1
            rows.append(dict(case=i,option=j,learned=j==chosen,counts=counts,
                             errors=misses,proved_by_word_test=yes))
    patterns = {}
    for ((pair,_),mask) in zip(representatives,masks,strict=True):
        patterns.setdefault(mask,pair)
    best = minimum(patterns)
    print("generated",len(source["indices"]),"cost",cost,"orbits",len(masks),"cases",dict(census))
    print(best)
    perms = list(permutations(range(5)))
    best["permutations"] = [(perms[i],perms[j]) for i,j in best["panel"]]
    if best["incompatible"]:
        print("lower",[(rows[i]["case"],rows[i]["option"]) for i in best["incompatible"]])
    _,h = freeze("invariant77.json",dict(parent=LOCK,rows=rows,masks=masks,orbits=representatives,
                 optimum=best,checks=cost),mode)
    print(h)


if __name__=="__main__":
    assert sys.argv[1:] in (["record"],["check"])
    run(sys.argv[1])
