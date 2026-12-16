"""Check lower bounds from the absolute phase witnesses without Z3 or bank masks.

FRAME: bridge
CONSTRUCTION INPUTS: public row families, calibration, ordered representation proposals, current failure slates and a one-record memory
VERIFICATION INPUTS: sealed rankings, unseen transitions, exhaustive plan ordering, all absolute substitutions and page recovery
CARRIER: catalytic_tape
REPRO: python -B run74.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which failed comparisons transfer across representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic phase instruments and a reversible neural register
"""
from collections import Counter
from functools import lru_cache
from itertools import permutations,combinations
from hashlib import sha256
import json
from panel74 import HERE,SEED,Panel
from audit73 import absolute,compare


def verify(r):
    P = Panel(tuple(r["key"]),SEED,[1,-1,1,2,2],9)
    U = P.u
    q = P.q
    task = U.world["task"]
    z,g = P.z,P.g
    obs = []
    twice = 0
    for step in r["rounds"]:
        for pos in step["new"]:
            a,d,b,e = U.absolute(pos)
            x,y = task["x"][a],task["x"][b]
            m = sum((u+d)%q!=(v+e)%q for u,v in zip(x,y,strict=True))
            assert m in (1,2)
            if m==1:
                twice |= 1<<len(obs)
            obs.append((x,d,y,e))
    assert len(obs)==r["distinct"]
    once = (1<<len(obs))-1

    def signature(rev,i,j,k):
        def reading(x,d):
            v = task["t"][q*q*x[i]+q*x[j]+x[k]]
            return ((z[v]+g[v]*(v+d)) if rev else v+d)%q
        return sum(1<<p for p,(x,d,y,e) in enumerate(obs) if reading(x,d)!=reading(y,e))

    orig = r["original"]
    assert orig==[U.bank[k] for k in U.first]
    prior = [signature(*v) for v in orig]
    used = {tuple(sorted(row[1:])) for row in U.bank}
    fresh = [s for s in combinations(range(8),3) if s not in used]
    assert len(fresh)==44
    profiles = []
    for rev in (0,1):
        groups = []
        for triple in fresh:
            values = {signature(rev,*xyz) for xyz in permutations(triple)}
            groups.append([v for v in values if v and not any(v!=u and not v&~u for u in values)])
        profiles.append(groups)

    @lru_cache(None)
    def can(one,two,a,b,blocked,exact):
        if not one:
            return True
        if a+b < 1+bool(two):
            return False
        actions = []
        for flag,count in enumerate((a,b)):
            if not count:
                continue
            for group,values in enumerate(profiles[flag]):
                if (blocked>>group)&1:
                    continue
                for m in values:
                    if m&one:
                        actions.append((flag,m&one,group if exact else 0))
        # Pick a still missing distinction. Some chosen contact must hit
        # it. Choosing that contact first loses no feasible continuation.
        choices = set(actions)
        focus = min((1<<i for i in range(len(obs)) if (one>>i)&1),
                    key=lambda h:sum(bool(m&h) for f,m,k in choices))
        for f,m,k in choices:
            if m&focus and can((one&~m)|two,two&~m,a-(1-f),b-f,
                               (blocked|(1<<k)) if exact else 0,exact):
                return True
        return False

    # Challenge with the easier relaxation allowing duplicate supports.
    # If that admits a cover, split by support and enforce uniqueness.
    bound = 7 if r["best"] is None else r["best"]
    checked = exact = 0
    for cost in range(bound):
        for changed in combinations(range(6),cost):
            one,two = once,twice
            for k,v in enumerate(prior):
                if k not in changed:
                    one,two = (one&~v)|two,two&~v
            b = sum(orig[k][0] for k in changed)
            checked += 1
            if can(one,two,cost-b,b,0,False):
                exact += 1
                assert not can(one,two,cost-b,b,0,True)
    if bound<=6:
        new = r["bank"]
        assert sum(x!=y for x,y in zip(orig,new,strict=True))==bound
        assert all(x[0]==y[0] and (x==y or tuple(sorted(y[1:])) in fresh)
                   for x,y in zip(orig,new,strict=True))
        words = absolute(dict(U.world,bank=new),U.id,range(6))
        assert not compare(list(words))
    can.cache_clear()
    P.close()
    return Counter(subsets=checked,exact=exact,words=int(bound<=6),witnesses=len(obs))


if __name__=="__main__":
    blob = (HERE/"min74.json").read_bytes()
    assert sha256(blob).hexdigest()=="9e32a12cb41173a54881c2ef9eca31208b7b5e38bca14b68277675746bd49f3b"
    total = Counter()
    for item in json.loads(blob)["rows"]:
        result = verify(item)
        print(item["key"],dict(result),flush=True)
        total.update(result)
    print("verified",dict(total))
