"""Independent census of table completions and interruption budgets.

FRAME: readout
OFF-FRAME: target-blind Boolean calibration and a withheld response
CARRIER: catalytic_tape
REPRO: python3 -B audit_panel.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, necessity of feedback before the next job
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from collections import defaultdict
from functools import cache
from itertools import combinations,permutations


def valid(n,t):
    keep = []
    for i,j in combinations(range(n),2):
        a,b = 1<<i,1<<j
        if not any(t[x]==t[x+a+b]!=t[x+a]==t[x+b]
                   for x in range(len(t)) if x&(a+b)==0):
            keep.append(a+b)
    return tuple(sorted(keep))


def tables():
    return {t:p for code in range(256)
            if (p:=valid(3,t:=tuple(code>>x&1 for x in range(8))))}


def census(worlds,panel):
    # Sufficient stopping and legal next-location witnesses on EVERY view.
    outcomes = defaultdict(set)
    mass = defaultdict(int)
    for t,keep in worlds.items():
        code = sum(b<<x for x,b in enumerate(t))
        for mask in range(256):
            key = mask,code&mask
            outcomes[key].add(keep)
            mass[key] += 1
    forced = dict()
    extra = 0
    for mask in range(256):
        bits = mask
        while True:
            key = mask,bits
            seen = {x:((bits>>x)^x.bit_count())&1 for x in range(8) if mask>>x&1}
            keep,rival = panel.rival(seen)
            classes = outcomes[key]
            assert set(keep)==set().union(*classes)
            assert (rival is None)==(len(classes)<=1)
            if rival:
                x,p,q,base,c = rival
                assert mask>>x&1==0 and p in keep and q in keep and p!=q
                assert any(p not in a and q in a for a in classes)
            elif len(keep)>1 and any(len({seen[x] for x in f if x in seen})<2
                                      for p in keep for f in panel.faces[p]):
                extra += 1
            if len(classes)>1:
                forced[key] = mass[key]
            if not bits:
                break
            bits = (bits-1)&mask
    return forced,extra


def children(key,x):
    mask,bits = key
    a = 1<<x
    return (mask|a,bits),(mask|a,bits|a)


def schedules(live):
    # A policy has a current ordered list. After any observed bit it can
    # replace the remaining list, charging one of d tokens on that path.
    root = 0,0
    @cache
    def orders(mask):
        return tuple(permutations(i for i in range(8) if not mask>>i&1))

    def options(key):
        return {i:live[key]+sum(cost(z) for z in children(key,i))
                for i in range(8) if not key[0]>>i&1}

    @cache
    def cost(key):
        return min(options(key).values()) if key in live else 0

    optimum = cost(root)
    curve = []
    old = {}
    for d in range(8):
        @cache
        def follow(key,order):
            if key not in live:
                return 0
            child0,child1 = children(key,order[0])
            tail = order[1:]
            return live[key]+min(old.get(child0,10000),follow(child0,tail)) + min(
                old.get(child1,10000),follow(child1,tail))

        current = {k:min(follow(k,o) for o in orders(k[0])) for k in live}
        curve.append(current[root])
        follow.cache_clear()
        if current[root]==optimum:
            break
        old = current
    assert curve[-1]==optimum
    fixed,first = fixed_check(live,orders(0))
    assert fixed==curve[0]

    # Two live branches of the actual minimum-index optimal policy.
    level = {root}
    witness = None
    while level and witness is None:
        groups = defaultdict(list)
        later = set()
        for k in sorted(level):
            if k not in live:
                continue
            scores = options(k)
            x = min(scores,key=lambda i:(scores[i],i))
            later.update(children(k,x))
            for prev in groups[k[0]]:
                other = options(prev)
                gap = min(scores[i]+other[i] for i in scores)-cost(k)-cost(prev)
                if gap>0:
                    witness = [prev,k,other,scores,gap]
                    break
            if witness is not None:
                break
            groups[k[0]].append(k)
        level = later
    return dict(optimal=optimum,curve=curve,first=first,witness=witness,
                unresolved=len(live),states=cost.cache_info().currsize)


def fixed_check(live,orders):
    totals = defaultdict(int)
    for (mask,_),weight in live.items():
        totals[mask] += weight
    def price(order):
        mask = ans = 0
        for x in order:
            ans += totals[mask]
            mask |= 1<<x
        return ans
    return min((price(o),o) for o in orders)


def sparse(n):
    # Pack pairs of zero vertices so no distance-two cross interaction
    # is possible. Test the actual set of zero diagonals independently.
    ps = sorted((1<<i)+(1<<j) for i,j in combinations(range(n),2))
    zero = set()
    record = []
    for p in ps:
        x = next(i for i in range(1<<n) if all(
            (a^b).bit_count() not in (0,2) for a in (i,i^p) for b in zero))
        zero.update((x,x^p))
        record.append((x,x^p))
    for keep in [{p} for p in ps]+[set(ps)-{p} for p in ps]+[set(ps[::2]),set(ps[1::2])]:
        z = {x for p,pair in zip(ps,record) if p not in keep for x in pair}
        bad = set()
        for x,y in combinations(z,2):
            p = x^y
            if p.bit_count()==2:
                a = p&-p
                if x^a not in z and y^a not in z:
                    bad.add(p)
        assert set(ps)-bad==keep
    return record
