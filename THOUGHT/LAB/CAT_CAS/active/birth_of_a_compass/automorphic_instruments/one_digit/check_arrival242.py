"""Certify order-dependent lower bounds and independently audit selected maps.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh arrival242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 schedule arrivals and certify all probe 7 islands
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from bisect import bisect_left
from itertools import permutations, product
from math import factorial

from check_gap242 import check_lower, components, exact, layouts, variants
from partial242 import FIRST, WIDTH
from peel227 import need

# If all three IDs on the left arrive before ANY on the right, charge
# the indicated pair. Cases for the same pair can only charge it once.
# These are proposed certificates. None are inputs to the feedback walk.
EVENTS = (
    ((3,15),49,(50,)),
    ((3,15),50,(49,)),
    ((6,49),31,(50,62)),
    ((41,54),18,(74,75)),
    ((9,56),58,(67,)),
)


def absent(i):
    # Keep the original indices and roles. Dummy points are isolated from
    # all positive levels and from one another by more than the window.
    return -(i+1)*10**12


def forces(xs,triple,missing):
    """Is this pair always joined or always apart on the specified prefixes?"""
    i,j,k = triple
    need(len(set(triple))==3 and max(triple)>=FIRST and missing and
         set(triple).isdisjoint(missing) and
         all(0<=v<len(xs) for v in (*triple,*missing)), "Bad prefix event")
    values = [xs[u] for u in triple]
    if max(values)-min(values)<=WIDTH:
        return True  # The triple itself suffices on the smallest prefix.
    largest = exact([absent(u) if u in missing else x for u,x in enumerate(xs)])
    need(j not in largest[i], "Other levels may reconnect the pair")
    return False


def events(rows,proof):
    """Check all compatible prefixes with minimal and maximal membership tests."""
    xs = [r.x for r in rows]
    extra = {tuple(p["ids"]):p for p in proof["extra"]}
    need(set(extra)=={pair for pair,_,_ in EVENTS},"Changed pair set")
    weights = {pair:p["need"]-2 for pair,p in extra.items()}
    checks = []
    for pair,k,missing in EVENTS:
        i,j = pair
        p = extra[pair]
        left = variants(rows[i],p["left"])
        right = variants(rows[j],p["right"])
        triple = i,j,k
        before = forces(xs,triple,missing)
        count = 0
        for a,b in layouts(p["need"]):
            world = xs.copy()
            world[i],world[j] = left[a],right[b]
            need(forces(world,triple,missing)!=before,"Pair remains unchanged")
            count += 1
        need(count>0,"Empty certificate")
        checks.append(dict(present=triple,absent=missing,joined=before,
                           extra=weights[pair],masks=count))
    return weights,checks


def moves(order):
    """Fewest IDs to remove and reinsert = n minus longest increasing subsequence."""
    tails = []
    for i in order:
        k = bisect_left(tails,i)
        tails[k:k+1] = [i]
    return len(order)-len(tails)


def penalty(order,weights):
    pos = {v:j for j,v in enumerate(order)}
    charged = set()
    for pair,k,missing in EVENTS:
        if pair[0] in pos and max(pos[i] for i in (*pair,k))<min(pos[i] for i in missing):
            charged.add(pair)
    return sum(weights[p] for p in charged)


def frontier(rows,proof):
    bounds = check_lower(rows,proof)  # verifies packet cone, masks and disjoint costs
    floor = bounds["final"]["lower_bound"]
    weights,checks = events(rows,proof)
    # Overlapping timing conditions are kept in the same block. Projecting
    # ANY global increasing subsequence into these disjoint blocks yields
    # local increasing subsequences. Thus local move minima add as a bound.
    blocks = []
    for pair,k,missing in EVENTS:
        ids = set((*pair,k,*missing))
        for other in blocks.copy():
            if ids & other:
                ids.update(other)
                blocks.remove(other)
        blocks.append(ids)
    need(sum(map(len,blocks))==len(set.union(*blocks)),"Overlapping blocks")
    parts = []
    for block in blocks:
        best = {}
        fixed = []
        old = sorted(i for i in block if i<FIRST)
        for order in permutations(sorted(block)):
            m,c = moves(order),penalty(order,weights)
            best[m] = min(best.get(m,c),c)
            # Keep the earlier rows in order and before all new ones.
            if list(order[:len(old)])==old:
                fixed.append(c)
        parts.append(dict(ids=sorted(block),permutations=factorial(len(block)),
                          minimum=[best[m] for m in range(len(block))],
                          fixed_old=min(fixed)))
    options = [(sum(m),floor+sum(p["minimum"][j] for p,j in zip(parts,m)))
               for m in product(*(range(len(p["ids"])) for p in parts))]
    lower = [min(c for n,c in options if n<=k) for k in range(len(weights)+1)]
    need(lower[0]==bounds["extra"]["lower_bound"] and lower[-1]==floor,
         "Missing endpoint")
    return dict(bounds=bounds,events=checks,blocks=parts,lower=lower,
                fixed_old=floor+sum(p["fixed_old"] for p in parts))


def check_prefixes(rows,log):
    """Rebuild from scratch at each deadline using only the queried site bounds."""
    n = len(rows)
    current = [frozenset([i]) for i in range(n)]
    depths = [0]*n
    intervals = [(absent(i),absent(i)) for i in range(n)]
    values = [absent(i) for i in range(n)]
    for i,members,calls in log:
        need(0<=i<n and not depths[i] and calls and tuple(calls[0])==(i,1),
             "Repeated or unread arrival")
        for j,k in calls:
            need(0<=j<n and 1<=k<=4 and depths[j]+1==k and (i==j or depths[j]),
                 "Read outside the active prefix")
            depths[j] = k
            intervals[j] = rows[j].bound(k)
        values[i] = rows[i].x
        group = frozenset(members)
        need(i in group and len(group)==len(members),"Invalid component")
        for j in group:
            current[j] = group
        need(components(intervals,False)==current==components(intervals,True)==exact(values),
             "Uncertified prefix")
    need(all(depths) and len(log)==n, "Incomplete order")
    return depths
