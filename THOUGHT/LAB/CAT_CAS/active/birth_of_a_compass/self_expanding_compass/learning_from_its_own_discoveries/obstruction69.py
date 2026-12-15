"""Post-run diagnostic. Find universal rotation collisions before reading outcomes.

FRAME: bridge
CONSTRUCTION INPUTS: unresolved public families, permitted site tuples, response alphabet, inherited reader and priced bench replies
VERIFICATION INPUTS: sealed transfer chains, unseen laws and presentations, all rotations and substitutions, rival readers, costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run69.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can an acquired measurement help the machine make its own next discovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: controlled finite instruments with discrete phase and a reversible neural register
"""
from collections import Counter
from itertools import permutations,product,combinations
from tally69 import records
from chambers69 import public,index
from verify69 import initial,receipt

SEED = 690174581


def independent():
    # Recreate the sets in their original order without importing the
    # atlas or the earlier equality study. Distinct labels induce partitions.
    ports = [sum((s[i]*(1 if p[i]!=j else -1)<0)<<(4*k+i)
                 for k,j in enumerate((-1,0,1,2)) for i in range(4))
             for p in permutations(range(4)) for s in product((1,-1),repeat=4)]
    groups = sorted({sum((q[i]==q[j])<<k for k,(i,j) in enumerate(combinations(range(6),2)))
                     for q in product(range(6),repeat=6)})
    assert len(ports)==len(set(ports))==384 and len(groups)==203
    return ports,groups


def shift(row,s):
    return tuple((v+s)%4 for v in row)


def commuting(table):
    return tuple(s for s in (1,2,3) if all(
        (table[index(shift(row,s),(0,1,2))]-table[k])%4==s
        for k,row in enumerate(product(range(4),repeat=3))))


def detect(task,law):
    # Use the same physical alphabet for every site and the sensor.
    # Recognition needs only the visible family and the inferred response.
    offsets = commuting(law)
    seen = {tuple(row):j for j,row in enumerate(task["sites"])}
    pairs = []
    for row,j in seen.items():
        for s in offsets:
            k = seen.get(shift(row,s))
            if k is not None and j<k:
                pairs.append((j,k,s))
    return pairs


def confirm(task,law,pairs):
    slots = list(permutations(range(8),3))
    assert len(slots)==336
    for i,j,s in pairs:
        a,b = task["sites"][i],task["sites"][j]
        assert shift(task["base"][i],s)==tuple(task["base"][j])
        # World i with ambient offset s and world j with offset zero give
        # identical absolute outputs, simultaneously, with no errors.
        assert all((law[index(a,q)]+s)%4==law[index(b,q)] for q in slots)
    return len(slots)*len(pairs)


def main():
    _,rows = records()
    domains = independent()
    checks = []
    types = Counter()
    for i,(a,b,_) in enumerate(rows):
        law = bytes.fromhex(b["arms"]["student"]["prediction"])
        assert b["law"]==receipt(law)
        types[commuting(law)] += 1
        for step in (0,1):
            panel = public(SEED+2000+1000*step+i,domains[(i+step)%2])
            pairs = detect(panel,law)
            total = confirm(panel,law,pairs)
            checks.append((i,step,pairs,total,initial(panel)))
    # Only here compare with which attempts were reached and solved.
    out = Counter()
    blocked = set()
    for i,step,pairs,total,pre in checks:
        result = rows[i][2]
        assert pre==result["bc"[step]]
        score = result.get("transfer") if step else result["arms"]["student"]
        if pairs:
            blocked.add(i)
        if score is None:
            out.update(unvisited=1,extra_blocked=int(bool(pairs)))
            continue
        assert bool(pairs)==(not score["ok"])
        if pairs:
            print(i,"BC"[step],result["family"],pairs,"all probe comparisons",total)
        out.update(reached=1,blocked=int(bool(pairs)),pairs=len(pairs),comparisons=total)
    print("covariance",types,"attempts",out,"ceiling",len(rows)-len(blocked))


if __name__=="__main__":
    main()
