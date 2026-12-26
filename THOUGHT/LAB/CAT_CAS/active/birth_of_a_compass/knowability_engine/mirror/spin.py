"""Transfer the existing E9 reader from theta reflection to spin reversal.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations
from math import prod
from design import check, receipt
from observer import read, SCALE

TYPES = ("path", "cycle", "star", "complete")


def actions(d, shape):
    path = [(i, i+1) for i in range(d-1)]
    if shape == "path":
        return path
    if shape == "cycle":
        return path+[(d-1, 0)]
    if shape == "star":
        return [(0, i) for i in range(1, d)]
    if shape == "complete":
        return list(combinations(range(d), 2))
    raise ValueError(shape)


def enumerate_graph(d, shape, u):
    masks = [(1 << a)+(1 << b) for a, b in actions(d, shape)]
    hist = Counter()
    for s in range(1 << d):
        cut = sum((s & pair).bit_count() == 1 for pair in masks)
        hist[s.bit_count(), cut] += 1
    weights = [Q(0)]*(d+1)
    for (k, cut), count in hist.items():
        weights[k] += count*u**cut
    return weights


def transfer(d, shape, u, x):
    # Keep starting and final spins separate for the closing edge.
    total = Q(0)
    for first in (0, 1):
        a, b = (0, x) if first else (1, 0)
        for _ in range(d-1):
            a, b = a+u*b, x*(u*a+b)
        total += a+b if shape == "path" else (u*a+b if first else a+u*b)
    return total


def word(x):
    return (x*SCALE+Q(1, 2))//1


def sample(d, shape, u, z, t):
    weights = enumerate_graph(d, shape, u)
    raw = []
    for x in (z, z*z, 1/z, 1/(z*z)):
        value = sum(w*x**i for i, w in enumerate(weights))
        if shape in TYPES[:2]:
            check(value == transfer(d, shape, u, x), "spin matrix")
        raw.append(value)
    a, b, c, e = raw
    values = [a, b, c*z**t, e*z**(2*t)]
    check(values[2] == a*z**(t-d) and values[3] == b*z**(2*(t-d)), "spin flip")
    return values, weights[1]


def determinant(rows):
    a, b, c = rows
    return sum(a[i]*(b[i-2]*c[i-1]-b[i-1]*c[i-2]) for i in range(3))


def solve(cols, goal, mask):
    # Exact integer determinants after clearing denominators columnwise.
    vectors = [p[mask] for p in cols]
    rhs = goal[mask]
    denom = determinant([u for u, _ in vectors])
    if not denom:
        return None
    out = []
    for j, (_, scale) in enumerate(vectors):
        part = [u for u, _ in vectors]
        part[j] = rhs[0]
        num = determinant(part)
        if num*denom <= 0:
            return None
        out.append(Q(num*scale, denom*rhs[1]))
    return out


def clear(packet):
    def project(i):
        vals = [packet[0], packet[1], packet[i]]
        scale = prod(x.denominator for x in vals)
        return [int(x*scale) for x in vals], scale
    return {i: project(i) for i in (2, 3)}


def run(t):
    z = Q(1, t+2)
    lo, hi = 1+z, 1/(z*(1+z)**(t+1))
    check(lo < hi, "no separator")
    sep = (hi+lo)/2
    margin = (hi-lo)*(1-z)/2
    plan = dict(slope=str(sep), margin=str(margin))
    target, c = sample(t, "cycle", Q(1, 2), z, t)
    target_int = clear(target)
    code = list(map(word, target))
    for v in [target, sample(t, "path", Q(1, 2), z, t)[0]]:
        check(read(plan, list(map(word, v)))["verdict"] == "unresolved", "negative control")
    bank = {}
    for size in (t-1, t+1):
        for shape in TYPES:
            for u in [Q(j, 4) for j in (1, 2, 3)]:
                values, a1 = sample(size, shape, u, z, t)
                key = (size, shape, str(u))
                bank[key] = (values, a1, clear(values))
                check(values[3]-values[1]-sep*(values[2]-values[0]) >= margin, "spin sign")
                check(read(plan, list(map(word, values)))["verdict"] == "foreign", "single")
    out = dict(size=t, words=code, bounds=plan, configurations=2*(1 << t)+
               sum(1 << key[0] for key in bank))
    for mask in (2, 3):
        count = Counter(attempted=0, exact=0, foreign=0, vector=0,
                        coefficient=0, first=0, second=0)
        example = None
        for triple in combinations(bank, 3):
            if len({k[0] for k in triple}) == 1:
                continue
            count["attempted"] += 1
            weights = solve([bank[k][2] for k in triple], target_int, mask)
            if weights is None:
                continue
            count["exact"] += 1
            pack = [sum(bank[k][0][i]*w for k, w in zip(triple, weights)) for i in range(4)]
            a1 = sum(bank[k][1]*w for k, w in zip(triple, weights))
            check([i for i in range(4) if pack[i] != target[i]] == [5-mask], "spin imitation")
            check(pack[3]-pack[1]-sep*(pack[2]-pack[0]) >= margin*sum(weights), "spin bound")
            words = list(map(word, pack))
            decision = read(plan, words)
            count["foreign"] += decision["verdict"] == "foreign"
            count["first"] += decision["first_rejects"]
            count["second"] += decision["second_rejects"]
            count["vector"] += decision["first_rejects"] or decision["second_rejects"]
            count["coefficient"] += word(a1/pack[0]) != word(c/target[0])
            if example is None:
                example = dict(graphs=triple, weights=list(map(str, weights)), words=words)
        out["keep_"+str(mask)] = dict(counts=dict(count), example=example)
    return out


if __name__ == "__main__":
    results = [run(t) for t in (5, 8, 11)]
    for row in results:
        print(row["size"], *(row["keep_"+str(i)]["counts"] for i in (2, 3)))
    receipt("spin.json", results)
