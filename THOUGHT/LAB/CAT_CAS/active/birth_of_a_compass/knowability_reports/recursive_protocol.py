"""Learn a conditional instrument using only opaque local receipts and joint comparisons.

FRAME: readout
OFF-FRAME: anonymous joint dispatcher tests learned from local measurements
CARRIER: catalytic_tape
REPRO: python3 -B audit_recursive_protocol.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing whether a retained observation causes a second language expansion
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from itertools import combinations, product


def reverse(t):
    return tuple((-s,c,h) for s,c,h in reversed(t))


def expand(tree):
    op,a,b = tree
    if op=='leaf':
        return ((1,a,b),)
    x,y = expand(a),expand(b)
    if op=='join':
        return x+y
    if op=='difference':
        return x+reverse(y)
    if op=='transport':
        return x+y+reverse(x)
    assert op=='commutator'
    return x+y+reverse(x)+reverse(y)


def trees(leaves):
    if len(leaves)==1:
        yield leaves[0]
    for i in range(1,len(leaves)):
        for a,b in product(trees(leaves[:i]),trees(leaves[i:])):
            for op in ('join','difference','transport','commutator'):
                t = [op,a,b]
                if len(expand(t))<=4:
                    yield t


def candidates(classes):
    unique = {}
    for k in range(2,5):
        for indices in combinations(range(4),k):
            for hs in product(sorted(classes),repeat=k):
                leaves = [['leaf',i,h] for i,h in zip(indices,hs)]
                for t in trees(leaves):
                    unique.setdefault(expand(t),t)
    return sorted(unique.items(),key=lambda item:(len(item[0]),item[0]))


def pilots(read):
    return [[read(i,j) for j in range(8)] for i in range(4)]


def resolve(expr,read):
    address = {}
    raw = []
    for sign,i,h in expr:
        if (i,h) not in address:
            for j in range(8):
                if read(i,j)==h:
                    address[i,h] = j
                    break
            else:
                return None
        raw.append((sign,i,address[i,h]))
    return raw


def acquire(devices):
    receipts = []
    classes = set()
    for read,compare in devices:
        tables = pilots(read)
        for i,row in enumerate(tables):
            for j,h in enumerate(row):
                classes.add(h)
                if compare([(1,i,j)]) is not None:
                    raise ValueError('no joint obstruction on inherited probes')
        receipts.append(tables)
    scores = []
    winner = None
    best = 0
    for expr,tree in candidates(classes):
        outcomes = []
        for bank,(_,compare) in zip(receipts,devices,strict=True):
            word = resolve(expr,lambda i,j:bank[i][j])
            if word is None:
                outcomes.append('-')
            else:
                outcomes.append('1' if compare(word) is not None else '0')
        score = outcomes.count('1')
        scores.append(''.join(outcomes))
        if score>best:
            best = score
            winner = tree
    return winner,dict(classes=sorted(classes),scores=scores,best=best)


def deploy(tree,read,compare):
    if tree is None:
        return None
    raw = resolve(expand(tree),read)
    return None if raw is None else compare(raw)
