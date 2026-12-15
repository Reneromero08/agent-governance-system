"""Synthesize tests by minimizing collisions among the remaining coordinates.

FRAME: bridge
CONSTRUCTION INPUTS: inherited clocks, paid signs and interventions on synthetic completions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run51.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover which hidden choices can change a forecast
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter,defaultdict


def require(ok):
    if not ok:
        raise ValueError("not a signed selector transcript")


def sign_vector(values,length):
    require(len(values)==length and all(type(v) is int and v in (-1,1) for v in values))


def plan(width,work):
    """Count remaining ordered pairs per split, with a deterministic tie break."""
    require(width>=2)
    costs = []
    for negatives in range(1,width):
        positives = width-negatives
        costs.append((negatives*(negatives-1)+positives*(positives-1),negatives))
        work["split"] += 6
    return min(costs)[1]


def identify(d,send):
    """No inverse map, row labels or future observations enter this function."""
    require(type(d) is int and d>=1)
    work = Counter()
    initial = (1,)*d
    base = send(initial)
    m = len(base)
    require(m>0)
    sign_vector(base,m)
    todo = [(list(range(d)),list(range(m)))]
    result = [None]*m
    work.update(writes=d+m,checks=m)
    rounds = 1
    memo = {}
    while todo:
        command = [1]*d
        splits = []
        for ports,rows in todo:
            n = len(ports)
            require(n and rows)
            if n==1:
                for j in rows:
                    result[j] = (ports[0]+1)*base[j]
                work["assign"] += 2*len(rows)
                continue
            if n not in memo:
                memo[n] = plan(n,work)
            count = memo[n]
            for i in ports[-count:]:
                command[i] = -1
            splits.append((ports[:-count],ports[-count:],rows))
            work["command"] += n+count+1
        if not splits:
            break
        current = send(tuple(command))
        sign_vector(current,m)
        rounds += 1
        work.update(writes=d,checks=m)
        todo = []
        for plus,minus,rows in splits:
            a,b = [],[]
            for j in rows:
                (a if current[j]==base[j] else b).append(j)
            if a:
                todo.append((plus,a))
            if b:
                todo.append((minus,b))
            work["classify"] += 2*len(rows)+2
    require(not any(x is None for x in result))
    return tuple(result),rounds,dict(work)


def apply(signed,values):
    return tuple(values[k-1] if k>0 else -values[-k-1] for k in signed)


def missing(signed,cells):
    return {abs(i)-1 for i in signed if not cells[abs(i)-1]}


def disagree(signed,cells):
    """Given a free dependency exhibit two consistent states with different futures."""
    targets = missing(signed,cells)
    if not targets:
        return None
    i = min(targets)
    first = [v or 1 for v in cells]
    second = first.copy()
    second[i] *= -1
    require(apply(signed,first)!=apply(signed,second))
    return i,first,second
