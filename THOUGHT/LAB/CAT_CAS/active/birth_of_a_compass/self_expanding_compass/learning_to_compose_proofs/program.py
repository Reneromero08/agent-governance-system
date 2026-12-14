"""Generate relation screens and policies from a small expression grammar.

FRAME: bridge
CONSTRUCTION INPUTS: visible relations, additive operations, inspected classes
VERIFICATION INPUTS: payoffs on later candidates, kept outside action selection
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to choose and combine evidence for transferable constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite program synthesis, binary shifts and two held-out laws
"""
from collections import Counter
from itertools import product
from math import gcd
from relations import basis, inverse, stream, need, combine

# Each use of a public algebra operation costs one. Verification counts
# its actual subset additions. No prediction has authority to exclude.
BUDGETS = (64, 256, 1024)
STAT = ("length", "nonzero", "distinct", "dimension", "max_multiplicity",
        "zero", "distinct_nonzero", "dimension_after_deletion")
LANG = [(a,b,c,d) for a,b,c,d in product(range(len(STAT)), range(len(STAT)), range(3), range(5))
        if a < b]


def feature(row, q, j):
    nz = [x for x in row if x]
    if j == 0:
        return len(row)
    if j == 1:
        return len(nz)
    if j == 2:
        return len(set(row))
    if j in (3, 7):
        seq = nz[1:] if j == 7 else nz
        if q:
            # Same log2 subgroup size feature, rounded down for clocks.
            return (q // gcd(q, *seq)).bit_length()-1
        return len(basis(seq))
    if j == 4:
        return max(Counter(nz).values(), default=0)
    if j == 5:
        return row.count(0)
    if j == 6:
        return len(set(nz))
    raise ValueError("unknown measurement")


def compare(op, a, b):
    return (a == b, a < b, a > b)[op]


def screen(code, row, q):
    a, b, c, d = code[:4]
    return compare(c, feature(row,q,a), feature(row,q,b)+d-2)


def grammar(examples):
    """Score the distinct syntactic expressions and retain every minimum."""
    matrix = [[feature(x,0,j) for x,y in examples] for j in range(len(STAT))]
    positives = sum(1 << i for i,(_,y) in enumerate(examples) if y)
    scores = {}
    for a,b,op,d in LANG:
        bits = sum(1 << j for j,(x,y) in enumerate(zip(matrix[a],matrix[b]))
                   if compare(op,x,y+d-2))
        loss = (positives ^ bits).bit_count()
        scores[(a,b,op,d)] = loss
    best = min(scores.values())
    choices = [list(k) for k,v in scores.items() if v == best]
    return choices[0], dict(tried=len(scores), errors=best, tied=choices,
                            positives=positives.bit_count(), observations=len(examples))


def encode(hypotheses, order):
    # Keep the full set of zero-error alternatives in the weights.
    bits = len(hypotheses)
    need(0 < bits < 10, "program exceeds this reader")
    for j, rule in enumerate(hypotheses):
        bits |= LANG.index(tuple(rule)) << (4+9*j)
    return list(order)+list(bits.to_bytes((4+9*len(hypotheses)+7)//8,"little"))


def decode(code):
    bits = int.from_bytes(bytes(code[4:]),"little")
    rules = [list(LANG[bits >> (4+9*j) & 511]) for j in range(bits & 15)]
    need(encode(rules,code[:4]) == code, "encoding")
    return rules,code[:4]


def propose(gens, q, recipe):
    # Separate supplied operations from the fitted schedule. XOR and
    # inverse are the same on binary signs, distinct on modular data.
    if recipe==0:
        yield from stream(gens,q)
        return
    for x in gens:
        yield x, False
    if recipe==1:
        return
    if recipe==2:
        for i,x in enumerate(gens):
            for y in gens[:i]:
                yield combine(x,y,q), True
    if recipe==3:
        total = gens[0]
        for x in gens[1:]:
            total = combine(total,x,q)
            yield total, True
    if recipe==4:
        for row, mixed in stream(gens,q):
            if mixed:
                yield row, True


def run(panel, code, arm, ceiling=None, log=False):
    # Hidden grades are read only by grade(), after the decision transcript.
    rules, order = decode(code)
    mode, width, scale, variant = order
    recipe, reverse = divmod(variant,2)
    limit = ceiling if ceiling is not None else BUDGETS[-1]
    if arm in ("direct","round","exhaustive","full"):
        recipe = 0
    if arm=="basis":
        recipe = 1
    if arm in ("direct", "plain", "round", "exhaustive"):
        mode, width, scale, reverse = (0, 0, int(arm=="round"), 0)
    if arm == "exhaustive":
        limit = 10**12
    filtering = arm in ("active", "learned", "plain", "basis", "inverse", "full")
    if arm != "active":
        rules = rules[:1]
    q = panel.q
    n = len(panel.offers)
    streams = [propose(g,q,recipe) for g in panel.offers]
    todo = set(range(n))
    opened, known = set(), set()
    last, wins, tries = [-1]*n, [0]*n, [0]*n
    memo = set()
    spent = 0
    counts = Counter()
    facts, timeline, path, changes = [], [], [], []

    def pay(key, units):
        nonlocal spent
        if spent+units > limit:
            return False
        counts[key] += units
        spent += units
        return True

    # Selecting an experiment can use past hits, visible size and age.
    # The fixed direct arm exhausts a map before opening the next.
    def priority(i):
        length = len(panel.offers[i])
        value = (0, length, -length, wins[i], -wins[i], int(i not in opened),
                 wins[i]-tries[i], int(bool(wins[i])))[mode]
        return (-value, (tries[i] >> (width*2)) if scale else 0,
                last[i] if scale else 0, -i if reverse else i)

    while todo:
        if not pay("select",1):
            break
        i = min(todo,key=priority)
        if i not in opened:
            if not pay("open",len(panel.offers[i])):
                break
            opened.add(i)
        item = next(streams[i],None)
        if item is None:
            todo.remove(i)
            continue
        row, mixed = item
        if not pay("compose" if mixed else "seed",1):
            break
        last[i] = spent
        tries[i] += 1
        if log:
            path.append(i)
        if arm == "inverse":
            row = inverse(row,q)
            if not pay("inverse",1):
                break
        if not pay("index",1):
            break
        key = panel.key(row) if panel.key else sum(bool(x) for x in row)
        if key in known or row in memo:
            continue
        memo.add(row)
        split = False
        if filtering and rules:
            if not pay("screen",3*len(rules)):
                break
            results = [screen(rule,row,q) for rule in rules]
            split = len(set(results))>1
            if not any(results):
                continue
        tag, cost = panel.cert(row)
        if not pay("check",cost):
            # A truncated check spends its balance with no information.
            pay("partial", limit-spent)
            break
        if log:
            facts.append([i,list(row),tag])
        if filtering and rules and arm == "active":
            survivors = [r for r,ok in zip(rules,results) if ok == (tag is not None)]
            if len(survivors) < len(rules):
                changes.append([spent, list(row), bool(split), tag, len(rules), survivors])
            rules = survivors
        if tag is not None:
            need(tag == key,"wrong obstruction class")
            known.add(tag)
            wins[i] += 1
            timeline.append([spent,tag,i,list(row)])
    return dict(events=timeline, work=dict(counts), cost=spent, opened=len(opened),
                tried=sum(tries), checked=facts, path=path, changes=changes, remaining=rules)


def grade(panel, log):
    return [panel.bill({tag for t,tag,_,_ in log["events"] if t <= b})
            for b in BUDGETS]


def fit(panels):
    examples = {}
    for p in panels:
        for gs in p.offers:
            for row,_ in stream(gs):
                if row not in examples:
                    examples[row] = p.cert(row)[0] is not None
    _, hist = grammar(list(examples.items()))
    candidates = []
    for mode, width, scale, variant in product(range(8), range(3), range(2), range(10)):
        if not scale and width:
            continue
        code = encode(hist["tied"],[mode,width,scale,variant])
        logs = [run(p,code,"learned") for p in panels]
        totals = [sum(g) for g in zip(*(grade(p,r) for p,r in zip(panels,logs)))]
        # Reward earlier verified rejection of subsequent candidates.
        candidates.append([code,totals,sum(l["cost"] for l in logs)])
    best = min(candidates,key=lambda r:(-sum(r[1]),r[2],r[0]))
    return best[0], dict(grammar=hist, order=candidates, winner=best,
                         examples=[[list(row),v] for row,v in examples.items()])
