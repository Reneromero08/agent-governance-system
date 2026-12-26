"""Compass. Only the number of switches and the response to a requested setting enter this learner.

FRAME: readout
OFF-FRAME: binary response reconstruction on archived software experiments
CARRIER: software_orbit
REPRO: bash scientist.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn a transferable experimental policy from contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: black-box queries, supplied grammar and symbolic offline check
"""
from functools import lru_cache
from itertools import product
import numpy as np
import maple


class Budget(Exception):
    pass


def predict(terms, x):
    return sum((x & mask) == mask for mask in terms) % 2


@lru_cache(None)
def contrast(width):
    """Canonicalize the star of paid contrasts before running Maple's minimum-cover test."""
    if not width:
        return ()
    rows = np.ones((width + 1, width), dtype=int)
    rows[1:] -= np.eye(width, dtype=int)
    data = maple.Table({i: rows[:, i:i+1] for i in range(width)})
    keys, _ = maple.support(data, np.array([1] + [0] * width))
    return tuple(keys)


def diagnose(ask, challenges, schedule):
    """Only observed failures of the current predictor cause edits."""
    replies, terms, edits = {}, set(), []

    def wrong(x):
        if x not in replies:
            if len(replies) == 512:
                raise Budget
            replies[x] = ask(x)
        return predict(terms, x) != replies[x]

    def isolate(x):
        # A rejected group need not contain only indispensable switches.
        def strip(mask, block):
            trial = mask ^ sum(block)
            if wrong(trial):
                return trial
            if len(block) == 1:
                return mask
            mid = (len(block) + 1) // 2
            return strip(strip(mask, block[:mid]), block[mid:])

        last = edits[-1][1].bit_count() if edits else 0
        while True:
            start = x
            bits = [1 << i for i in range(x.bit_length()) if x & (1 << i)]
            while bits:
                n = len(bits)
                k = schedule(n, x.bit_count() - n, last)
                if not 1 <= k <= n:
                    raise ValueError("Invalid policy")
                x = strip(x, bits[:k])
                bits = bits[k:]
            if start == x:
                break
        # These neighbors were all tested in the last pass (no extra access).
        live = [1 << i for i in range(x.bit_length()) if x & (1 << i)]
        if not wrong(x) or any(wrong(x ^ bit) for bit in live):
            raise ArithmeticError("Unstable contrast")
        return sum(live[j] for j in contrast(len(live)))

    streak = 0
    try:
        for x in challenges:
            if wrong(x):
                support = isolate(x)
                terms.symmetric_difference_update((support,))
                edits.append((x, support, len(replies)))
                streak = 0
            else:
                streak += 1
                if streak == 32:
                    break
    except Budget:
        pass
    return dict(terms=sorted(terms), edits=edits, paid=list(replies.items()), finished=streak == 32)


FIXED = {
    "unit": lambda n,k,d: 1,
    "three": lambda n,k,d: min(n,3),
    "half": lambda n,k,d: (n+1)//2,
    "all": lambda n,k,d: n,
    "order": lambda n,k,d: (n+max(d,1)-1)//max(d,1),
}


def programs(width):
    """Breadth first, count every syntax before behavioral deduplication."""
    env = np.array([(p,k,d) for p in range(1,width+1)
                    for k in range(width+1-p) for d in range(width+1)]).T
    leaves = list(zip(('p','k','d'), env)) + [(str(i), np.full_like(env[0], i)) for i in (1,2,3)]
    yield from leaves
    levels = {1:leaves}
    for size in (3,5):
        levels[size] = []
        for length in range(1,size,2):
            for (a,x),(b,y) in product(levels[length], levels[size-length-1]):
                for op, val in (('+',x+y), ('-',x-y), ('*',x*y), ('//',x//np.maximum(1,y))):
                    rhs = f'max(1,{b})' if op == '//' else b
                    expr = (f'({a}{op}{rhs})', val)
                    levels[size].append(expr)
                    yield expr


def learn(oracle, challenges, width):
    """Use source only. The branch score is billable black-box replies, with a cap penalty."""
    cache, seen, records = {}, {}, []
    def ask(x):
        if x not in cache:
            if len(cache) == 32768:
                raise Budget
            cache[x] = oracle(x)
        return cache[x]
    offsets = {(p,k):sum((width+1-t)*(width+1) for t in range(1,p)) + k*(width+1)
               for p in range(1,width+1) for k in range(width+1-p)}
    best = None
    for index, (expr, values) in enumerate(programs(width)):
        if index >= 512 or len(cache) == 32768:
            break
        if index == 0:
            pending = values
        table = np.minimum(pending, np.maximum(1, values)).astype(np.uint8)
        sig = table.tobytes()
        if sig in seen:
            records.append([expr, "same", seen[sig]])
            continue
        seen[sig] = index
        run = diagnose(ask, challenges, lambda p,k,d:int(table[offsets[p,k]+d]))
        score = len(run['paid']) if run['finished'] else 513
        records.append([expr, score, len(run['paid'])])
        if best is None or score < best[0]:
            best = score, expr, run
    if best is None or best[0] == 513:
        raise RuntimeError("No policy finished development")
    return dict(program=best[1], source=best[2], source_queries=list(cache.items()), policies=records)


def program_source(expr):
    return ("def run(ctx, obs):\n"
            "    p,k,d = obs['state']\n"
            f"    return {{'take': max(1,min(p,{expr}))}}\n")


def instrument_source(terms):
    return ("def run(ctx, obs):\n"
            "    x = obs['x']\n"
            f"    masks = {list(terms)!r}\n"
            "    return {'error': sum((x & a) == a for a in masks) % 2}\n")
