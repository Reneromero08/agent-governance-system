"""Price a bit from current partitions and pilot errors alone.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_consult.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when another observer can improve an inquiry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite simulated observers with anonymous sign panels
"""
from functools import cache
from itertools import combinations, combinations_with_replacement

Q = 4096
SCALE = Q * 32 * 8
FEES = (1, 4, 8, 16)  # units of 1/256 repair
WIDTHS = (1, 2, 4, 8, 16)
FIRST = (4, 16)


def size(a):
    return min(a.bit_count(), 8-a.bit_count())


def cell(a, b):
    # The two by two table up to exchanging questions and reversing either sign.
    a = a ^ 255 if a.bit_count() > 4 else a
    b = b ^ 255 if b.bit_count() > 4 else b
    i, j = sorted((a.bit_count(), b.bit_count()))
    overlap = (a & b).bit_count()
    if j == 4:
        overlap = min(overlap, i-overlap)
    return 100*i+10*j+overlap


def rounded(total, count):
    return (2*Q*total+count)//(2*count) if count else 0


def band(errors):
    d = min(errors, 32-errors)
    return 0 if d == 0 else 1 if d <= 10 else 2


def fee_mask(gain, units):
    # If equal, decline. One bit for each fee in increasing order.
    return sum(1 << i for i, fee in enumerate(FEES) if gain*256 > fee*units)


def menu(first):
    """The earliest pair for each possible set of features suffices."""
    sizes = tuple(map(size, first))
    options = {}
    for i, j in combinations_with_replacement(range(len(first)), 2):
        if i != j and first[i] ^ first[j] in (0, 255):
            continue
        code = cell(first[i], first[j]) if i != j else -1
        options.setdefault((sizes[i], sizes[j], code), 16*i+j)
    return sizes, list(options.items())


def quote(current, fit, errors, detailed=True):
    """Numerator in units of 1/SCALE. Only pilot errors enter the noise estimate."""
    if not 0 <= errors <= 32:
        raise ValueError("Expected 32 binary pilots")
    sizes, options = current
    means, diff = fit["means"], fit["joint" if detailed else "pooled"]
    solo = max(range(len(sizes)), key=lambda i: means[sizes[i]])
    base = 32*means[sizes[solo]]
    reliability = abs(16-errors)
    best, pair = -1, None
    for (i, j, code), ab in options:
        delta = 0 if code == -1 else diff[code if detailed else code//10]
        value = 16*(means[i]+means[j]) + reliability*delta
        if value > best:
            best, pair = value, ab
    return solo, pair, best-base


def gate_keys(n, k, errors, largest):
    prefix = f"{n}/{k}/{band(errors)}"
    return prefix, prefix+f"/{largest}"


def plan(first, errors, tables, gates):
    """The only entry point for the buyer. No stream or other reader's data."""
    current = menu(first)
    largest = max(current[0])
    out = []
    for k in WIDTHS:
        fit = tables[str(k)]
        solo, pair, gain = quote(current, fit, errors)
        _, alt, alt_gain = quote(current, fit, errors, False)
        masks = []
        for name in gate_keys(len(first), k, errors, largest):
            total, count = gates.get(name, (0, 1))
            masks.append(fee_mask(total, count*32))
        out.append([solo, pair, fee_mask(gain, SCALE), alt, fee_mask(alt_gain, SCALE), *masks])
    return out


def decide(first, width, errors, fit, gates):
    return plan(first, errors, fit, gates)[WIDTHS.index(width)]


@cache
def split(group, column):
    return min(2, (group & column).bit_count()) + min(2, (group & ~column).bit_count())


def value(a, middle):
    return max(split(a, z) for z in middle) + max(split(255 ^ a, z) for z in middle)


def send(a, b, middle):
    """The other reader can recommend one of the two nominated questions."""
    return int(value(b, middle) > value(a, middle))


def decode(pair, errors, received):
    if received not in (0, 1):
        raise ValueError("One binary response required")
    return divmod(pair, 16)[received ^ int(errors > 16)]


def values(first, middle):
    # Cumulative maxima over nested access to the second panel.
    out = [[] for _ in WIDTHS]
    for a in first:
        lo = hi = 0
        for r, k in enumerate(WIDTHS):
            for z in middle[k//2:k]:
                lo = max(lo, split(a, z))
                hi = max(hi, split(255 ^ a, z))
            out[r].append(lo+hi)
    return out


def learn(examples):
    totals = [dict(means=[[0, 0] for _ in range(5)],
                   joint=[[0, 0] for _ in range(445)], pooled=[[0, 0] for _ in range(45)])
              for _ in WIDTHS]
    for first, middle in examples:
        pairs = [(i, j, cell(first[i], first[j])) for i, j in combinations(range(len(first)), 2)
                 if first[i] ^ first[j] not in (0, 255)]
        for row, v in zip(totals, values(first, middle), strict=True):
            for a, score in zip(first, v, strict=True):
                item = row["means"][size(a)]
                item[0] += score
                item[1] += 1
            joint, pooled = row["joint"], row["pooled"]
            for i, j, code in pairs:
                d = abs(v[i]-v[j])
                for item in (joint[code], pooled[code//10]):
                    item[0] += d
                    item[1] += 1
    model = {str(k): {key: [rounded(*x) for x in items] for key, items in row.items()}
             for k, row in zip(WIDTHS, totals, strict=True)}
    counts = {str(k): {key: {str(i): x for i, x in enumerate(items) if x[1]} for key, items in row.items()}
              for k, row in zip(WIDTHS, totals, strict=True)}
    return model, counts
