"""Recover unknown row correspondence and predictive memory partitions from local data.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer transferable memory from local evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite observers on reversible sign panels
"""
from functools import lru_cache

WIDTH = 10
WORDS = 1 << WIDTH
FULL = WORDS-1
RULES = range(96)
ALL = (1 << 96)-1


def distances(boards):
    """Site names and polarities cancel from pairwise Hamming distances."""
    rows = [tuple(sum(((c >> h) & 1) << j for j, c in enumerate(panel)) for panel in boards)
            for h in RULES]
    return [tuple(tuple((u ^ v).bit_count() for u, v in zip(row, other, strict=True))
                  for other in rows) for row in rows]


def colors(matrix, marker):
    label = [marker >> h & 1 for h in RULES]
    return [(label[h], tuple(sorted(zip(label, matrix[h], strict=True)))) for h in RULES]


def register(left, right, first_a, first_b):
    a, b = colors(left, first_a), colors(right, first_b)
    inv = {v: j for j, v in enumerate(b)}
    if len(inv) != 96 or set(a) != set(b):
        return None
    change = [inv[val] for val in a]
    if any(left[i][j] != right[change[i]][change[j]] for i in RULES for j in RULES):
        return None
    return change


def translate(mask, change):
    return sum(1 << j for i, j in enumerate(change) if mask & (1 << i))


def words_from(evidence):
    words = [0]*96
    for conflicts in evidence:
        words = [((w << 1) & FULL) | (conflicts >> h & 1) for h, w in enumerate(words)]
    return words


def examples(purchases, feedback):
    if len(feedback) != len(purchases)-WIDTH+1:
        raise ValueError("Incorrect feedback count")
    pos, neg = set(), set()
    for i, mask in enumerate(feedback):
        for h, w in enumerate(words_from(purchases[i:i+WIDTH])):
            (pos if (mask >> h & 1) else neg).add(w)
    if pos & neg:
        raise ValueError("Inconsistent learner feedback")
    return pos, neg


def conjunction(pos, neg):
    """Find the largest consistent veto set. Each retained age needs a negative witness."""
    top = FULL
    for w in pos:
        top &= ~w
    if any(not top & w for w in neg):
        raise ValueError("Inconsistent conjunction")
    singletons = {top & w for w in neg if (top & w).bit_count() == 1}
    if len(singletons) != top.bit_count():
        return None
    return tuple(int(not j & top) for j in range(WORDS))


def monotone(pos, neg):
    """Downward closure of approvals, upward closure of rejections."""
    yes = [int(w in pos) for w in range(WORDS)]
    no = [int(w in neg) for w in range(WORDS)]
    for k in range(WIDTH):
        bit = 1 << k
        for w in range(WORDS):
            if not w & bit:
                yes[w] |= yes[w+bit]
                no[w+bit] |= no[w]
    if any(a and b for a, b in zip(yes, no, strict=True)):
        raise ValueError("Inconsistent monotone feedback")
    if any(not (a or b) for a, b in zip(yes, no, strict=True)):
        return None
    return tuple(yes)


def label(items):
    catalog = {}
    return tuple(catalog.setdefault(key, len(catalog)) for key in items)


@lru_cache(maxsize=64)
def refine(output):
    """Moore partition refinement over binary continuations."""
    state = label(output)
    while True:
        after = label((state[w], state[(2*w)&FULL], state[(2*w+1)&FULL]) for w in range(WORDS))
        if after == state:
            return state
        state = after


@lru_cache(maxsize=64)
def signatures(output):
    """For each future length, encode all continuations by a bit string."""
    layers = []
    for k in range(WIDTH):
        span = 1 << k
        bands = [bytes(output[base:base+span]) for base in range(0, WORDS, span)]
        layers.append([bands[w % len(bands)] for w in range(WORDS)])
    return label(zip(*layers, strict=True))


def learn(purchases, feedback, side):
    pos, neg = examples(purchases, feedback)
    output = (conjunction if side == 0 else monotone)(pos, neg)
    if output is None:
        return None
    states = (refine if side == 0 else signatures)(output)
    return output, states


@lru_cache(maxsize=64)
def machine(fit):
    outputs, states = fit
    table = {}
    for w, c in enumerate(states):
        row = outputs[w], states[(2*w)&FULL], states[(2*w+1)&FULL]
        if table.setdefault(c, row) != row:
            raise ValueError("Invalid predictive class")
    return tuple(table[i] for i in range(len(table)))


def is_timer(rows):
    """A success is absorbing until a conflict. All conflicts restart the same chain."""
    if len({r[2] for r in rows}) != 1 or sum(r[0] for r in rows) != 1:
        return False
    visited, s = set(), rows[0][2]
    while s not in visited:
        visited.add(s)
        s = rows[s][1]
    return len(visited) == len(rows) and bool(rows[s][0]) and rows[s][1] == s


@lru_cache(maxsize=128)
def dictionary(src, dst):
    """For one source class, how many different target states can it represent?"""
    book, example = {}, None
    for w, (a, b) in enumerate(zip(src[1], dst[1], strict=True)):
        pool = book.setdefault(a, {})
        if b not in pool and pool and example is None:
            example = (next(iter(pool.values())), w)
        pool.setdefault(b, w)
    options = tuple(tuple(sorted(book[a])) for a in range(len(book)))
    bits = (max(map(len, options))-1).bit_length()
    return options, bits, example


def describe(fit):
    if fit is None:
        return None
    rows = machine(fit)
    return dict(table="".join(map(str, fit[0])), states=fit[1], transitions=rows, timer=is_timer(rows))


def pack(words, source, target):
    book, bits, _ = dictionary(source, target)
    base = (len(book)-1).bit_length()
    block = 0
    for i, w in enumerate(words):
        c = source[1][w]
        ix = book[c].index(target[1][w])
        block |= ((c << bits) | ix) << ((base+bits)*i)
    return block.to_bytes(12*(base+bits), "little")


def unpack(packet, source, target, change):
    book, bits, _ = dictionary(source, target)
    width = (len(book)-1).bit_length()+bits
    if len(packet) != 12*width or sorted(change) != list(RULES):
        raise ValueError("Malformed handoff")
    code = int.from_bytes(packet, "little")
    state = [None]*96
    for j in change:
        unit = code & ((1 << width)-1)
        c, ix = unit >> bits, unit & ((1 << bits)-1)
        if c >= len(book) or ix >= len(book[c]):
            raise ValueError("Non-canonical class")
        state[j] = book[c][ix]
        code >>= width
    return state


def pool(state, rows):
    return sum(rows[c][0] << h for h, c in enumerate(state))


def balance(mask, table):
    count = mask.bit_count()
    return min(range(16), key=lambda j: abs(count-2*(table[j] & mask).bit_count()))


def transition(state, rows, conflicts):
    return [rows[c][1+(conflicts >> h & 1)] for h, c in enumerate(state)]
