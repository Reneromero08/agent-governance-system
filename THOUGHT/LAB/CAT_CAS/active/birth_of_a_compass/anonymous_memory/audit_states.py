"""Check fits, transport costs and the joint machine directly from future approvals.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer transferable memory from local evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite observers on reversible sign panels
"""
from functools import cache, reduce
from operator import or_

from tapes import read, require

KERNELS = {"3": 7, "5": 31, "7": 127, "9": 511, "sparse": 37}
AGES = range(10)
SPACE = range(1024)
RULES = range(96)
ALL = 2**96-1


def history(rows):
    return [sum(((r >> h) & 1) << i for i, r in enumerate(reversed(rows))) for h in RULES]


@cache
def signatures(k):
    return [sum(1 << t for t in AGES if k & (w << t)) for w in SPACE]


def number(values):
    unique = list(dict.fromkeys(values))
    return [unique.index(v) for v in values], unique


@cache
def states(k):
    return number(signatures(k))


@cache
def expected(k):
    classes, values = states(k)
    table = "".join("0" if w & k else "1" for w in SPACE)
    rows = [[int(v % 2 == 0), values.index(v//2), values.index(v//2 | k)] for v in values]
    return dict(table=table, states=classes, transitions=rows, timer=k & (k+1) == 0)


def verify_fit(purchases, entry, fits, side):
    require(entry["purchases"] == purchases, "Wrong paid signs")
    seen = set()
    for i in range(51):
        words = history(purchases[i:i+10])
        seen.update(words)
        for k, answers in zip(KERNELS.values(), entry["feedback"], strict=True):
            approvals = sum(1 << h for h, w in enumerate(words) if not w & k)
            require(len(answers) == 51 and approvals == answers[i], "Bad private feedback")
    missing = []
    for k, fit in zip(KERNELS.values(), fits, strict=True):
        # The known true response has one maximal approval and one minimal
        # rejection per relevant age. Monotonicity requires observing all.
        if side:
            needed = {1023 ^ k} | {1 << i for i in AGES if k >> i & 1}
            ambiguous = needed-seen
        else:
            covered = reduce(or_, (w for w in seen if not w & k), 0)
            residual = {w & k for w in seen}
            ambiguous = {1 << i for i in AGES if not covered >> i & 1 and 1 << i not in residual}
        require((fit is None) == bool(ambiguous), "Unjustified certainty or refusal")
        if ambiguous:
            missing.append([k, sorted(ambiguous)])
        else:
            require(fit == expected(k), "Wrong class, transition or timer")
    return missing


@cache
def options(a, b):
    src, values = states(a)
    dst = states(b)[0]
    opts = [set() for v in values]
    for u, v in zip(src, dst, strict=True):
        opts[u].add(v)
    return [sorted(v) for v in opts]


def packet_for(words, a, b):
    """Encode in the opposite direction using fixed-width binary text."""
    src, dst = states(a)[0], states(b)[0]
    book = options(a, b)
    base, extra = (len(book)-1).bit_length(), (max(map(len, book))-1).bit_length()
    bits = ""
    for w in reversed(words):
        bits += format(src[w], "0%db" % base)
        if extra:
            bits += format(book[src[w]].index(dst[w]), "0%db" % extra)
    return int(bits, 2).to_bytes(len(bits)//8, "little").hex()


def audit_costs():
    proofs = read("results.json")["transport"]
    for a, src in KERNELS.items():
        for b, dst in KERNELS.items():
            proof = proofs[a+"-"+b]
            pools = options(src, dst)
            worst = max(map(len, pools))
            require(proof["max_choices"] == worst and proof["extra"] == (worst-1).bit_length()
                    and proof["base"] == (len(pools)-1).bit_length(), "Incorrect fixed length")
            if worst == 1:
                require(proof["witness"] is None, "Spurious witness")
            else:
                x, y = proof["witness"]
                require(signatures(src)[x] == signatures(src)[y] and signatures(dst)[x] != signatures(dst)[y],
                        "Witness does not force an extra message")


def audit_joint():
    info, late = read("sender.json"), read("late.json")
    product = list(zip(*(signatures(k) for k in KERNELS.values()), strict=True))
    classes, distinct = number(product)
    require(classes == info["classes"] and len(distinct) == len(info["steps"]) == 27, "Wrong joint machine")
    masks = []
    for i, z in enumerate(distinct):
        # Complement of the largest history in this class, as in Bank.lean.
        largest = reduce(or_, (w for w in SPACE if classes[w] == i), 0)
        excluded = reduce(or_, (k >> t for k, v in zip(KERNELS.values(), z, strict=True)
                                for t in AGES if not v >> t & 1), 0)
        require(classes[largest] == i and largest ^ excluded == 1023, "Dual reconstruction failed")
        masks.append(excluded)
    require(sorted(masks) == late["supported"], "Incorrect late menu")
    require(set(map(int, late["refused"])) == set(SPACE)-set(masks), "Unaccounted policy")
    for k, (x, y) in late["refused"].items():
        require(classes[x] == classes[y] and bool(int(k) & x) != bool(int(k) & y), "Bad witness")
    for w in SPACE:
        require(info["steps"][classes[w]] == [classes[(2*w+b)%1024] for b in (0, 1)], "Wrong update")
    return classes
