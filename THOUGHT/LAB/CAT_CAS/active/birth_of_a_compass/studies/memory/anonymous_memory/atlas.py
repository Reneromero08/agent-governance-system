"""Enumerate every ten-age veto filter and test the post hoc image theorem.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer transferable memory from local evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite observers on reversible sign panels
"""
from collections import Counter

from calibration import FILTERS
from observers import WIDTH, WORDS, FULL, label, refine
from tapes import HOME, check_file, encode, read, require, source_hashes


def clocks(kernel):
    """Index by conflict history. Set bit t iff the old history vetoes after t matches."""
    values = [0]
    for i in range(WIDTH):
        values += [v | (kernel >> i) for v in values]
    return values


def constant_outputs(state, veto):
    """Independently compare all target responses, packed along the target axis."""
    representatives = {}
    differences = 0
    for w, c in enumerate(state):
        u = representatives.setdefault(c, w)
        if u == w:
            continue
        for t in range(WIDTH):
            differences |= veto[(w << t) & FULL] ^ veto[(u << t) & FULL]
    return ((1 << WORDS)-1) ^ differences


def certify_pair(d, target):
    """Check the safe-shift construction or its two-history obstruction."""
    w = FULL ^ target
    safe = FULL ^ d[w]
    built = d[safe]
    if built & w:
        raise ValueError("Introduced an unwanted age")
    if target == built:
        return True
    missing = target ^ built
    y = w | (missing & -missing)
    require(d[w] == d[y] and not w & target and y & target, "Missing separation")
    return False


def census(write=False):
    # Row w packs the current rejection of every target on history w.
    space = range(WORDS)
    veto = [sum(1 << target for target in space if w & target) for w in space]
    selected = set(FILTERS.values())
    capable, sizes, example = [], [], {}
    for k in space:
        table = tuple(int(not k & w) for w in space)
        state = refine(table)
        d = clocks(k)
        require(state == label(d), "Predictive partition mismatch")
        image = set(d)
        bits = sum(1 << b for b in image)
        require(constant_outputs(state, veto) == bits, "Transfer relation mismatch")
        require(all(certify_pair(d, b) == (b in image) for b in space), "Wrong decoder or obstruction")
        sizes.append(len(image))
        if selected <= image:
            capable.append(k)
        if k in selected or k in (0, 512, FULL):
            example[str(k)] = dict(states=len(image), reproduces=sorted(image) if len(image) <= 32 else "all")
    transport = read("results.json")["transport"]
    for a, src in FILTERS.items():
        for b, dst in FILTERS.items():
            require((transport[a+"-"+b]["extra"] == 0) == (dst in example[str(src)]["reproduces"]),
                    "Measured class dictionary contradicts theorem")

    # Allow an arbitrary finite state machine to prepare for an unknown target.
    paths = list(zip(*(clocks(k) for k in FILTERS.values()), strict=True))
    classes = len(set(paths))
    optimum = min(sizes[k] for k in capable)
    best = [k for k in capable if sizes[k] == optimum]
    require(optimum >= classes, "Product lower bound")
    joint = dict(states=classes, fixed_bits=(classes-1).bit_length(), covering_filters=len(capable),
                 best_single_states=optimum, best_single_masks=best)
    summary = dict(hashes=source_hashes(HOME, ["results.json", "Transport.lean", "atlas.py"]),
                   width=WIDTH, pairs=WORDS**2, exact=sum(sizes), obstructed=WORDS**2-sum(sizes),
                   states_per_mask=sizes, examples=example, state_counts=dict(Counter(sizes)), joint=joint)
    check_file("atlas.json", encode(summary), write)
    print("Exact transfers", sum(sizes), "of", WORDS**2, "joint", joint)
    return summary
