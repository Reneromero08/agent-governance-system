"""Choose first sites by simulating only public panels from the old training bank.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_future.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 forecast the future ambiguity created by a question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched interventions in finite reversible sign worlds
"""
from collections import defaultdict
from functools import reduce
from operator import and_
import json

from branching import HOME, ALL, columns, require, source_hashes
from ranking import predict

PINS = {
    "FORGETTING_TEST.md": "7b3df28c44ce315316329e3209474fbad79c0b609bff0b55c981a110cac7c29f",
    "results.json": "93902fd8c4451a45a54345c77a7ebb5b567942e2cc664fad34ec296cfe430d08",
    "forgetting.json": "05c660359a1c46569cd3dd3f8ddc1bcbcad728112d97d5d15f4f06523e5835b4",
    "train_paid.jsonl": "4167c73b8b88dfbe635b9674d423528c6ea4ea0aa92f23d75cc8d5070a485279",
    "fit.json": "203d57ed47aa572e88d49585c1bc51e14f67ab15d289cef0e2776259de89847d",
}
TIED = ("cyclic", "frozen", "fewest", "simulated", "retained")
OPEN = ("challenge", "split", "frozen", "fewest", "simulated")


def old_futures():
    require(source_hashes(HOME, PINS) == PINS, "Different prospective inputs")
    bank = map(json.loads, (HOME/"train_paid.jsonl").read_bytes().splitlines())
    out = []
    for s, row in zip(range(1900, 1964), bank, strict=True):
        require(row["s"] == s, "Training order")
        for i in (18, 40, 62, 84):
            out.append(tuple((columns(x), q) for x, q in row["public"][i:i+2]))
    return tuple(out)


def sign_masks(cols, memory):
    b = 1 << memory
    return tuple(c if c & b else ALL ^ c for c in cols)


def next_mask(pool, masks, q):
    size = pool.bit_count()
    best, gap = q, size+1
    for i in range(16):
        j = (q+i) % 16
        value = abs(2*(masks[j] & pool).bit_count()-size)
        if value < gap:
            best, gap = j, value
            if gap < 2:
                break
    return masks[best]


def simulated(survivors, pool1, pool2, count, frames, expire):
    # The returned mask assumes B answers at the chosen site. An
    # alternative that first differs here cannot reactivate at d.
    total = 0
    if not survivors:
        return 0
    for (first, q), (second, u) in frames:
        keep = next_mask(pool1, first, q)
        surviving = survivors & keep
        if count == 3 and surviving:
            keep2 = next_mask((pool2 if expire else pool1) & keep, second, u)
            surviving &= keep2
        total += surviving.bit_count()
    return total


def choose(view, memory, recent, x, past, fit):
    """No access to future boards or hidden world labels."""
    d, q = view["d"], view["q"]
    require(len(recent) == 5 and d in (2, 3), "Invalid decision")
    today = reduce(and_, recent)
    rivals = today & ~(1 << memory)
    current = sign_masks(columns(x), memory)
    future = [((sign_masks(one, memory), q0), (sign_masks(two, memory), q1))
              for (one, q0), (two, q1) in past]
    _, frozen = predict(view, fit, "blind")
    suffix4, suffix3 = reduce(and_, recent[-4:]), reduce(and_, recent[-3:])
    groups = defaultdict(list)
    sim, retained, pool_size, immediate = [], [], [], []
    cache = {}
    for j, answer in enumerate(current):
        survive = rivals & answer
        groups[survive].append(j)
        a, b = suffix4 & answer, suffix3 & answer
        key = (survive, a, b if d == 3 else 0)
        if key not in cache:
            cache[key] = simulated(survive, a, b, d, future, True)
        sim.append(cache[key])
        retained.append(simulated(survive, today & answer, 0, d, future, False))
        pool_size.append(a.bit_count())
        immediate.append(survive.bit_count())

    def lowest(sites, values):
        return min(sites, key=lambda j: (values[j], (j-q) % 16))

    ties = []
    for mask, sites in groups.items():
        if not mask or len(sites) == 1:
            continue
        require(len({retained[j] for j in sites}) == 1, "Retention control")
        picks = [lowest(sites, scores) for scores in ([0]*16, frozen, pool_size, sim, retained)]
        ties.append([mask, sites, picks])
    unrestricted = [view["challenge"], view["split"], lowest(range(16), frozen),
                    lowest(range(16), list(zip(immediate, pool_size, strict=True))), lowest(range(16), sim)]
    return dict(ties=ties, open=unrestricted, sizes=pool_size, forecast=sim, retained=retained,
                immediate=immediate, rivals=rivals, b=memory, q=q)
