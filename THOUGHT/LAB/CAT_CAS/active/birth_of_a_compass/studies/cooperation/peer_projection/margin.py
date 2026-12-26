"""Exploratory follow-up. When can the private decisions wait?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B margin.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer adaptive measurements when signals have no shared reference
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous synthetic panels with calibrated supports and private markers
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import combinations_with_replacement, combinations
from random import Random

from project import HERE, check, partition
from planner import finish
from coordinate_cases import Loan, anonymous, bench, generate
from audit_plan import replay
from conditional import encode, signal

SEED = 12192500


def settle(answer, f, fixed, delta, peers):
    """One possible fixed label, and both labels of every untouched peer.

    Each pair (i,d) records d mismatches already spent by i. Peers have
    2*f+1 copies each. No other purchases may be touched.
    """
    counts = {}
    for i, d in peers:
        check(0 <= d <= f and delta < 2*d, "Insufficient private margin")
        for x in (0, 1):
            counts[2*i+x] = sum(answer(i, 1 << x) for _ in range(f-d))
    total = sum(counts.values())
    left = max(delta-total, 0)
    for label, hits in counts.items():
        lead = 2*hits-total
        if lead > 0:
            if total > delta:
                return label
            i, x = divmod(label, 2)
            yes = sum(answer(i, 1 << x) for _ in range(left+lead+1))
            return label if yes > left else fixed
    # Every possible peer is now honest. False membership would
    # require one more error than the fixed candidate has left.
    for i, _ in peers:
        if 2*max(counts[2*i], counts[2*i+1]) == total:
            if all(answer(i, 3) for _ in range(left+1)):
                return 2*i+answer(i, 2)
    return fixed


@dataclass
class Trial:
    f: int
    stock: list
    owner: int
    peers: list
    masks: list
    letters: list


def build(table, f, good, loan):
    axes, peers = partition(table)
    check(len(axes) == 1 and len(peers) == 2, "Test geometry")
    p, = axes
    letters = [table[p][i] for i in peers]
    check(len(set(letters)) == 2, "Repeated location")
    stock = [2*f+1]*3
    stock[p] += 1
    # When the first answer is positive both exterior letters are
    # already off their honest path. Compare two ways to label them.
    first = (1 << f)-1
    masks = [encode(zip(letters, (first, first << 1)), 2*f+1, True),
             encode([(sum(letters), (1 << (f-1))-1 if good else 0)], 2*f+1, True)]
    return Trial(*loan.carry((f, stock, p, peers, masks, letters)))


def decode(plan, yes, word):
    f, width = plan.f, 2*plan.f+1
    h = word.bit_count()
    d = 1-yes+min(h, width-h)
    owner = 2*plan.owner+int(h > f) if d <= f else None
    peers = []
    for i, letter in zip(plan.peers, plan.letters, strict=True):
        spent = yes+(word ^ signal(plan.masks[yes], letter)).bit_count()
        if spent <= f:
            peers.append((i, spent))
    return owner, f-d, peers


def respond(plan, answer):
    yes = answer(plan.owner, 3)
    word = sum(answer(plan.owner, mask) << b for b, mask in enumerate(plan.masks[yes]))
    owner, delta, peers = decode(plan, yes, word)
    if owner is not None:
        return settle(answer, plan.f, owner, delta, peers)
    live = [(i, plan.f-d) for i, d in peers]
    check(live, "Impossible branch")
    return finish(answer, live, max(live, key=lambda t: t[1])[0])


def inspect(plan):
    f = plan.f
    counts = Counter()
    for yes in (0, 1):
        masks = plan.masks[yes]
        check(len(masks) == 2*f+1 and all(m & 3 == 2 for m in masks), "Suffix")
        for word in range(1 << len(masks)):
            owner, delta, peers = decode(plan, yes, word)
            honest = sum(d == 0 for _, d in peers)
            check(int(owner is not None)+honest <= 1, "Failed projected tree")
            counts["tested"] += 1
            if owner is not None and peers:
                d = min(d for _, d in peers)
                counts["insufficient"] += int(delta >= 2*d)
                counts["new_only"] += int(d <= delta < 2*d)
                counts["tight"] += int(delta == 2*d-1)
    return dict(counts)


def mixed(f):
    digest = sha256()
    n = 2*f+1
    batches = trials = longest = 0
    for r in (1, 2, 3):
        for ds in combinations_with_replacement(range(1, f+1), r):
            peers = list(enumerate(ds))
            for delta in range(min(2*min(ds), f+1)):
                batches += 1
                for target in range(2*r+1):
                    allowance = delta if target == 2*r else f-ds[target//2]
                    for k in range(allowance+1):
                        for faults in combinations(range(r*n), k):
                            used = [0]*r

                            def answer(i, mask):
                                cell = (1 << (target % 2)) if target//2 == i else 4
                                serial = i*n+used[i]
                                used[i] += 1
                                check(used[i] <= n, "Private overdraw")
                                return int(bool(mask & cell)) ^ int(serial in faults)

                            result = settle(answer, f, 2*r, delta, peers)
                            check(result == target, ("Wrong private decision", ds, delta,
                                                     target, result, faults))
                            digest.update(bytes([r, *ds, delta, target, k, *faults, *used]))
                            longest = max(longest, max(used))
                            trials += 1
    return dict(f=f, profiles=batches, assignments=trials, most_at_one_peer=longest,
                digest=digest.hexdigest())


def evaluate():
    def pins():
        return {s: sha256((HERE/s).read_bytes()).hexdigest()
                for s in ("margin.py", "results.json")}

    sources, loan = pins(), Loan(SEED)
    trials, profiles = [], []
    for f in range(1, 5):
        panel, _ = anonymous(generate((2,), set(), [(0,), (1,)]), Random(SEED+f), loan)
        old, new = (build(panel, f, good, loan) for good in (False, True))
        check(old.stock == new.stock and old.masks[0] == new.masks[0], "Changed control")
        bad, repaired = inspect(old), inspect(new)
        check(bool(bad["insufficient"]) == (f > 1), "Failure boundary")
        check(not repaired["insufficient"] and repaired["new_only"], "Bad repair")
        trial = replay(panel, new, respond)
        record = dict(f=f, price=sum(new.stock), original=bad, revised=repaired, replay=trial)
        if f == 2:
            record.update(table=panel, plans=[asdict(old), asdict(new)])
        trials.append(record)
        profiles.append(mixed(f))
        print(f, bad, repaired, trial["assignments"], profiles[-1]["assignments"], flush=True)
    check(pins() == sources, "Inputs changed")
    return dict(sources=sources, probes=trials, mixtures=profiles, receipt=loan.receipt())


if __name__ == "__main__":
    options = bench.options()
    bench.write_or_check(evaluate(), str(HERE/"margin.json"), options.write)
