"""Independently grade the extra wiring test and reprice its spare-button shortcut.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh replay_wiring247.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn when to withdraw an intervention assumption
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous challenge of a simulated uncertainty panel
OFF-FRAME: classify finite responses on archived numerical levels
"""
from collections import Counter, defaultdict

from bound235 import pins, load
from grade247 import GRADE, loaded, profiles
from inspect240 import columns
from learn247 import sample, sockets, WIDTH
from peel227 import mode, save, encoded, need, digest
from rewire247 import WIRING
from screen242 import source
from train245 import CUT


def replay(tree, laws, truth, buttons):
    # Independent translation from mask to the three original coordinates.
    def translate(m):
        return sum((1 << k) for k, b in enumerate(buttons) if m & (1 << b))

    def experiment(law, row, mask):
        base = translate(mask)
        if law:
            anchor, spare, target = law
            if mask & (1 << spare) and base == anchor:
                base = target
        return truth[row][base]

    counts = Counter()
    for i, law in enumerate(laws):
        node = tree
        history = set()
        while "ask" in node:
            j, m = node["ask"]
            need(0 <= j < len(truth) and 0 < m < 1 << WIDTH and (j, m) not in history, "Invalid path")
            history.add((j, m))
            node = node["yes" if experiment(law, j, m) else "no"]
        need(node["wiring"] == i, "Wrong leaf")
        counts[len(history)] += 1
    return counts


def extension(r, policy, buttons, law):
    # The learned policy uses original actions only. A spare alias can lower
    # a three-press remedy to two. It never changes any spare-free query.
    def compact(mask):
        return sum(1 << k for k, b in enumerate(buttons) if mask & (1 << b))
    node = policy
    while "ask" in node:
        node = node["yes" if r[compact(node["ask"])] else "no"]
    old = compact(node["recommend"])
    need(r[old] and old.bit_count() == min(i.bit_count() for i in range(8) if r[i]), "Bad base policy")
    anchor, _, target = law
    new = 8 | anchor if old.bit_count() > 2 and target == old else old
    outcomes = list(r) + list(r)
    outcomes[8+anchor] = r[target]
    need(outcomes[new] and new.bit_count() == min(i.bit_count() for i in range(16) if outcomes[i]),
         "Nonminimal corrected request")
    reversal = any(outcomes[i] and not outcomes[i | b] for i in range(16) for b in (1, 2, 4, 8))
    return reversal, old.bit_count()-new.bit_count()


def run():
    d = load(WIRING)
    need(pins(*d["inputs"]) == d["inputs"], "Wiring evidence changed")
    truth, layout, _, _ = sample()
    buttons = sockets(layout)[:3]
    counts = replay(d["tree"], d["wiring"], truth, buttons)
    n = len(d["wiring"])
    need((n-1).bit_length() == max(counts) and sum(counts.values()) == n, "Depth gap")
    families = defaultdict(list)
    for law in d["wiring"]:
        if law:
            families[law[0], law[2]].append(law)
    need(all(sorted(m[1] for m in laws) == sorted(set(range(WIDTH))-set(buttons))
             for laws in families.values()), "Wiring equivalence failed")
    # The physical gate depends only on whether that one spare participates.
    # Each relabeling has the same set of sixteen effective request profiles.
    data = columns(source("mixed")[0], (7,), False)
    records = profiles(data)
    arms = load(GRADE)["tags"]
    need(all(digest(encoded(records)) == a["records_sha256"] for a in arms.values()), "Arm changed")
    subsets = dict(calibration=Counter(r for r in truth if not r[0]),
                   all=Counter(r for t, r in records),
                   late=Counter(r for t, r in records if t[0] >= CUT),
                   late_distinct=Counter(r for t, r in records if t[0] >= CUT and len({j//2 for j in t}) == 4))
    policy = loaded()["worlds"]["clean"]["tree"]
    variants = {}
    for (anchor, target), laws in sorted(families.items()):
        amounts = {}
        for tag, rows in subsets.items():
            reversals = saved = 0
            for r, count in rows.items():
                rev, delta = extension(r, policy, buttons, laws[0])
                reversals += rev*count
                saved += delta*count
            amounts[tag] = dict(warnings=sum(rows.values()), with_reversal=reversals,
                                decreased_cost=saved, errors_after=0)
        variants[f"{anchor}->{target}"] = amounts
        print(anchor, target, amounts["all"], amounts["late"], flush=True)
    print("Worst depth", max(counts), "count", n)
    return dict(inputs=pins("replay_wiring247.py", WIRING, GRADE, "grade247.py"),
                variants=variants, depth=dict(counts))


if __name__ == "__main__":
    write = mode()
    save("replay_wiring247.json", encoded(run()), write)
