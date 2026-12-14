"""Retrospective challenge. Remove every occurrence of one response pattern.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh novel247.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn when to withdraw an intervention assumption
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous challenge of a simulated uncertainty panel
OFF-FRAME: classify finite responses on archived numerical levels
"""
from collections import Counter
from itertools import combinations

from blind247 import discover
from bound235 import pins, load
from grade247 import GRADE, loaded, profiles, truth_table
from inspect240 import columns
from learn246 import projected
from learn247 import LEARN, sample, sockets, WIDTH
from peel227 import digest, encoded, mode, need, save
from screen242 import source
from train245 import CUT

NOVEL = "novel247.json"


def withheld(training, target, wire):
    # Drop every instance of the target, retaining each surviving context's
    # original wiring even in the alternating panel.
    kept = [r for r in training if r != target]
    d = discover(WIDTH, [r[0] for r in kept], lambda i, m: kept[i][projected(m, wire)])
    cache = {}

    def raw(mask):
        if mask not in cache:
            cache[mask] = target[projected(mask, wire)]
        return cache[mask]

    def classify(answer):
        best = min((s.bit_count() for s, b in enumerate(target) if b), default=None)
        if answer is None:
            return "right" if best is None else "missed"
        if not target[projected(answer, wire)]:
            return "failed"
        return "right" if answer.bit_count() == best else "wasteful"

    node = d["tree"]
    while "ask" in node:
        node = node["yes" if raw(node["ask"]) else "no"]
    pick = node["recommend"]
    original = classify(pick)
    path = len(cache)
    # Conservative fallback. Verify proposed success and rule out cheaper
    # alternatives within the recovered addresses, reusing all replies. An
    # absent control still lies outside that conditional guarantee.
    actions = d["actions"]
    success = None
    for n in range(1, len(actions)+1):
        options = [sum(1 << x for x in subset) for subset in combinations(actions, n)]
        options.sort(key=lambda m: (m != pick, m not in cache, m))
        success = next((m for m in options if raw(m)), None)
        if success is not None:
            break
    return dict(hidden_count=len(training)-len(kept), actions=actions,
                questions_train=len(d["trace"]), before=original, after=classify(success),
                recommend=pick, verified=success, tree_queries=path, verified_queries=len(cache))


def challenge(tag, data, training, frozen):
    records = profiles(data)
    need(digest(encoded(records)) == tag["records_sha256"], "Different archive rows")
    wire = sockets(frozen["layout"])
    worlds = {}
    for w in frozen["worlds"]:
        rows = [truth_table(w, j, r) for j, r in enumerate(training)]
        earlier = set(r for r in rows if not r[0])
        whole = Counter()
        later = Counter()
        for j, (t, r) in enumerate(records):
            pattern = truth_table(w, j, r)
            whole[pattern] += 1
            if t[0] >= CUT:
                later[pattern] += 1
        detail = []
        for target in sorted(earlier):
            d = withheld(rows, target, wire)
            detail.append(dict(bits="".join(str(int(v)) for v in target),
                               archive=whole[target], late=later[target], **d))
        summary = dict(calibration_types=len(earlier), later_types=len(later),
                       archive_types=len(whole),
                       unrepresented=sum(v for r, v in whole.items() if r not in earlier),
                       later_unrepresented=sum(v for r, v in later.items() if r not in earlier))
        for rule in ("before", "after"):
            summary[rule] = dict(Counter(r[rule] for r in detail))
        for key in ("tree_queries", "verified_queries"):
            summary[key] = [sum(r[key] for r in detail), max(r[key] for r in detail)]
        worlds[w] = dict(summary=summary, folds=detail)
        print(w, summary, flush=True)
    return worlds


def run():
    frozen = loaded()
    training, _, _, _ = sample()
    gas, _ = source("mixed")
    prior = load(GRADE)
    # Both saved arms have the same signed records and response bits.
    tags = prior["tags"]
    need(tags["nominal"]["records_sha256"] == tags["stress"]["records_sha256"],
         "Report the stress arm separately")
    worlds = challenge(tags["nominal"], columns(gas, (7,), False), training, frozen)
    return dict(inputs=pins(LEARN, GRADE, "grade247.py", "novel247.py"), worlds=worlds)


if __name__ == "__main__":
    write = mode()
    save(NOVEL, encoded(run()), write)
