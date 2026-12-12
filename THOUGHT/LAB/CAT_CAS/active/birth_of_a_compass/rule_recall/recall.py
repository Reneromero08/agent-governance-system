"""Measure reuse of a dormant rule before the returning observations identify it.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B recall.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 recognizing a returning geometry after loss of trust
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from collections import Counter, defaultdict
import json

from blind import COMMIT, predict
from slot import library, UNIT, DEN
from acquisition import ARMS, HERE, IDS, TAPE, digest, encode, load, require, schedule, seal
from CAT_CAS.active.birth_of_a_compass.rule_recall.scores import finish, score

RESULT = HERE / "results.json"


def run_stream(s, panels, issued, totals):
    plan = schedule(s)
    a, b, gap, fork = (plan[k] for k in ("a", "b", "gap", "fork"))
    table = defaultdict(Counter)
    stored, slept, first, unique, posterior = [None]*5
    first_view = None
    previous = set()
    compatible = [list(range(96)) for _ in ARMS]
    for i in range(96):
        row = next(panels)
        x, j = row["public"], row["q"]
        require((row["s"], row["i"]) == (s, i), "Panel order")
        if i < 16:
            previous.add(x)
            continue
        batch = next(issued)
        original = batch[0]
        require(all(q.public == x for q in batch) and original == batch[3], "Alias or public drift")
        if i <= fork:
            require(all(q == original for q in batch), "Premature separation")
            if stored is None and original.h >= 0:
                stored = i-1
            if slept is None and original.run >= 0:
                slept = i-1
        if i < fork:
            if i >= gap:
                table["gap"].update(score(original, row["faces"][0], j))
            previous.add(x)
            continue

        t = i-fork
        if not t:
            entry = original
        remaining = compatible[0]
        require(b in remaining, "Return excluded")
        if unique is None and len(remaining) == 1:
            unique = t
        if posterior is None and original.top80 == b:
            posterior = t
        if first is None and original.active("recall"):
            first = t
            first_view = dict(left=list(remaining), mass=original.mass, before80=original.top80 != b,
                              unseen=x not in previous,
                              exact=all(v == DEN*(row["faces"][0] >> k & 1)
                                        for k, v in enumerate(original.forecast("recall"))))
        words = library.translations(x)
        for k, arm in enumerate(ARMS):
            y = row["faces"][k]
            candidates = compatible[k]
            values = score(batch[k], y, j, words, candidates)
            table[arm].update(values)
            table[("early_" if t < 10 else "late_")+arm].update(values)
            if t < 24:
                totals[f"{arm}_{t}"].update(values)
            compatible[k] = [h for h in candidates if (words[h] ^ y) >> j & 1 == 0]
        previous.add(x)

    encoded = entry.h == b and stored is not None and 16 <= stored < gap
    asleep = encoded and slept is not None and gap <= slept < fork
    inactive = asleep and 0 <= entry.run < 5
    used_early = inactive and first is not None and 1 <= first <= 5
    ambiguous = used_early and len(first_view["left"]) > 1
    below80 = ambiguous and first_view["before80"]
    exact = below80 and first_view["exact"]
    new_view = exact and first_view["unseen"]
    low = inactive and entry.low and 2*entry.w <= UNIT
    for group, counts in table.items():
        totals[group].update(counts)
    return dict(s=s, **plan, reference=entry.ref == a, recorded=entry.h, stored=stored, slept=slept,
                carried=entry.run, at_fork_mass=entry.mass, at_fork_weight=entry.w,
                first=first, unique=unique, posterior=posterior, event=first_view,
                encoded=encoded, asleep=asleep, inactive=inactive, used_early=used_early,
                ambiguous=ambiguous, below80=below80, exact=exact, new_view=new_view,
                strict=new_view, no_carry=new_view and entry.run == 0,
                low_at_fork=low, strict_low=new_view and low, scores=table)


def replay(write=False):
    # Finish the entire public run before opening any evaluator-only truth.
    predictions = iter(predict(write))
    panels = iter(load())
    totals = defaultdict(Counter)
    streams = [run_stream(s, panels, predictions, totals) for s in IDS]
    require(next(predictions, None) is None and next(panels, None) is None, "Trailing panels")
    result = finish(streams, totals)
    # Compare over a common horizon, including every false use of the archive.
    for control in ("novel", "shuffle"):
        require(all(v["scores"][control]["n"] == v["scores"]["return"]["n"] > 0
                    for v in streams), f"Unpaired control: {control}")
        row = result["summary"][control]
        print(control, row["uses"]["recall"], "uses over", row["n"], "forecasts",
              "Brier change vs parent", result["paired"][control]["parent"]["difference"])
    result.update(tape=digest(TAPE), blind=digest(COMMIT), evaluation=digest(HERE / "recall.py"),
                  arithmetic=digest(HERE / "scores.py"))
    seal(RESULT, encode(result), write)
    print(result["counts"], result["gates"], "combined", result["passed"], flush=True)
    print(result["delays"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--write", action="store_true")
    flags.add_argument("--check", action="store_true")
    replay(parser.parse_args().write)
