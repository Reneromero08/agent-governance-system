"""Exploratory decomposition of initial evidence and post-change updating at fixed histories.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B carryover.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to retire evidence about exception locations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from collections import Counter, defaultdict
import json

from panels import HERE, POLICY, digest, encode, require, seal
from independent import BASE, SIZE, accumulate, fraction, histories

FILE = HERE / "carryover.json"


def four(samples, before, table):
    # Fork each incoming memory at the evaluator's boundary. Both forks
    # must issue exactly the same forecast before their first new answer.
    scores = Counter()
    for initial, start in before.items():
        for rule in ("parent", "learned"):
            state = start
            for i, x in enumerate(samples):
                w = fraction(state)
                if i:
                    scores[initial+"_"+rule] += x.loss(w)
                else:
                    require(w == fraction(start), "Different first weights")
                r = table[x.label] if rule == "learned" else 12
                state = accumulate(state, r, x.gain, x.variance)
    scores["n"] = len(samples)-1
    return scores


def attribution(total, rows):
    scale = total["n"]*SIZE
    def brier(k):
        return round(total[k]/scale, 10)
    parts = ("learned_learned", "learned_parent", "parent_learned", "parent_parent")
    # Average the two orders of changing factors. Both contributions
    # use the same denominator and add exactly before display rounding.
    ll, lp, pl, pp = (total[k] for k in parts)
    incoming, reaction = (ll-pl)+(lp-pp), (ll-lp)+(pl-pp)
    require(incoming+reaction == 2*(ll-pp), "Loss decomposition")
    pairs = {}
    for prior in ("parent", "learned"):
        gaps = [r[prior+"_learned"]-r[prior+"_parent"] for r in rows]
        pairs[prior] = dict(wins=sum(v < 0 for v in gaps), ties=gaps.count(0),
                            delta=round(sum(gaps)/scale, 10))
    return dict(n=total["n"], brier={k: brier(k) for k in parts}, comparisons=pairs,
                incoming=round(incoming/(2*scale), 10), reaction=round(reaction/(2*scale), 10),
                difference=round((ll-pp)/scale, 10))


def diagnose(write=False):
    table = json.loads(POLICY.read_bytes())["table"]
    results = json.loads((HERE / "results.json").read_bytes())
    panels = defaultdict(list)
    for _, _, t1, t2, histories_ in histories("test"):
        group = defaultdict(Counter)
        for h, steps in enumerate(histories_[:2]):
            memory = dict(parent=BASE, learned=BASE)
            for i, x in enumerate(steps):
                if i in (t1, t2):
                    name = "to_rule" if (i == t1) == bool(h) else "to_shuffle"
                    score = four(steps[i:i+4], memory, table)
                    group[name].update(score)
                    group["pooled"].update(score)
                for name, k in [("parent", 12), ("learned", table[x.label])]:
                    memory[name] = accumulate(memory[name], k, x.gain, x.variance)
        for name, row in group.items():
            panels[name].append(row)
    report = {}
    for name, rows in panels.items():
        total = sum(rows, Counter())
        primary = results["totals"]["two_four" if name == "pooled" else name+"_two_four"]
        require((total["learned_learned"], total["parent_parent"], total["n"]) ==
                (primary["learned"], primary["r12"], primary["n"]), "Observed paths differ")
        report[name] = attribution(total, rows)
    result = dict(status="exploratory", report=report, code=digest(HERE / "carryover.py"),
                  inputs=digest(HERE / "results.json"))
    seal(FILE, encode(result), write)
    print("Exploratory carryover check", report["pooled"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    diagnose(parser.parse_args().write)
