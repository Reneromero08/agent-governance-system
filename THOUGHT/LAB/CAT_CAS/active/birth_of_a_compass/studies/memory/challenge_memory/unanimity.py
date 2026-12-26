"""Count questions on which all remaining candidates agree, holding each challenge history fixed.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B unanimity.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing a paid comparison to challenge a remembered translation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from collections import Counter
import json

from acquire import HERE, apply_rule, encode, require, seal
from questions import ACTIONS, PAID, source_hashes


def census(write=False):
    data = json.loads((HERE / "results.json").read_bytes())
    journal = list(map(json.loads, PAID.read_bytes().splitlines()))
    actions = list(map(json.loads, ACTIONS.read_bytes().splitlines()))
    stats = {}
    for world in ("novel", "third"):
        pos = data["worlds"].index(world)*4+data["policies"].index("challenge")
        totals = Counter()
        for seq, stream in enumerate(data["streams"]):
            truth = stream["b"] ^ 2 if world == "novel" else stream["third"]
            require(stream["slept"] < stream["fork"], "Delayed standby")
            view = journal[96*seq:96*seq+96]
            # At least five paid signs under a fixed replacement. No window straddles a change.
            for i in range(stream["fork"]+5, 96):
                x, q, now = view[i]
                j, answer = now[pos]
                action = actions[80*seq+i-16][pos]
                left = set(range(96))
                for previous, _, pairs in view[i-5:i]:
                    site, y = pairs[pos]
                    left = {r for r in left if (apply_rule(r, previous) >> site & 1) == y}
                require(truth in left and action[8] == len(left) and action[9] == j == action[-1],
                        "Inconsistent rival set")
                totals["panels"] += 1
                if len(left) < 2:
                    continue
                totals["ambiguous"] += 1
                alternatives = [apply_rule(r, x) for r in left]
                memory = apply_rule(action[1], x)
                splits = [len({w >> t & 1 for w in alternatives}) == 2 for t in range(16)]
                require(splits[action[10]], "No split at the proposed balanced site")
                totals["uniform_unanimous"] += int(not splits[q])
                if not splits[j]:
                    totals["challenge_unanimous"] += 1
                    require(answer != (memory >> j & 1) and
                            all(answer == w >> j & 1 for w in alternatives), "Not a full contradiction")
                    totals["below80_unanimous"] += int(action[4] != truth)
                totals["below80"] += int(action[4] != truth)
        stats[world] = dict(totals)
    sources = source_hashes(HERE, ("results.json", "actions.jsonl", "observations.jsonl",
                                  "unanimity.py", "../rule_recall/slot.py"))
    seal(HERE / "unanimity.json", encode(dict(status="exploratory", hashes=sources, counts=stats)), write)
    print("Per world on observed challenge histories", stats)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    census(parser.parse_args().write)
