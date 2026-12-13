"""Reconstruct the learned edits from two weights and verify the diagram without PyTorch.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B study.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learn a reversible change of representation and Q34 transfer that rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite panels with binary phase responses, software only
"""
from collections import Counter
from itertools import combinations
from pathlib import Path
import json

BASE = Path(__file__).resolve().parent


def read(name):
    return json.loads((BASE/name).read_text())


def measure(rows, step):
    t, *source = step
    out = [r ^ ((sum((r >> j) & 1 for j in source) % 2) << t) for r in rows]
    on = sum((y & ~x).bit_count() for x, y in zip(rows, out))
    off = sum((x & ~y).bit_count() for x, y in zip(rows, out))
    return on, off, out


def audit():
    weights = read("relative_fit.json")["decorrelated"]["table"]
    zero, on_cost, blank, off_credit = [round(10**9*w) for w in weights]
    assert zero == blank == 0 and on_cost < 0 < off_credit
    print("Minimum fraction switched off, strictly above", -on_cost/(off_credit-on_cost))
    details = read("switch_proposals.json")
    bank = read("switched.holo")["geometry"]["coordinates"]
    histogram = Counter()
    later = 0
    shown = False
    for c, plan, item in zip(details["cases"], details["plans"], bank, strict=True):
        if c["sealed"]:
            continue
        log = plan["learned"]
        obs = item["observations"]["survey"]
        rows = list(obs["response"])
        moves = [(t, *a) for t in range(obs["lines"]) for n in (1, 2)
                 for a in combinations([j for j in range(obs["lines"]) if j != t], n)]
        seen = {tuple(rows)}
        path, changes = [], []
        if log["invoked"]:
            for _ in range(16):
                high, best = 0, None
                for move in moves:
                    on, off, out = measure(rows, move)
                    value = off_credit*off+on_cost*on
                    if value > high:
                        high, best = value, (list(move), off-on, out)
                if best is None or tuple(best[2]) in seen:
                    break
                selected, improvement, rows = best
                seen.add(tuple(rows))
                path.append(selected)
                changes.append(improvement)
        assert path == log["trace"]
        histogram.update(changes)
        later += any(x == 0 and any(y > 0 for y in changes[j+1:]) for j, x in enumerate(changes))
        if c["kind"] == "mixed" and c["seed"] == 10120000:
            assert obs["response"] == [63, 58, 60, 15, 27, 54, 6, 36, 23]
            assert rows == [17, 4, 6, 50, 1, 33, 2, 16, 36]
            for bits in [obs["response"], rows]:
                assert bits[1] ^ bits[2] ^ bits[6] == bits[7] ^ bits[0] ^ bits[4] == 0
            assert item["relation"]["instruments"] == [[1, 2, 6], [7, 0, 4]]
            print("Diagram", path, obs["response"], rows)
            shown = True
    assert shown and histogram.total() == 777 and histogram[0] == 149 and min(histogram) == 0
    print("Actions", histogram.total(), "neutral", histogram[0], "later decrease on", later, "panels")


if __name__ == "__main__":
    audit()
