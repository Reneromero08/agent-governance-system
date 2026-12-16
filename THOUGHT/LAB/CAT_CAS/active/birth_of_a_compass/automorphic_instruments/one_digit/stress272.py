"""Does the four-series routing trick transfer unchanged to 76 numerical fits?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify272.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose angular order and complex sites without wave calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two signed coefficients on the archived odd Picard series
OFF-FRAME: arithmetic design and model-based sign checks only
"""
from flint import ctx
from score272 import panel, measure, classify, P
from grade254 import load
from peel227 import need, save, encoded, mode


def run():
    ctx.prec, ctx.threads = 192, 1
    policy = load("switch272.json")["adaptive"]
    need(policy["first_target"] == 13, "Which question first?")
    initial, pos, neg = (policy[k+"_order"] for k in ("first", "positive", "negative"))
    pair = tuple(s["n"] for s in load("design272.json")["winner"]["sites"])
    rows, matrix, _ = panel()
    library = {k: measure(rows, matrix, k, 4, pair) for k in {initial, pos, neg}}
    def observation(k, i, j):
        data, orient, _ = library[k]
        return data[i]["d"][j], orient[j]
    def read(k, i, j):
        (a, b), orientation = observation(k, i, j)
        need(a*b > 0, "Unresolved nominal routing")
        return orientation*(1 if a > 0 else -1)
    decisions = []
    for i in range(len(rows)):
        y = read(initial, i, 1)
        k = pos if y == 1 else neg
        x = read(k, i, 0)
        decisions.append((x, y, k))

    # Evaluate only after prediction. Both answers can be correct only
    # along the branch required by the true first sign. If the first sign
    # is robust, this is also the actual branch for all allowed errors.
    result = dict(correct=[], wrong=[], open=[], nominal_wrong=[], logs=0)
    for i, (x, y, k) in enumerate(decisions):
        truth = [1 if a > 0 else -1 for a, _ in rows[i]["coefficients"]]
        if [x, y] != truth:
            result["nominal_wrong"].append(i)
        result["logs"] += 3+int(k != initial)
        h = pos if truth[1] == 1 else neg
        a, s = observation(h, i, 0)
        b, t = observation(initial, i, 1)
        if h == initial:
            tag = classify([a, b], [truth[0]*s, truth[1]*t], P)
        else:
            tags = [classify([a], [truth[0]*s], P), classify([b], [truth[1]*t], P)]
            tag = "wrong" if "wrong" in tags else "open" if "open" in tags else "correct"
        result[tag].append(i)
    need(set(result["wrong"]) <= set(result["nominal_wrong"]) and
         set(result["correct"]).isdisjoint(result["nominal_wrong"]), "Budget monotonicity")
    return result


if __name__ == "__main__":
    result = run()
    print(result)
    save("stress272.json", encoded(result), mode())
