"""Reconstruct purchases, labels and scores with Decimal and no experiment imports.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B independent.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer selective purchases between arithmetic and wave observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical experiment in a supplied modular model
OFF-FRAME: resolves individual Maass states and predicts a withheld node
"""
from decimal import Decimal as D
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOL = D(".03")
INF = D("Infinity")
NUM = 109


def require(condition, why):
    if not condition:
        raise ValueError(why)


def read(name):
    packet = json.loads((HERE/(name+".json")).read_text(), parse_float=D)
    for path, signature in packet["sources"].items():
        require(sha256((HERE/path).read_bytes()).hexdigest() == signature, path)
    return packet


def distance(left, right):
    if not (len(left) == len(right) == 3 and 0 < left[0] < left[1] < left[2]
            and 0 < right[0] < right[1] < right[2]):
        return INF
    return max(abs(x-y) for x, y in zip(left, right, strict=True))


def grade():
    streams = read("streams")
    true_rows = read("reference_inputs")["forms"]
    lookup = {tuple(z["coefficients"][p-1] for p in streams["primes"]): z for z in true_rows}
    labels = [lookup[tuple(x)]["index"] for x in streams["streams"]]
    waves = read("waves")["forms"]
    references = {r["index"]: list(map(D, r["searches"][-1]["zeros"]))
                  for r in read("references")["forms"]}
    require(len(set(labels)) == len(waves) == NUM and set(labels) == references.keys()
            == {r["index"] for r in waves}, "Cohort")
    require(max(distance(r["first_three"], references[r["index"]][:3])
                for r in waves) < D(".001"), "Wave error")
    first = read("ten")["rows"]
    extra = read("extra")["rows"]
    complete = read("completion")["rows"]
    bank = [dict(**s, **t, imputed=c) for s, t, c in zip(first, extra, complete, strict=True)]
    predictions = read("predictions")["rows"]
    sealed = read("decisions")["policies"]
    results = read("results")
    costs = [{n: [distance(w["first_three"], row["eight"]) for w in waves]
              for n, row in stream.items()} for stream in bank]

    def pairing(keys):
        by_wave, by_stream = {}, {}
        for j, name in enumerate(keys):
            for i, dis in enumerate(costs[j][name]):
                if dis <= TOL:
                    by_wave.setdefault(i, []).append((dis, j))
                    by_stream.setdefault(j, []).append((dis, i))

        def winners(groups):
            out = {}
            for point, values in groups.items():
                values.sort()
                if len(values) == 1 or values[0][0] < values[1][0]:
                    out[point] = values[0][1]
            return out

        a, b = winners(by_wave), winners(by_stream)
        return {j: i for j, i in b.items() if a.get(i) == j}

    def valid(row):
        fit = row["fits"][-1]
        return max(fit["training"], fit["held_out"]) <= D("1e-6")

    def delta(row):
        return distance(row["six"], row["eight"])

    base = pairing(["10"]*NUM)
    rank = sorted(range(NUM), key=lambda j: (j in base, -min(costs[j]["10"]), j))
    steps = {"10": "11", "11": "13", "13": "16"}
    for arm, record in sealed.items():
        keys = ["10"]*NUM
        blocked = set()
        if arm.isdigit():
            keys = [arm]*NUM
        elif arm in ("joint", "match", "warning"):
            for logged in record["rounds"]:
                missing = set(range(NUM))-pairing(keys).keys()
                uncertain = {j for j, k in enumerate(keys) if not valid(bank[j][k])
                             or delta(bank[j][k]) > D(".004")}
                blocked = (missing if arm != "warning" else set()) | (
                    uncertain if arm != "match" else set())
                more = sorted(j for j in blocked if keys[j] in steps)
                require(sorted(missing) == logged["missing"] and more == logged["extra"], arm)
                for j in more:
                    keys[j] = steps[keys[j]]
            require(not more, "Stopped too early")
        elif arm in ("imputed", "repair"):
            keys = ["11" if arm == "repair" and (max(r["training"], r["held_out"]) > D("1e-6")
                    or len(r["eight"]) != 3) else "imputed" for r in complete]
        elif arm in ("public", "adjacent", "separated"):
            def risk(j):
                r = bank[j]["10"]
                return j not in base, not valid(r), delta(r), -rank.index(j)
            if arm == "public":
                selected = rank[:55]
            else:
                candidates = (zip(rank[1:55], rank[55:], strict=True) if arm == "separated"
                              else zip(rank[1::2], rank[2::2], strict=True))
                selected = rank[:1]+[max(p, key=risk) for p in candidates]
            for j in selected:
                keys[j] = "11"
        require(record["budgets"] == keys, "Purchase "+arm)
        mapping = {j: i for j, i in pairing(keys).items() if j not in blocked}
        require(mapping == {j: i for i, j in record["pairs"]}, "Pairing "+arm)
        ok, fourth = set(), set()
        for j, name in enumerate(keys):
            z = predictions[j][name]
            require(z[:3] == bank[j][name]["eight"], "Triple")
            if len(z) == 4 and abs(z[3]-references[labels[j]][3]) <= TOL:
                fourth.add(j)
            if j in mapping and labels[j] == waves[mapping[j]]["index"]:
                ok.add(j)
        price = sum(int(k) if k.isdigit() else 10 for k in keys)
        row = results["summaries"][arm]
        require((len(ok), len(mapping)-len(ok), len(fourth), len(ok & fourth), price) ==
                tuple(row[n] for n in ("correct", "wrong", "fourth_true_id", "end_to_end",
                                       "coefficients")), "Score "+arm)
        print(arm, price, len(ok & fourth), "verified")
    x = [D(s[10]) for s in streams["streams"]]
    y = [v["value"] for v in complete]
    d = [abs(u-v) for u, v in zip(x, y, strict=True)]
    stats = results["inverse"]["arithmetic"]
    require(abs(sum(d)/NUM-stats["mean_absolute"]) < D("1e-14") and
            abs(max(d)-stats["maximum"]) < D("1e-14") and
            sum(x[j]*y[j] > 0 for j in range(NUM)) == stats["sign"], "Weight error")
    print("Independent decimal weight errors", sum(d)/NUM, max(d))


if __name__ == "__main__":
    grade()
