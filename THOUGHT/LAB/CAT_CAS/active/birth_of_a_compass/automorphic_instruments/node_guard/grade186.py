"""Score the prospective warning test using the archived narrow and wide decisions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B grade186.py grade --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 detect underresolved zero counts before comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from decimal import Decimal as D
from fractions import Fraction as Q

from band186 import check, finish, options, pins, require
from predict186 import METHODS
from check_guard import Enclosure, validate
from score_guard import old

RECORDS = ("forecasts", "matches", "fits", "prefixes", "waves", "labels", "references", "candidates")


def decisions(rows, truth):
    details = []
    for row, target in zip(rows, truth, strict=True):
        n, w = [Q(str(row[m]["raw"][2])) for m in METHODS]
        actual = Q(target["values"][2])
        d = abs(n-w)
        warned = d > Q(1, 100)
        call = "safe" if d <= Q(7, 1000) else "miss" if d > Q(13, 1000) else "uncertain"
        selection = row["warning"]
        require((Q(selection["delta"]), selection["warn"], selection["call"]) == (d, warned, call),
                "Decision is not reproduced")
        missed = abs(n-actual) > Q(1, 100)
        premise = abs(w-actual) <= Q(3, 1000)
        wrong = (call == "safe" and missed) or (call == "miss" and not missed)
        require(not (wrong and premise), "Conditional bound violated")
        details.append(dict(index=target["index"], warned=warned, call=call,
                            missed=missed, premise=premise, wrong=wrong,
                            narrow=float(abs(n-actual)), wide=float(abs(w-actual))))
    missed = sum(v["missed"] for v in details)
    caught = sum(v["warned"] and v["missed"] for v in details)
    extra = sum(v["warned"] and not v["missed"] for v in details)
    return dict(rows=details, misses=missed, caught=caught, extra=extra,
                premise=sum(v["premise"] for v in details),
                safe=sum(v["call"] == "safe" for v in details),
                declared_miss=sum(v["call"] == "miss" for v in details),
                uncertain=sum(v["call"] == "uncertain" for v in details),
                wrong=[v["index"] for v in details if v["wrong"]])


def score_nodes(arm, rows, fourths, decisions, wave, truth, refs, misses):
    values = [r[arm] for r in rows]
    count, total = 0, 0
    for f, z in zip(values, fourths, strict=True):
        require(f["triple"]["resolved"] == z[arm]["resolved"][:3], "Triple changed")
        brackets = validate(Enclosure(f["b"]), f["screen"], z[arm], True)
        count += len(brackets)
        total += f["screen"]["samples"]
    metrics, _ = old.grade_nodes([r["triple"]["roots"] for r in values], decisions[arm],
                                [z[arm]["roots"] for z in fourths], wave, truth, refs, misses)
    return dict(zeros=count, cells=total, **metrics)


def run(write):
    src = pins("grade186.py", "check_guard.py", "score_guard.py", "predict186.py",
               "../hidden_47/score.py", "../hidden_41/audit41.py", "../hidden_41/nodes41.py",
               "../hardening/strict_match.py", *(n+".json" for n in RECORDS))
    fourth, matches, fits, inputs, wave, labs, refs, candidates = [check(n+".json") for n in RECORDS]
    labels, waves, forms, rows = labs["forms"], wave["forms"], candidates["forms"], fits["rows"]
    zeros, health = old.gates(forms, refs["forms"], waves, labels)
    truth = old.align(forms, labels, inputs["packets"])
    n = len(truth)
    require(n == len(rows) == len(fourth["rows"]) and n >= 10 and
            all(r["narrow"]["receipt"]["before"] == r["narrow"]["receipt"]["after"] for r in rows),
            "Population or tape")
    flags = [t["index"] for t, r in zip(truth, rows, strict=True)
             if max(r["narrow"]["train"], r["narrow"]["held"]) > 1e-6]
    weight, radius = {}, {}
    for arm in (*METHODS, "density"):
        weight[arm] = old.fields(truth, [r[arm]["raw"] for r in rows], ("x41", "x43", "x47"))
        radius[arm] = old.stats([abs(D(str(r[arm]["r"]))-t["r"]) for r, t in zip(rows, truth, strict=True)])
    report = decisions(rows, truth)
    metrics = {m: score_nodes(m, rows, fourth["rows"], matches["matches"], waves, truth, zeros,
                              weight[m]["missed"]) for m in METHODS}
    positive, negative = report["misses"], n-report["misses"]
    tests = dict(wide_weights=20*weight["wide"]["joint"] >= 19*n,
                 improves=all(weight["wide"]["errors"]["x47"]["mean"] <
                              weight[k]["errors"]["x47"]["mean"] for k in ("narrow", "density")),
                 stress=positive > 0, caught=5*report["caught"] >= 4*positive if positive else None,
                 extra=10*report["extra"] <= negative if negative else None,
                 premise=20*report["premise"] >= 19*n,
                 decisive=not report["wrong"] and 2*report["uncertain"] <= n,
                 closed=all(s["wide"]["screen"]["unresolved"] == 0 for s in rows),
                 identity=metrics["wide"]["both_03"] == n, fourth=20*metrics["wide"]["fourth_001"] >= 19*n)
    print("n", n, "health", health, "flags", flags)
    print("tests", tests)
    for m in weight:
        print(m, weight[m]["joint"], weight[m]["errors"]["x47"]["mean"],
              weight[m]["errors"]["x47"]["maximum"], metrics.get(m, {}).get("both_001"))
    print({k: v for k, v in report.items() if k != "rows"})
    finish("results.json", src, write, n=n, flags=flags, checks=health, weights=weight, nodes=metrics,
           radius=radius, warnings=report, criteria=tests, passed=not health["faults"] and all(tests.values()))


if __name__ == "__main__":
    args = options(__doc__, ("grade",))
    run(args.write)
