"""Evaluate paired predictions, first releases and timing errors under the frozen comparisons.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_ticks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 transfer a decision under uncertain elapsed time
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration after a regularly sampled prefix
"""
from statistics import mean, median

from elapsed import (HOME, LIMIT, N, PINS, RULES, SCHEDULES, STEPS, cases, check, seal,
                     source_hashes, votes)
from filter_ticks import UNIT
from gap_trials import records


def pool(data, schedule, rule):
    logs = [s[schedule][rule] for s in data]
    n = len(logs)
    measures = dict(n=n,
                    bits=round(mean(r["bits"] for r in logs)/STEPS, 8),
                    positive=sum(r["bits"] > 0 for r in logs),
                    modes=sum(r["mode_hits"] for r in logs),
                    mode_brier=round(mean(r["squared"] for r in logs)/(STEPS*UNIT**2), 8),
                    lost=sum(r["true_exit"] <= LIMIT for r in logs),
                    any_wrong=sum(bool(r["wrong"]) for r in logs),
                    empty=sum("empty" in r["releases"] for r in logs))
    if schedule != "independent":
        measures.update(final_count=sum(r["final_hit"] for r in logs),
                        count_error=sum(r["final_error"] for r in logs),
                        count_hits=sum(r["count_hits"] for r in logs))
    if schedule in ("single", "regular") and rule in ("tracking", "open"):
        alerts = [(r["alarm"], d[schedule]["steps"]) for r, d in zip(logs, data)
                  if r["alarm"] is not None]
        measures.update(alarms=len(alerts), false_alarms=sum(not any(s[:t+1]) for t, s in alerts))
        if schedule == "single":
            latencies = [r["aligned"] for r in logs if r["aligned"] is not None]
            delays = [t-s.index(1)+1 for t, s in alerts if any(s[:t+1])]
            measures.update(aligned=len(latencies), still_aligned=sum(
                r["aligned"] is not None and r["final_hit"] for r in logs),
                median_steps=median(latencies) if latencies else None,
                median_detection=median(delays) if delays else None)
    for k in ("move", "forecast", "map"):
        released = [r["releases"][k] for r in logs if k in r["releases"]]
        wrong = sum(k in r["wrong"] for r in logs)
        measures[k] = dict(correct=len(released)-wrong, wrong=wrong,
                           deferred=n-len(released),
                           probes=sum(e[0] for e in released)+LIMIT*(n-len(released)))
    early = [r["releases"]["move"] for r in logs
             if "move" in r["releases"] and "move" not in r["wrong"]
             and r["releases"]["move"][2] > 1]
    measures.update(early=len(early), early_buys=sum(e[1] for e in early))
    return measures


def transitions(data, s, other):
    def right(d):
        return "move" in d["releases"] and "move" not in d["wrong"]
    pairs = [(right(row[s]["tracking"]), right(row[s][other])) for row in data]
    return dict(gain=pairs.count((True, False)), loss=pairs.count((False, True)),
                both=pairs.count((True, True)), neither=pairs.count((False, False)))


def run(write=False):
    data = records()
    check([d["i"] for d in data] == list(range(240)), "Panel")
    disputed = [d for d, (g, _, _) in zip(data, cases()) if
                0 < votes(g["menus"], g["offer"]).bit_count() < N]
    check(len(disputed) == 177, "Disputed transfers")
    sets = {"all": data, "disputed": disputed}
    for key, rows in list(sets.items()):
        for exact in (True, False):
            sets[key+("_exact" if exact else "_imperfect")] = [
                d for d in rows if (d["exact_word"] and d["exact_chart"]) == exact]
    report = {}
    pairs = {}
    for s in SCHEDULES:
        allowed = RULES if s != "independent" else RULES[:-1]
        pairs[s] = {k: transitions(disputed, s, k) for k in allowed if k != "tracking"}
        for key, rows in sets.items():
            report.setdefault(key, {})[s] = {k: pool(rows, s, k) for k in allowed}
        print(s, [(k, round(r["bits"], 4), r["move"]["correct"], r["move"]["wrong"],
                   report["all"][s][k].get("final_count")) for k, r in report["disputed"][s].items()])
    a, b = report["disputed"]["sparse"], report["all"]["sparse"]
    passed = (a["tracking"]["bits"] > 0 and
              all(a["tracking"]["move"]["correct"] > a[k]["move"]["correct"]
                  for k in ("open", "fixed")) and b["tracking"]["final_count"] > b["open"]["final_count"])
    rec = dict(hashes=source_hashes(HOME, [*PINS, "elapsed.py", "filter_ticks.py", "gap_trials.py",
                                           "trials.jsonl", "score_ticks.py"]),
               paired=pairs, results=report, passed=passed)
    seal("scores.json", rec, write)
    return rec
