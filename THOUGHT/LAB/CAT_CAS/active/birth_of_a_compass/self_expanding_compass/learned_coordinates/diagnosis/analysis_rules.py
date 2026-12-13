"""Compare forecasts to paired rank changes and distinguish all prespecified tests.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict which coordinate changes help the reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite binary response panels, software only
"""
from fractions import Fraction

from shared import check
from panels import LOOPS
from evaluation import totals
from trial import comparison, work

RULES = ("probe", "passive", "rank", "alarm", "old", "never", "always", "sham")


def arm(row, rule):
    if rule == "sham":
        return "sham"
    calls = row["decisions"]
    return "learned" if calls[rule] == calls["probe"] else "other"


def compare(ids, forecasts, plans, outcomes, receipt, limits):
    arms = {}
    for policy in RULES:
        selection = [(i, arm(forecasts[i], policy)) for i in ids]
        rows = [outcomes[m][i] for i, m in selection]
        logs = [plans[i][m] for i, m in selection]
        tape = [receipt["tape"][m][i] for i, m in selection]
        check(all(log["invoked"] == (policy == "sham" or forecasts[i]["decisions"][policy])
                  for i, log in zip(ids, logs, strict=True)), "Selected wrong arm")
        arms[policy] = dict(outcome=totals(rows), cost=work(logs, tape, rows),
                            calls=sum(log["invoked"] for log in logs),
                            split=[r["full"] for r in rows])
    comparisons = {k: comparison(arms["probe"]["split"], a["split"]) for k, a in arms.items()}
    return dict(ids=ids, bounded=sum(limits[i]["bounded"] for i in ids), arms=arms,
                probe_vs=comparisons)


def paired(kind, pairs, rows, plans, outcomes, receipt, limits):
    matched = [(p[kind], p["long"]) for p in pairs.values()
               if rows[p[kind]]["x"]["rank"] == rows[p["long"]]["x"]["rank"] == 0]
    n = len(matched)
    if n == 0:
        return dict(n=0, direction_pass=False, diagnostic_pass=False)
    for i, j in matched:
        check(rows[i]["x"]["capacity"] == rows[j]["x"]["capacity"] == 1, "Unmatched capacity")
    direction = {p: sum(rows[i]["decisions"][p] and not rows[j]["decisions"][p]
                        for i, j in matched) for p in RULES if p != "sham"}
    errors = {p: Fraction() for p in ("rank", "passive", "probe")}
    gain = [0, 0]
    for pair in matched:
        for k, i in enumerate(pair):
            row = rows[i]
            fixed, edit = (plans[i][arm(row, p)]["combined"] for p in ("never", "always"))
            y = int(edit > fixed)
            gain[k] += y
            for name in errors:
                probability = Fraction(*row["forecasts"][name]["probability"])
                errors[name] += (probability-y)**2
    brier = {p: v/(2*n) for p, v in errors.items()}
    direction_ok = n >= 24 and 4*direction["probe"] >= 3*n
    forecast_ok = brier["probe"] < min(brier["passive"], brier["rank"])
    score = compare([i for i, _ in matched], rows, plans, outcomes, receipt, limits)
    arms = score["arms"]
    versus = {p: comparison(arms["always"]["split"], arms[p]["split"]) for p in ("never", "sham")}
    measured_ok = all(v["gap"] > 0 for v in versus.values())
    return dict(n=n, pairs=matched, directional=direction, direction_pass=direction_ok,
                rank_gains=gain, brier={p: float(b) for p, b in brier.items()},
                exact={p: str(b) for p, b in brier.items()}, forecast_pass=forecast_ok,
                first_member=score, edit_vs=versus, measured_pass=measured_ok,
                diagnostic_pass=direction_ok and forecast_ok and measured_ok)


def analyze(cases, rows, plans, outcomes, receipt, limits):
    groups, pairs, common = {}, {}, {}
    for i, c in enumerate(cases):
        k, seed = c["kind"], c["seed"]
        if k in LOOPS:
            pairs.setdefault(seed, {})[k] = i
            groups.setdefault(k, []).append(i)
            check(limits[i]["unrestricted"] == (0 if k == "twin" else 16) and
                  limits[i]["bounded"] == (0 if k in ("long", "twin") else 16), "Loop bound")
        else:
            check(common.setdefault(seed, limits[i]["unrestricted"]) == limits[i]["unrestricted"],
                  "Changed graph ceiling")
            groups.setdefault("sealed" if c["sealed"] else "open", []).append(i)
            groups.setdefault(k+("_sealed" if c["sealed"] else ""), []).append(i)
    check(len(groups["open"]) == 120 and len(groups["sealed"]) == 40 and len(pairs) == 48,
          "Incomplete presentation groups")
    for p in pairs.values():
        a, t = p["short"], p["twin"]
        check(rows[a] == rows[t] and plans[a] == plans[t], "Detectable twin")
    report = {k: compare(ids, rows, plans, outcomes, receipt, limits) for k, ids in groups.items()}
    tests = {k: paired(k, pairs, rows, plans, outcomes, receipt, limits) for k in ("short", "edge")}
    probe, alarm = (report["open"]["arms"][k] for k in ("probe", "alarm"))
    transfer = probe["calls"] < alarm["calls"] and probe["outcome"]["split"] >= alarm["outcome"]["split"]
    verdict = dict(diagnostic=tests["short"]["diagnostic_pass"], cutoff=tests["edge"]["direction_pass"],
                   transfer=transfer)
    return dict(groups=report, tests=tests, verdict=verdict)
