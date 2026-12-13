"""Audit the prospective transfer including every comparison and abstention.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score194.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from decimal import Decimal as D
from fractions import Fraction as Q

from band194 import ARMS, CEILING, LOW, WIDTH, P, TARGETS, check, finish, options, pins, require
from digitbase import micro
from forecast194 import COUNT, LINKS, messages
from compare190 import RULES
from exchange188 import align
from audit192 import wave_score, violations
from grade188 import old
from counts192 import audit
from loss188 import dec, describe
from strict_match import signature_ok


SOURCES = (*LINKS, "score194.py", "compare190.py", "catalogue194.py", "reference194.py",
           "exchange188.py", "counts192.py", "grade188.py", "loss188.py", "audit192.py",
           "forecast190.py", "../hidden_47/score.py", "../hidden_47/nodes47.py",
           "../hidden_41/audit41.py", "../node_guard/check_guard.py", "../node_guard/score_guard.py")
DATA = ("survey", "catalogue", "public", "predictions", "waves", "matches", "fourths", "direct")


def coverage(catalogue, public, direct, waves):
    forms = catalogue["forms"]
    n = len(forms)
    for group in (forms, direct["forms"], waves):
        require(sorted(t["index"] for t in group) == list(range(1, n+1)), "Identity coverage")
    require(direct["last_term"] == 47 and tuple(public["primes"]) == P, "Input order")
    disagreements, faults, mesh, wave, refs = [], [], [], [], {}
    for f in forms:
        require(LOW <= f["r"] < CEILING and LOW <= f["second_r"] < CEILING and
                max(abs(f["r"]-f["second_r"]), f["first_residual"], f["second_residual"]) <= 1e-6
                and max(f["hecke"], f["coefficient_gap"]) <= 1e-5, "Admission criteria")
        for p in P:
            if micro(f["first"][p-1]) != micro(f["second"][p-1]):
                disagreements.append([f["index"], p])
    for t in direct["forms"]:
        i = t["index"]
        require(tuple(tuple(j["rule"]) for j in t["searches"]) == RULES, "Unexpected quadrature")
        a, b = [list(map(D, w["zeros"])) for w in t["searches"]]
        if not all(signature_ok(x, 4) for x in (a, b)):
            faults.append([i, "incomplete quadrature"])
            continue
        refs[i] = b
        mesh.append(max(abs(x-y) for x, y in zip(a, b, strict=True)))
        if mesh[-1] > D(".000001"):
            faults.append([i, "mesh"])
    for t in waves:
        i, z, loan = t["index"], t["first_three"], t["receipt"]
        require(loan["before"] == loan["after"] and loan["changed"] > 0, "Wave restoration")
        if not signature_ok(z, 3):
            faults.append([i, "incomplete triple"])
        elif i in refs:
            wave.append(max(abs(dec(x)-y) for x, y in zip(z, refs[i][:3], strict=True)))
            if wave[-1] >= D(".001"):
                faults.append([i, "wave"])
    return refs, dict(faults=faults, mesh=float(max(mesh, default=D(0))),
                      wave=float(max(wave, default=D(0))), different_cells=disagreements,
                      grid_gap=max(t["coefficient_gap"] for t in forms),
                      parameter_gap=max(abs(t["r"]-t["second_r"]) for t in forms))


def direct_bin(x):
    z = dec(x)*D(41).sqrt()/7+6
    return min(11, int(z)) if 0 <= z <= 12 else None


def readings(form, row):
    fit, w = row["fit"], row["fit"]["wide"]
    flags = dict(edge=abs(dec(fit["global_r"])-dec(w["r"])) >= D(".00999999"),
                 H=violations(fit), D=dec(w["defect"]) > D(".000001"),
                 margin=violations(fit, Q(1,100)))
    require(flags == row["warnings"], "Changed flags")
    y = w["raw"][0]
    m = row["message"]
    a, b = [direct_bin(form[s][40]) for s in ("first", "second")]
    require(None not in (a, b) and m == messages(y) and m["predicted"] == direct_bin(y),
            "Sensor mismatch")
    diffs = [dec(x)-dec(form["second"][p-1]) for p, x in zip(TARGETS, w["raw"], strict=True)]
    f = {k: bool(v) for k, v in flags.items()}
    f.update(H_or_edge=f["H"] or f["edge"], H_or_D=f["H"] or f["D"],
             margin_or_edge=f["margin"] or f["edge"])
    return dict(index=form["index"], delta_r=float(dec(w["r"])-dec(form["second_r"])),
                errors=[float(d) for d in diffs], failed=max(map(abs, diffs)) > D(".01"),
                warnings=f, sensor=dict(**m, first=a, second=b))


def warnings_and_symbols(details):
    ids = {v["index"] for v in details}
    failed = {v["index"] for v in details if v["failed"]}
    diagnostics = {}
    for k in details[0]["warnings"]:
        flags = {v["index"] for v in details if v["warnings"][k]}
        diagnostics[k] = dict(hit=sorted(failed & flags), miss=sorted(failed-flags),
                              extra=sorted(flags-failed), quiet=len(ids-(failed | flags)))
    rows = [v["sensor"] for v in details]
    results = {k: dict(correct=sum(m[k] == m["predicted"] for m in rows),
                       covered=sum(m[k] in m["possible"] for m in rows)) for k in ("first", "second")}
    results.update(ambiguous=[v["index"] for v in details if len(v["sensor"]["possible"]) > 1],
                   empty=[v["index"] for v in details if not v["sensor"]["possible"]],
                   disagree=sum(m["first"] != m["second"] for m in rows))
    return diagnostics, results


def work(arm, rows):
    fixed, legacy = 9*(16*WIDTH+1), 9*3073
    expected = dict(moving=COUNT*9*(609+3617)//2, legacy=COUNT*legacy, fixed=COUNT*fixed)
    totals = {k: 0 for k in ("calls", "initial", "total", "full_width")}
    for row in rows:
        c = row["cost"]
        require(c["initial"] == expected[arm] and c["calls"] > COUNT and c["minimum_norm"] > 0,
                "Coarse sweep")
        require(c["full_width"] == c["calls"]*fixed and c["initial"] < c["total"] <= c["full_width"],
                "Full sweep")
        if arm != "moving":
            require(c["total"] == c["calls"]*(fixed if arm == "fixed" else legacy), "Width changed")
        for k in totals:
            totals[k] += c[k]
    return totals


def run(write):
    src = pins(*SOURCES, *(k+".json" for k in DATA))
    survey, cat, public, predictions, waves, matches, fourths, direct = [check(k+".json") for k in DATA]
    forms = align(cat["forms"], public["packets"])
    n = len(forms)
    bank = waves["forms"]
    refs, health = coverage(cat, public, direct, bank)
    targets = [dict(index=f["index"], values=[dec(f["second"][p-1]) for p in TARGETS]) for f in forms]
    arms = {}
    for arm in ARMS:
        rows, zeros = predictions["rows"][arm], fourths["rows"][arm]
        require(len(rows) == len(zeros) == n, "Missing prediction")
        raw = [r["fit"]["wide"]["raw"] for r in rows]
        weights = old.fields(targets, raw, ("x41", "x43", "x47"))
        tight = describe([dec(x[2])-t["values"][2] for x, t in zip(raw, targets, strict=True)])
        details = [readings(t, r) for t, r in zip(forms, rows, strict=True)]
        require(weights["missed"] == sorted(v["index"] for v in details if v["failed"]), "Lost errors")
        diagnostics, answers = warnings_and_symbols(details)
        cost = work(arm, rows)
        checked = audit(rows, zeros)
        nodes = None
        if len(refs) == n and all(signature_ok(w["first_three"], 3) for w in bank):
            nodes = wave_score(arm, rows, [q["roots"] for q in zeros], matches["matches"][arm],
                               bank, targets, refs, weights["missed"])
        arms[arm] = dict(weights=weights, loss47=tight, warnings=diagnostics, sensor=answers,
                         nodes=nodes, audit=checked, cost=cost, details=details)
        print(arm, "weights", weights["joint"], "47", tight, "sensor", answers,
              "H or edge", diagnostics["H_or_edge"], "nodes", nodes, flush=True)
    fixed, moving = arms["fixed"]["cost"], arms["moving"]["cost"]
    savings = dict(initial=1-moving["initial"]/fixed["initial"],
                   paired=1-moving["total"]/moving["full_width"],
                   actual=1-moving["total"]/fixed["total"])
    warning = arms["legacy"]["warnings"]["H_or_edge"]
    primary = arms["moving"]
    tests = {arm: bool(arms[arm]["nodes"] and arms[arm]["nodes"]["end_to_end"] == n)
             for arm in ("moving", "fixed")}
    tests.update(catalogue=n >= 10 and survey["covered"], reference=not health["faults"],
                 tight=primary["loss47"]["passed"] == n,
                 sensor=all(primary["sensor"][k]["correct"] == n for k in ("first", "second")),
                 initial=5*moving["initial"] <= 3*fixed["initial"],
                 paired=20*moving["total"] <= 13*moving["full_width"],
                 actual=20*moving["total"] <= 13*fixed["total"],
                 sensitivity=(not warning["miss"] if warning["hit"] or warning["miss"] else None),
                 no_false_alarm=not warning["extra"])
    print("Health", health, "savings", savings, "tests", tests)
    finish("results.json", src, write, n=n, checks=health, arms=arms, savings=savings, tests=tests,
           passed=all(tests.values()), scope="Finite panel and independent numerical reference.")


if __name__ == "__main__":
    run(options(__doc__).write)
