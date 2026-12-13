"""Grade the two estimates of 67 separately from the diagnosis based on known weights.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score67.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from math import fsum, sqrt

from band204 import check, finish, options, pins, require
from grid204 import SIDES
from predict67 import SRC, NINE

SOURCE = ("score67.py", "grid67.py", "grade204.py", "weights204.py", *SRC, "geometry.json",
          "grids.json", "forecast67.json", "reference67.json")
RULES = ("fixed", "worst")


def crossover(fixed, chosen):
    # Keep the operator fixed. Compare v_common + multiplier^2 * v_floor at 61.
    base = {k: fsum(v for j, v in z.items() if j != "floor")
            for k, z in zip(RULES, (fixed, chosen), strict=True)}
    d = base["worst"]-base["fixed"]
    slope = fixed["floor"]-chosen["floor"]
    cut = sqrt(d/slope) if slope and d/slope >= 0 else None
    return dict(common=base, slope=slope, difference=d, equal=cut,
                fixed_at_zero=d > 0, fixed_at_one=d > slope)


def grade(q, obs, grid, ref):
    z = q["original"]
    fixed, chosen = (z[k] for k in RULES)
    diff, joint = q["difference"], q["joint"]["raw"]
    values = dict(fixed=fixed["fit"]["raw"][6:8], worst=chosen["fit"]["raw"][6:8],
                  corrected=diff["corrected"], joint=joint[6:8])
    output = {}
    for s in SIDES:
        targets = [grid[s]["primes"][k] for k in ("59", "61")]
        errors = {k: [x-y for x, y in zip(v, targets, strict=True)] if v is not None else None
                  for k, v in values.items()}
        require(all(errors[k] == obs[s]["eight"][k] for k in RULES), "Changed forecast")
        residual = {k: errors[k][1]-z[k]["response"][1]*ref[s] for k in RULES}
        output[s] = dict(errors=errors, oracle_residual61=residual, joint=joint[-1]-ref[s],
                         contrast=None if diff["contrast"] is None else diff["contrast"]-ref[s])
    changed = fixed["fit"]["pair"] != chosen["fit"]["pair"]
    return dict(index=obs["index"], packet=q["packet"], diagnostic=q["diagnostic"], changed=changed,
                gap=abs(ref["first"]-ref["second"]),
                cross=crossover(fixed["variance"], chosen["variance"]), **output)


def stat(values):
    clean = [v for v in values if v is not None]
    return dict(n=len(clean), invalid=len(values)-len(clean), passed=sum(abs(x) <= .10 for x in clean),
                tight=sum(abs(x) <= .001 for x in clean), maximum=max(map(abs, clean), default=None),
                mse=fsum(x*x for x in clean)/len(clean) if clean else None)


def summarize(rows, s):
    sample = [q[s] for q in rows]
    score = {k: stat([v[k] for v in sample]) for k in ("contrast", "joint")}
    score["weights"] = {
        k: {p: stat([v["errors"][k][i] if v["errors"][k] is not None else None for v in sample])
            for i, p in enumerate(("59", "61"))}
        for k in (*RULES, "corrected", "joint")}
    return score


def run(write):
    source = pins(*SOURCE)
    bank = check("forecast67.json")
    require(tuple(bank["targets"]) == NINE, "Targets")
    forecasts = bank["rows"]
    ref = check("reference67.json")
    grids = check("grids.json")
    geometry = check("geometry.json")
    obs = list(geometry["rows"])
    require(not geometry["faults"] and grids["grids"] == ref["grids"] and
            sorted(q["packet"] for q in forecasts) == list(range(len(obs))) and
            len(ref["rows"]) == len(grids["rows"]) == len(obs), "Reference coverage")
    g = {t["index"]: t for t in grids["rows"]}
    h = {t["index"]: t for t in ref["rows"]}
    supplement = {q["index"]: q for q in geometry["replacements"]}
    rows = []
    for q in forecasts:
        i = q["packet"]
        idx = obs[i]["index"]
        require((idx in supplement) == q["diagnostic"] == (not obs[i]["second"]), "Cohort")
        rows.append(grade(q, supplement.get(idx, obs[i]), g[idx], h[idx]))
    primary = [t for t in rows if not t["diagnostic"]]
    changed = [t for t in primary if t["changed"]]
    require(len(primary) == 30 and len(changed) == 14, "Panel drift")
    parts = {}
    for k in RULES:
        group = [q["original"][k]["variance"] for q, t in zip(forecasts, rows, strict=True)
                 if t["changed"] and not t["diagnostic"]]
        sums = {j: fsum(t[j] for t in group) for j in group[0]}
        parts[k] = {j: v/fsum(sums.values()) for j, v in sums.items()}
    switched = [q["index"] for q in changed if q["cross"]["fixed_at_zero"] and not q["cross"]["fixed_at_one"]]
    summary, oracle = {}, {}
    faults = [q["index"] for q in rows if q["gap"] > 1e-6]
    tests = dict(reference=not faults, floor=parts["fixed"]["floor"] > .5, reversed=len(switched) >= 10)
    for s in SIDES:
        oracle[s] = {k: 1-fsum(q[s]["oracle_residual61"][k]**2 for q in changed)/
                     fsum(q[s]["errors"][k][1]**2 for q in changed) for k in RULES}
        v = summarize(primary, s)
        summary[s] = dict(primary=v, supplement=summarize([q for q in rows if q["diagnostic"]], s))
        tests[s] = dict(oracle=min(oracle[s].values()) >= .90, contrast=v["contrast"]["passed"] >= 24,
                        joint=v["joint"]["passed"] >= 24, beats=not v["contrast"]["invalid"] and
                        v["joint"]["mse"] < v["contrast"]["mse"])
        print(s, v["contrast"], v["joint"])
    print("Oracle removal", oracle, "tests", tests)
    finish("score67.json", source, write, tests=tests, rows=rows, summary=summary, oracle=oracle, parts=parts,
           switched=switched, faults=faults, scope="Known states. Additional forecasts vs two values at 67.")


if __name__ == "__main__":
    run(options(__doc__).write)
