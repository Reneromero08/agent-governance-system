"""Score placement, shared perturbations, costs and the additional unmeasured weights.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B geometry200.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from math import fsum, sqrt
from statistics import median

from band200 import COUNT, CEILING, P, TARGETS, WIDTH, check, finish, options, pins, require
from choose188 import loan
from guard200 import ARMS, LINKS, hecke
from mixture200 import hidden, plan, value
from score198 import align, stats
from sites198 import SPACINGS

SRC = ("geometry200.py", *LINKS, "catalogue.json", "anchors.json", "choices.json",
       "predictions.json", "eleven.json", "hull.json")
LIMITS = dict(r=.0001, w=.01)


def summary(xs):
    return dict(n=len(xs), median=median(map(abs, xs)), maximum=max(map(abs, xs)),
                mse=fsum(t*t for t in xs)/len(xs))


def sweep(t):
    v = t["fit"]["cost"]
    full = 9*(16*WIDTH+1)
    require(v["initial"] == sum(9*(4*j+481) for j in range(32, 4*CEILING+1)) and
            v["calls"] > COUNT and v["full_width"] == full*v["calls"] and v["minimum_norm"] > 0 and
            v["initial"] < v["total"] <= v["full_width"], "Search accounting")
    return v["total"]


def bill(hs, fits, searches, derivatives):
    evaluations = sum(fits[str(h)]["evaluations"] for h in hs)
    require(all(fits[str(h)]["columns"] == 2 for h in hs), "Local projection")
    size = 9*(16*WIDTH+1)
    return dict(sweeps=len(searches), global_products=sum(map(sweep, searches)),
                fits=len(hs), evaluations=evaluations, local_products=2*size*evaluations,
                response_products=derivatives*8*16*size, derivative_designs=derivatives)


def add(bills):
    return {k: sum(t[k] for t in bills) for k in bills[0]}


def policy_cost(arm, pick, details, cert):
    if arm == "guard" and "retry" in pick:
        first = bill({20}, details["fits"], [pick], 1)
        alt = pick["retry"]
        if alt["valid"] and alt["admissible"]:
            second = policy_cost("adaptive", alt, details["retry"], None)
        else:
            second = bill({20}, {"20": alt["fit"]["wide"]}, [alt], 1)
        return add([first, second])
    if arm == "guard":
        arm = "adaptive"
    derivatives = int(arm not in ("anchor", "fixed", "sweep"))
    if arm == "sweep":
        hs = set(SPACINGS)
        derivatives = 1
    elif arm == "hull":
        hs = {int(j) for v in (cert or {}).values() for j in v["weights"]}
    else:
        hs = {h for t in pick["choices"].get(arm, {}).values() for h in t["steps"]}
    if derivatives:
        hs.add(20)
    return bill(hs, details["fits"], [pick], derivatives)


def evaluate(pick, details, form, x):
    """Compare predicted signed perturbations using actual errors only here."""
    require(pick["valid"] and plan(pick["records"]) == pick["choices"], "Undefined choice")
    fits = {int(k): v for k, v in details["fits"].items()}
    truth = form["second"]
    disturbance = [(truth[p-1]-u)*sqrt(3)/5e-7 for p, u in zip(P[:11], x, strict=True)]
    disturbance += [truth[p-1] for p in (41, 43, 47)]
    z = {}
    for key, field, true, other in (("r", "r", form["second_r"], form["r"]),
                                     ("w", "inferred", truth[36], form["first"][36])):
        actual = {h: fit[field] for h, fit in fits.items()}
        approx = {r["step"]: fsum(v*d for v, d in zip(r["directions"][key], disturbance, strict=True))
                  for r in pick["records"]}
        z[key] = {k: dict(estimate=value(choice[key], actual), error=value(choice[key], actual)-true,
                          first=value(choice[key], actual)-other, linear=value(choice[key], approx),
                          variance=choice[key]["risk2"]) for k, choice in pick["choices"].items()}
    require(hidden(pick["records"], {k: v["inferred"] for k, v in fits.items()}) == details["extra"],
            "Extra estimate drift")
    return z


def additional(f, extra):
    items = [extra["single"], *(extra["both"] or [None, None])]
    out = {}
    for key, p, y in zip(("single", "paired41", "paired43"), (41, 41, 43), items, strict=True):
        out[key] = None if y is None else dict(estimate=y, error=y-f["second"][p-1],
                    first=y-f["first"][p-1], sign=(y >= 0) == (f["second"][p-1] >= 0))
    return out


def extras(rows, field):
    group = [t[field] for t in rows]
    out = {}
    for k, limit in (("single", .05), ("paired41", .1), ("paired43", .1)):
        vals = [v[k] for v in group if v[k] is not None]
        out[k] = dict(**summary([x["error"] for x in vals]), signs=sum(x["sign"] for x in vals),
                      passed=sum(abs(x["error"]) <= limit for x in vals),
                      grid1=sum(abs(x["first"]) <= limit for x in vals))
    out["joint"] = [s["index"] for s in rows if all(s[field][k] is not None and
                    abs(s[field][k]["error"]) <= .1 for k in ("paired41", "paired43"))]
    out["paired_wins"] = sum(abs(v["paired41"]["error"]) < abs(v["single"]["error"])
                             for v in group if v["paired41"] and v["single"])
    return out


def comparison(usable, target, left, right):
    pairs = [(abs(c[target][left]["error"]), abs(c[target][right]["error"])) for c in usable]
    return dict(wins=sum(x < y for x,y in pairs), losses=sum(x > y for x,y in pairs),
                ties=sum(x == y for x,y in pairs))


def audit(rows, key, policy):
    vectors = [g[key][policy] for g in rows]
    score = summary([v["error"] for v in vectors])
    residual = summary([v["error"]-v["linear"] for v in vectors])
    return dict(**score, residual=residual, variance=median(t["variance"] for t in vectors),
                signs=sum(v["error"]*v["linear"] > 0 for v in vectors),
                passed=sum(abs(v["error"]) <= LIMITS[key] for v in vectors),
                grid1=sum(abs(v["first"]) <= LIMITS[key] for v in vectors))


def run(write):
    src = pins(*SRC)
    decisions, bank = check("choices.json"), check("predictions.json")
    anchors, hull = check("anchors.json"), check("hull.json")["rows"]
    packets = check("eleven.json")["packets"]
    forms = align(check("catalogue.json")["forms"], packets, 11)
    rows, common, bills = [], [], []
    for i, (pick, details, f, packet, a, cert) in enumerate(zip(
            decisions["rows"], bank["details"], forms, packets, anchors["rows"], hull, strict=True)):
        x, receipt = loan([u/1e6 for u in packet])
        require(pick["fit"] == a["fit"] and pick["fit"]["receipt"] == receipt and
                pick["valid"] == (i not in anchors["deficient"]) and
                pick["admissible"] == hecke(pick["fit"]["wide"]["inferred"]) and
                (i in decisions["triggered"]) == ("retry" in pick) == (not (pick["valid"] and
                pick["admissible"])), "Anchor audit")
        require(details["fits"]["20"] == a["fit"]["wide"] and
                sorted(map(int, details["fits"])) == list(SPACINGS), "Fit coverage")
        costs = {k: policy_cost(k, pick, details, cert) for k in (*ARMS, "hull", "sweep")}
        bills.append(costs)
        available = {}
        for k in ARMS:
            entry = bank["rows"][k][i]
            require(entry["fit"]["receipt"] == receipt, "Receipt drift")
            arm, key, local = pick, k, details
            if k == "guard":
                arm, key, local = pick.get("retry", pick), "adaptive", details.get("retry", details)
            expected = key in arm["choices"] and (k != "guard" or arm["admissible"])
            require(entry["abstained"] != expected, "Changed abstention")
            if expected:
                values = {}
                for target, label, ref, second in (("r","r",f["r"],f["second_r"]),
                                                    ("w","inferred",f["first"][36],f["second"][36])):
                    chosen = arm["choices"][key][target]
                    estimate = value(chosen, {int(h): y[label] for h,y in local["fits"].items()})
                    require(estimate == entry["fit"]["wide"][label], "Reported fit mismatch")
                    values[target] = dict(error=estimate-second, first=estimate-ref)
                available[k] = values
        primary = evaluate(pick, details, f, x) if pick["valid"] else None
        if primary:
            common.append(primary)
        new = evaluate(pick["retry"], details["retry"], f, x) if "retry" in details else None
        rows.append(dict(index=f["index"], packet=i, available=available, costs=costs, common=primary,
                         retry=new, edges=[h for h,v in details["fits"].items() if v["edge"]],
                         retry_edges=[h for h,v in details.get("retry",{}).get("fits",{}).items() if v["edge"]],
                         extra=additional(f, details["extra"]),
                         guard_extra=additional(f, details.get("retry", details)["extra"])))
    summary_all = {}
    for k in ARMS:
        entries = [t["available"][k] for t in rows if k in t["available"]]
        per_target = {}
        for a in TARGETS:
            xs = [v[a]["error"] for v in entries]
            per_target[a] = dict(**summary(xs), passed=sum(abs(u) <= LIMITS[a] for u in xs),
                                 grid1=sum(abs(v[a]["first"]) <= LIMITS[a] for v in entries))
        summary_all[k] = per_target
    counted = {k: add([r[k] for r in bills]) for k in bills[0]}
    picked = [t["choices"]["adaptive"] for t in decisions["rows"] if t["valid"]]
    different = sum(t["r"]["steps"] != t["w"]["steps"] for t in picked)
    hist = {k: dict(Counter(str(v[k]["steps"][0]) for v in picked)) for k in TARGETS}
    extra, guard = extras(rows, "extra"), extras(rows, "guard_extra")
    results, paired = {}, {}
    tests = dict(different=2*different >= len(rows), one=10*extra["single"]["passed"] >= 9*len(rows),
                 two=2*len(extra["joint"]) >= len(rows))
    for key in TARGETS:
        cols = {k: audit(common, key, k) for k in ARMS if k != "guard"}
        results[key] = cols
        paired[key] = {a+"_"+b: comparison(common, key, a, b) for a,b in
                       (("adaptive","anchor"), ("adaptive","fixed"), ("pair","adaptive"),
                        ("pair","independent"))}
        tests["adaptive_vs_anchor_"+key] = cols["adaptive"]["median"] < cols["anchor"]["median"]
        tests["adaptive_vs_fixed_"+key] = (cols["adaptive"]["median"] < cols["fixed"]["median"]) == (key == "r")
        tests["pair_vs_adaptive_"+key] = cols["pair"]["median"] < cols["adaptive"]["median"]
        tests["pair_vs_independent_"+key] = cols["pair"]["mse"] < cols["independent"]["mse"]
    print("Common", len(common), "different", different, hist, tests, flush=True)
    finish("geometry.json", src, write, rows=rows, total=len(rows), common=len(common),
           histograms=hist, different=different, comparisons=paired, precision=results, costs=counted,
           available=summary_all, extra=extra, guard_extra=guard, tests=tests,
           scope="Continuous precision comparisons on common outputs only. All pass counts use the full panel.")


if __name__ == "__main__":
    run(options(__doc__).write)
