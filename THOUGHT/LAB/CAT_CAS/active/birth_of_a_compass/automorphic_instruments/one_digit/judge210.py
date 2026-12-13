"""Grade each precommitted decision against both integrals and the entire expanded weight boxes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh judge210.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from band210 import FROZEN, check, committed, finish, options, pins, require
from batch210 import SECONDARY, batch
from choose210 import FIXED, LENGTHS
from game210 import K, SITES, best_sets, mask, read_lower, signature, stability
from gas196 import errors
from menu210 import CUTOFF, matrix, select
from score198 import numbers, align

SRC = ("judge210.py", "game210.py", "menu210.py", "choose210.py", "gas_gap208.py",
       "gas196.py", "score198.py", "batch210.py", "score210.py", "choices.json",
       "menu.json", "direct.json", "gas_gap.json", "extra_results.json", "results.json",
       "checked.json", "feedback.json", "catalogue.json", "eleven.json")


def preparation():
    choices = check("choices.json")
    plans = check("menu.json")
    gap = check("gas_gap.json")
    require(tuple(choices["secondary_packets"]) == tuple(plans["secondary_packets"]) == SECONDARY
            and gap["sites"][1:] == choices["sites"] and list(LENGTHS) == choices["lengths"], "Order")
    with batch():
        import choose210
        require(choose210.collect() == choices["rows"], "Forecast revision")
    raw = [matrix(row) for row in choices["rows"]]
    require(select(raw) == (plans["winners"], plans["personal"]), "Changed menus")
    forms = align(check("catalogue.json")["forms"], check("eleven.json")["packets"], 11)
    truth = {f["index"]: [numbers(s) for s in f["ratios"]] for f in check("direct.json")["forms"]}
    high = check("checked.json")
    extra = check("extra_results.json")
    primary = check("results.json")
    bad = set(high["faults"]+check("feedback.json")["faults"])
    require(primary["tests"]["catalogue"] and extra["tests"]["catalogue"], "Catalogue failed")
    for results in (primary, extra):
        bad.update(v[0] for v in results["legacy"]["checks"]["faults"])
    require(len(forms) == len(truth) == extra["n"] == primary["n"] and not gap["missing"], "Coverage")
    return choices, plans, gap, forms, truth, bad


def measurements():
    choices, plans, gap, forms, truth, bad = preparation()
    tables, rows = [], []
    for i, (choice, form, rec) in enumerate(zip(choices["rows"], forms, gap["rows"], strict=True)):
        idx = form["index"]
        require(idx == rec["index"], "Wrong comparison state")
        for k, p in choice["products"].items():
            require([max(errors(p, r)) for r in truth[idx]] == rec["budgets"][k]["estimated"]["by_mesh"],
                    "Products used for design differ from products evaluated")
        lower = read_lower(rec, LENGTHS)
        pred = [[v/CUTOFF for v in r] for r in matrix(choice)]
        pick = choice["maximin"]
        tags = {key: [choice[key]] for key in ("maximin", "last", "restricted")}
        tags.update(pair=FIXED, personal=plans["personal"][i]["menu"])
        tags.update({"fixed"+str(j): [j] for j in SITES})
        for n, modes in plans["winners"].items():
            tags["single"+n] = [modes["single"]["selection"][i]]
            tags["all"+n] = modes["all"]["menu"]
        flags = {name: mask(lower, sites) for name, sites in tags.items()}
        rows.append(dict(packet=i, index=idx, secondary=i in SECONDARY, valid=idx not in bad,
                         choice=pick, selected=tags, passes=flags, game=signature(lower),
                         forecast=signature(pred), comparison=stability(pred, lower, pick)))
        tables.append(lower)
    return rows, tables


def report(rows, include_retries):
    eligible = [r for r in rows if r["valid"] and (include_retries or not r["secondary"])]
    def detail(key):
        passes = [r for r in eligible if all(r["passes"][key])]
        ids = {r["index"] for r in passes}
        return dict(passed=len(passes), failed=sorted(r["index"] for r in rows if r["index"] not in ids),
                    within=[sum(r["passes"][key][k] for r in eligible) for k in K])
    methods = {k: detail(k) for k in rows[0]["passes"]}
    fixed = max(methods["fixed"+str(j)]["passed"] for j in SITES)
    best = sum(r["game"]["one"] for r in eligible)
    n, one = len(rows), methods["maximin"]["passed"]
    require(one <= best <= len(eligible), "Oracle ordering")
    stable = {k: sum(r["comparison"][k] for r in eligible)
              for k in ("best", "preserved", "shifted", "threshold", "oracle_margin", "direct")}
    active = {r["packet"] for r in eligible}
    return dict(n=n, available=len(eligible), absent=sorted(r["packet"] for r in rows if r["packet"] not in active),
                best_fixed=fixed, best_by_packet=best, methods=methods, stability=stable,
                tests=dict(one=10*one >= 9*n, beats_fixed=one > fixed, pair=methods["pair"]["passed"] == n,
                           personal=methods["personal"]["passed"] >= methods["pair"]["passed"] and
                           methods["personal"]["passed"] > one))


def run(write):
    committed(*FROZEN, "retry", "menu", "matches", "extra_matches")
    src = pins(*SRC)
    rows, tables = measurements()
    groups = {k: report(rows, tag) for k, tag in (("primary", False), ("supplemented", True))}
    for name, data in groups.items():
        print(name, data["available"], "of", len(rows), "best fixed", data["best_fixed"],
              "best by packet", data["best_by_packet"], data["tests"])
        print({k: data["methods"][k] for k in ("maximin", "restricted", "last", "pair", "personal", "all2")})
    print("Open singletons", [r["packet"] for r in rows if not r["game"]["one"]])
    print("Pair misses", [r["packet"] for r in rows if not all(r["passes"]["pair"])])
    finish("decisions.json", src, write, rows=rows, groups=groups,
           optimal_menus=best_sets(tables), valid=all(r["valid"] for r in rows),
           scope="Original abstentions count as failures. Later group includes the separately sealed retries. "
           "Oracle and interval margins are retrospective. The second menu design used batch predictions.")


if __name__ == "__main__":
    run(options(__doc__).write)
