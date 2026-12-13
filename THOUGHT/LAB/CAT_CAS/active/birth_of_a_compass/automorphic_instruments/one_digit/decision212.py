"""Score every reply, every registered menu and the obstruction forecast with no credit for open cases.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh decision212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import combinations
from math import sqrt
from types import SimpleNamespace

from band212 import check, committed, finish, options, pins, require
from choose212 import CODES, CUTOFF, K, MENU, SITES, WITH_107, batch, blockers, collect, design, partition
from game210 import best_sets
from measure212 import FROZEN
from menu210 import matrix

SRC = ("decision212.py", "enclose212.py", "measure212.py", "choose212.py", "choose210.py",
       "game210.py", "menu210.py", "four208.py", "feedback208.py", "enclosures.json",
       "results.json", "gas_gap.json", "feedback.json", "checked.json", "judge.json",
       *(x+".json" for x in FROZEN))


def table(row, mode, side="lower"):
    return [[Q(v["rectangle"] if mode == "rectangle" else v[mode][side])
             for v in line] for line in row["cells"]]


def possible(mat, c):
    return all(any(all(mat[j][k] >= 1 for k in group) for j in SITES) for group in partition(c))


def bound(mat, sites):
    return min(mat[j][k] for k, j in enumerate(sites))


def grade(mat, pred, plan, batch_code):
    # A passing assignment on a single site may depend on that site.
    # Paid sets must exclude each length with at least one member.
    fixed = {"single"+str(j): [j] for j in SITES}
    fixed.update(three=MENU, newpair=[4,5], oldpair=[5,6], pair=plan["pair"])
    calls = {"code"+str(c): v["by_length"] for c,v in enumerate(plan["choices"])}
    calls.update(one=calls["code0"], bit=calls["code"+str(WITH_107)], batch=calls["code"+str(batch_code)],
                 packet=calls["code"+str(plan["code"])])
    calls.update({key:[max(menu, key=lambda j: mat[j][k]) for k in K] for key,menu in fixed.items()})
    vals = {name:str(bound(mat, sites)) for name,sites in calls.items()}
    result = design([[x*CUTOFF for x in row] for row in mat])
    optimum = [Q(q["bound"])/CUTOFF for q in result["choices"]]
    require(all(possible(mat,c) == (v >= 1) for c,v in enumerate(optimum)), "Class error")
    require(all(Q(vals["code"+str(c)]) <= v for c,v in enumerate(optimum)), "Improved on optimum")
    return dict(scores=vals, sites=calls, blockers=result["blockers"], optimum=list(map(str,optimum)),
                exact_blockers=result["blockers"] == plan["blockers"],
                point_calls={k:str(bound(pred, calls[k])) for k in ("one","bit","batch","packet")})


def common_fit(record, group, k, mode):
    for tag, attempt in record["attempts"][k].items():
        candidates = [max(Q(attempt["direct"][j]) for j in group)]
        if mode == "padded":
            candidates.append(max(min(Q(attempt[op][j]) for op in ("direct","padded")) for j in group))
        if min(candidates) < 1:
            return dict(tag=tag, upper=str(min(candidates)))
    return None


def challenge(record, mode, mat):
    out = []
    for group in combinations(SITES, 2):
        for k in K:
            if all(mat[j][k] < 1 for j in group):
                out.append(dict(sites=list(group), k=k, feasible=common_fit(record, group, k, mode)))
    return out


def evaluate(r, forecast, b):
    info = {s:r[s] for s in ("packet","index","reference_ok","available")}
    require(r["available"] == (forecast is not None), "Missing freezes")
    if not forecast:
        return info
    d = matrix(forecast)
    plan = design(d)
    require(plan == forecast["design"], "Changed packet action")
    pred = [[x/CUTOFF for x in line] for line in d]
    info.update(plan=plan)
    for mode in ("rectangle","padded","raw"):
        lower = table(r, mode)
        detail = grade(lower, pred, plan, b)
        if mode != "rectangle":
            high = table(r, mode, "upper")
            verified = [[x >= 1 for x in line] for line in high]
            detail.update(assured_blockers=blockers(verified), pairs=challenge(r, mode, lower),
                          unresolved=[[j,k] for j in SITES for k in K if lower[j][k] < 1 <= high[j][k]],
                          viable_codes=[c for c in (0,*CODES) if possible(high,c)])
        info[mode] = detail
    return info


def report(rows, mode, enclosures):
    eligible = [v for v in rows if v["available"] and v["reference_ok"]]
    ids = {v["index"] for v in rows}
    n = len(rows)
    require(len(ids) == n and eligible, "Bad denominator")
    counts = {}
    for name in eligible[0][mode]["scores"]:
        pairs = [(Q(r[mode]["scores"][name]),r["index"]) for r in eligible]
        passed = {i for v,i in pairs if v >= 1}
        counts[name] = dict(passed=len(passed), failed=sorted(ids-passed),
                            minimum=sqrt(min(pairs)[0]), worst=min(pairs)[1])
    oracle = [sum(Q(r[mode]["optimum"][code]) >= 1 for r in eligible) for code in (0,*CODES)]
    full = [code for code in CODES if counts["code"+str(code)]["passed"] == n]
    best = max(counts["single"+str(j)]["passed"] for j in SITES)
    eq = sum(r[mode]["exact_blockers"] for r in eligible)
    same = sum(Q(r[mode]["scores"]["one"]) == Q(r[mode]["optimum"][0]) for r in eligible)
    tests = {name: counts[name]["passed"] == n for name in ("bit","three","packet","batch")}
    tests.update(one=10*counts["one"]["passed"] >= 9*n)
    tables = [table(r,mode) for r in enclosures if r["available"] and r["reference_ok"]]
    return dict(n=n, eligible=len(eligible), counts=counts, valid_codes=full, hindsight=oracle,
                best_single=best, winner=same, exact_blockers=eq, tests=tests, minimal=best_sets(tables),
                missing_or_bad=sorted(ids-{v["index"] for v in eligible}))


def run(write):
    committed(*FROZEN,"matches","waves","fourths")
    src = pins(*SRC)
    forecasts = check("choices.json")
    require(forecasts["rows"] == collect(SimpleNamespace(workers=1,write=False))
            and forecasts["batch"] == batch(forecasts["rows"]), "Locked advice changed")
    enclosures = check("enclosures.json")["rows"]
    b = forecasts["batch"]["code"]
    rows = [evaluate(v,w,b) for v,w in zip(enclosures,forecasts["rows"],strict=True)]
    reports = {m:report(rows,m,enclosures) for m in ("rectangle","padded","raw")}
    for mode, summary in reports.items():
        print(mode, summary["tests"], "full splits", summary["valid_codes"],
              "hindsight", summary["hindsight"], "blocker calls", summary["exact_blockers"])
        print({k:summary["counts"][k]["passed"] for k in ("one","bit","three","batch","packet","newpair","oldpair","pair")})
    print("Padded conflicts",[(r["packet"],r["index"],r["padded"]["assured_blockers"])
          for r in rows if r["available"] and r["padded"]["blockers"]])
    print("Open cells",[(r["packet"],mode,r[mode]["unresolved"]) for mode in ("padded","raw")
          for r in rows if r["available"] and r[mode]["unresolved"]])
    finish("decisions.json", src, write, batch_code=b, rows=rows, reports=reports,
           scope="Both replies scored on all admissions. A chosen site must work for every length "
           "in that reply. Fixed menus pay for all sites. Raw and rectangle are additional controls.")


if __name__ == "__main__":
    run(options(__doc__).write)
