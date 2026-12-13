"""Score sealed answers, keeping repairs on the original stream separate from unseen cases.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to complete a diagnostic from its own incomplete results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
from origin import HERE, check, decode, development, digest, ident, mode, pins, retain, validate
from exhaustive import audit

ANSWERS = "27abb4a86c5098b164180ee8325c8c6912de08f05621e204e532f1605bc4d0c0"
FILES = ("answers.json", "judgment.py", "exhaustive.py", "../discovery/census.py")
ARMS = {"parent", "direct", "active", "seeds_only", "rule_only", "elimination"}


def totals(rows):
    out = {key: sum(r[key] for r in rows) for key in
           ("subsets", "stable", "minimal", "recovered", "legal", "decisions", "yes")}
    out["no"] = out["decisions"]-out["yes"]
    for metric in ("complete", "ranks", "calls", "checks"):
        out[metric] = {key: sum(r[metric][key] for r in rows) for key in rows[0][metric]}
    out["panels"] = len(rows)
    out["max_ranks"] = max(r["ranks"]["active"] for r in rows)
    out["peak_checks"] = max(r["checks"]["active"] for r in rows)
    out["wins"] = {}
    for arm in ("direct", "active"):
        paired = [r["complete"][arm]-r["complete"]["parent"] for r in rows]
        out["wins"][arm] = [paired.count(i) for i in (1, 0, -1)]
    return out


def groups(rows):
    out = {name: totals([r for r in rows if r["kind"] == name])
           for name in sorted({r["kind"] for r in rows})}
    new = [r for r in rows if r["kind"] != "development"]
    out["fresh"] = totals(new)
    out["withheld"] = totals([r for r in new if not r["complete"]["parent"]])
    return out


def run(write):
    src = pins(*FILES)
    raw = (HERE/"answers.json").read_bytes()
    check(digest(raw) == ANSWERS, "Unsealed predictions")
    table = decode(raw)
    check(table["hashes"] == pins(*table["hashes"]), "Prediction source mismatch")
    old = development()
    new = table["fresh"]
    inputs = old+new
    restart = table["restart"]
    check(len(old) == table["development"] == 120 and len(new) == len(table["cases"]) == 96 and
          table["views"] == ident(inputs) and restart["warm"] == restart["cold"] ==
          ident([r["active"] for r in table["records"]]) and restart["checked"] == len(inputs),
          "Coverage mismatch")
    cases = [None]*len(old)+table["cases"]
    results = []
    for i, (s, case, rec) in enumerate(zip(inputs, cases, table["records"], strict=True)):
        check(set(rec) == ARMS, "Missing comparator")
        r = audit(validate(s), rec)
        if case:
            check(r["dim"] == case["dim"] and case["receipt"]["before"] == case["receipt"]["after"],
                  "Calibration issue")
        results.append(dict(r, index=i, kind=case["kind"] if case else "development"))
        if i == len(old)-1:
            print("Revisited", totals(results), flush=True)
    data = groups(results)
    for key in sorted(data):
        print(key, data[key]["complete"], data[key]["ranks"]["active"], flush=True)
    fresh = data["fresh"]
    print("Unseen", fresh, flush=True)
    success = fresh["complete"]
    gains = {k: success["active"]-success[k] for k in sorted(ARMS)}
    check(src == pins(*FILES), "Scorer changed")
    controls = dict(shots=sum(c["receipt"]["shots"] for c in table["cases"]),
                    pulses=sum(c["receipt"]["pulses"] for c in table["cases"]),
                    restored=len(table["cases"]), replayed=restart["checked"])
    report = dict(hashes=src, groups=data, comparisons=gains, controls=controls, panels=results)
    print("Audit", retain("scores.json", report, write), flush=True)
    check(data["development"]["complete"]["active"] == len(old) and
          data["development"]["complete"]["direct"] == len(old), "Unresolved old failure")
    check(fresh["wins"]["direct"][0] > 0 and fresh["wins"]["direct"][2] == 0 and
          fresh["wins"]["active"][2] == 0 and
          all(gains[k] > 0 for k in ("parent", "rule_only", "seeds_only")),
          "No second improvement under the preregistered tests")


if __name__ == "__main__":
    run(mode())
