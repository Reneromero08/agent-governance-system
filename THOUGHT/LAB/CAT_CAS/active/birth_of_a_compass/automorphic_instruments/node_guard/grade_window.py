"""Grade the diagnostic changes. The original registered score is read-only.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B grade_window.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 detect underresolved zero counts before comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from guardbase import check, finish, options, pins
from score_guard import old
from window import CASES


def run(write):
    files = ("fits", "prefixes", "candidates", "labels", "results", "windows")
    src = pins("grade_window.py", "score_guard.py", "window.py", "../hidden_47/score.py",
               *(n+".json" for n in files))
    fits, prefixes, forms, labels, result, windows = [check(n+".json") for n in files]
    truth = old.align(forms["forms"], labels["forms"], prefixes["packets"])
    rows = windows["rows"]
    scores = {}
    for name in [f"{m}_{d}" for m, d in CASES]:
        dr = [abs(old.number(r[name]["r"])-t["r"]) for r, t in zip(rows, truth, strict=True)]
        grade = old.fields(truth, [r[name]["raw"] for r in rows], ("x41", "x43", "x47"))
        scores[name] = dict(weights=grade, radius=old.stats(dr))
        print(name, grade["joint"], grade["errors"]["x47"]["mean"],
              grade["errors"]["x47"]["maximum"], scores[name]["radius"]["maximum"])
    bad = set(result["weights"]["errors"]["x47"]["missed"])
    warned = {t["index"] for t, z in zip(truth, rows, strict=True) if z["warn"]}
    warnings = dict(caught=sorted(warned & bad), missed=sorted(bad-warned), extra=sorted(warned-bad))
    print("warning", warnings)
    finish("window_scores.json", src, write, variants=scores, warnings=warnings)


if __name__ == "__main__":
    run(options(__doc__).write)
