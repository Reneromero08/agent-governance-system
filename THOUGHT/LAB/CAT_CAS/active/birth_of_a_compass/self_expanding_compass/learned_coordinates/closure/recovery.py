"""After scoring, separate genuinely new cancellations from withheld ones already found.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to complete a diagnostic from its own incomplete results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
from origin import HERE, WIDTH, bits, check, decode, digest, ident, mode, pins, retain
from compose import combine
from judgment import ANSWERS
from proofchain import SCORES
from search import explore


def measure():
    a = (HERE/"answers.json").read_bytes()
    s = (HERE/"scores.json").read_bytes()
    check(digest(a) == ANSWERS and digest(s) == SCORES, "Wrong source run")
    answers, scores = decode(a), decode(s)
    pattern, code = (decode((HERE/"admission.json").read_bytes())[k] for k in ("pattern", "program"))
    start = answers["development"]
    n = len(answers["fresh"])
    repaired, empty, example = [], [], None
    for i in range(start, start+n):
        r = answers["records"][i]
        if r["parent"]["complete"]:
            continue
        rows = answers["fresh"][i-start]["response"]
        old = r["parent"]
        raw = explore(rows, pattern)
        check(not raw["complete"] and raw["trace"] == old["trace"] and
              ident(raw["family"]) == old["partial_digest"], "Parent working set changed")
        if not r["direct"]["complete"]:
            check(not raw["family"], "Failed repair had usable seeds")
            empty.append(i)
            continue
        parent = set(raw["family"])
        full = set(r["direct"]["family"])
        check(parent <= full and full == set(r["active"]["family"]), "Unrelated repair")
        missing = sorted(full-parent)
        legal = [w for w in missing if w.bit_count() <= WIDTH]
        repaired.append(dict(index=i, known=len(parent), total=len(full), new=missing, legal=legal))
        # Display the first repaired panel. Its seed basis comes from the
        # faster schedule. On this panel all six also occur in the old trace.
        if example is None:
            seeds = scores["panels"][i]["leaf_sample"]
            check(set(seeds) <= parent, "Example needs an extra seed")
            space = [0]
            for leaf in seeds:
                space += [leaf]+[combine(code, x, leaf, len(rows)) for x in space[1:]]
            check(len(space) == len(set(space)) == 64 and
                  ident(sorted(space[1:])) == r["active"]["census"], "Wrong cube")
            states = [0 if not v else 1 if v in parent else 2 if v in full else 3 for v in space]
            example = dict(index=i, rows=rows, seeds=seeds, rule=code, states=states,
                           start=space.index(legal[0]), results=space)
    return dict(hashes=pins("scores.json", "answers.json", "admission.json", "recovery.py"),
                new=sum(len(p["new"]) for p in repaired), legal=sum(len(p["legal"]) for p in repaired),
                repairs=repaired, empty=empty, example=example)


def run(write):
    report = measure()
    print("New minimal words", report["new"], "within width", report["legal"],
          retain("repairs.json", report, write), flush=True)


if __name__ == "__main__":
    run(mode())
