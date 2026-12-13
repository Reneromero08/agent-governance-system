"""Score novel distinctions on fresh loans and audit the entire family against exhaustive search.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a missing distinction and transfer the diagnostic
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
from collections import Counter

from common import HOME, archive, check, ident, keep, mode, pins, read
from census import enumerate_panel
from cohorts import CORE, device, prepare, public
from evaluation import judge, tests, totals
from experiment import ARMS, PACKETS, PROPOSALS
from geometry import import_memory
from loop import worker
from trial import comparison

EVIDENCE = "378becad7bc9322408a6312fa1b207cbdf02037a75aa7d0489433b89f87c87e4"


def judge_bank(cases, arm, receipt, limits):
    raw = (HOME/PACKETS[arm]).read_bytes()
    key = receipt["histories"][-1][arm]
    episodes = import_memory(raw, key)
    devices = [device(c) for c in cases]
    questions, labels = zip(*(tests(d, ep) for d, ep in zip(devices, episodes, strict=True)), strict=True)
    answers = worker(dict(geometry=raw.decode(), pin=key, queries=questions))
    results = []
    for c, d, ep, label, answer, limit in zip(cases, devices, episodes, labels, answers,
                                             limits, strict=True):
        r = judge(d, ep, label, answer, dict(c, public_bits=len(d.public)))
        check(r["full"] <= limit["bounded"] <= limit["unrestricted"] == r["possible"],
              "Different information limits")
        check(r["queries"] == 28 and r["copies"] == 4 and not r["false_splits"] and
              r["tests"] <= 8 and r["installed"] <= 3, "Control or budget violation")
        check(not c["sealed"] or not r["installed"], "Sealed installation")
        check(r["scored_tape"]["before"] == r["scored_tape"]["after"], "Evaluation loan")
        results.append(r)
    return results, dict(queries=ident(questions), answers=ident(answers))


def group(ids, records, limits, outcomes, receipt):
    selected = [records[i]["learned"] for i in ids]
    values = {}
    for m in ARMS:
        rows = [outcomes[m][i] for i in ids]
        tape = [receipt["tape"][m][i] for i in ids]
        count = lambda seq: {k: sum(v[k] for v in seq) for k in ("shots", "pulses")}
        costs = dict(acquisition=count(tape), evaluation=count([r["scored_tape"] for r in rows]),
                     extra_ranks=sum(records[i][m]["ranks"] for i in ids)
                     if m in ("learned", "once", "random") else None)
        values[m] = dict(outcome=totals(rows), cost=costs, split=[r["full"] for r in rows])
    versus = {k: comparison(values["learned"]["split"], v["split"]) for k, v in values.items()}
    return dict(ids=ids, arms=values, vs=versus, bounded=sum(limits[i]["bounded"] for i in ids),
                status=dict(Counter(r["status"] for r in selected)),
                completed=sum(r["complete"] for r in selected),
                visits=sum(limits[i]["visits"] for i in ids),
                subsets=sum(limits[i]["subsets"] for i in ids),
                expected=sum(len(limits[i]["minimal"]) for i in ids),
                recovered=sum(len(r["family"]) for r in selected))


def summary(proposals, limits, outcomes, receipt):
    cases, records = proposals["cases"], proposals["records"]
    panels = {kind: [i for i, c in enumerate(cases) if c["kind"] == kind]
              for kind in (*CORE, "twin", "stress")}
    panels.update(core=sum((panels[k] for k in CORE), []), higher=panels["three"]+panels["four"])
    groups = {k: group(ids, records, limits, outcomes, receipt) for k, ids in panels.items()}
    all_rows = [r for rows in outcomes.values() for r in rows]
    controls = dict(installed=sum(r["installed"] for r in all_rows),
                    false_splits=sum(r["false_splits"] for r in all_rows),
                    copies=sum(r["copies"] for r in all_rows),
                    sealed_cases=sum(r["sealed"] for r in all_rows),
                    sealed_installs=sum(r["installed"] for r in all_rows if r["sealed"]),
                    budget_matched=sum(r["learned"]["ranks"] == r["random"]["ranks"] for r in records))
    check(controls["installed"] == receipt["proof"]["all_installed"] and controls["copies"] == 2400
          and controls["sealed_cases"] == 60 and controls["budget_matched"] == 120, "Bad accounting")
    by_seed = {}
    for i in panels["legal"] + panels["long"]:
        by_seed.setdefault(cases[i]["seed"], {})[cases[i]["kind"]] = i
    decisions = sum(records[p["legal"]]["learned"]["status"] == "witness" and
                    records[p["long"]]["learned"]["status"] == "absent" and
                    limits[p["legal"]]["shortest"] <= 8 < limits[p["long"]]["shortest"]
                    for p in by_seed.values())
    core = groups["core"]
    higher = groups["higher"]
    checks = dict(family=core["completed"] == len(core["ids"]) == 96 and
                  core["expected"] == core["recovered"], width=decisions == len(by_seed) == 24,
                  transfer=core["vs"]["old"]["gap"] > 0 and core["vs"]["random"]["gap"] > 0,
                  recursion=higher["vs"]["once"]["gap"] > 0,
                  safety=controls["false_splits"] == controls["sealed_installs"] == 0)
    return dict(tests=checks, width_pairs=decisions, groups=groups, controls=controls)


def run(write):
    archive()
    inputs = pins("certificates.json", "evaluate.py", "census.py", "../../evaluation.py",
                  "../../reader.py", "PROTOCOL.md", "RESTART.md")
    receipt = read("certificates.json", EVIDENCE)
    proposed = read("proposals.json", PROPOSALS)
    cases, devices, initial = prepare()
    check(cases == proposed["cases"] and proposed["view"] == ident(public(initial)), "New test cases")
    limits = [enumerate_panel(d, r) for d, r in zip(devices, proposed["records"], strict=True)]
    outcomes, commitments = {}, {}
    for arm in ARMS:
        outcomes[arm], commitments[arm] = judge_bank(cases, arm, receipt, limits)
        print("Scored", arm, flush=True)
    statistics = summary(proposed, limits, outcomes, receipt)
    check(pins(*inputs) == inputs, "Scorer changed")
    result = dict(**statistics, limits=limits, outcomes=outcomes, commitments=commitments, hashes=inputs)
    print("Scores", keep("scores.json", result, write), result["tests"], flush=True)
    for k, g in statistics["groups"].items():
        print(k, g["recovered"], g["expected"], g["bounded"],
              {a:v["outcome"]["split"] for a,v in g["arms"].items()}, flush=True)


if __name__ == "__main__":
    run(mode())
