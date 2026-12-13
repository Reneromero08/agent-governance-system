"""Produce a sealed exact comparison and check each individual world.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_frequency.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price frequency evidence for a single complete measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite histories on a three-action cube
"""
from history import (HORIZON, HOME, PINS, POS, baseline, check, prepare, seal,
                     source_hashes, total, verify)
from optimum import solve
from forward_counts import forward
from presence import compare
from literal import brute


def changes(new, old):
    return dict(better=[i for i in range(70) if new[i] > old[i]],
                equal=[i for i in range(70) if new[i] == old[i]],
                worse=[i for i in range(70) if new[i] < old[i]])


def run(write=False):
    verify()
    p = prepare()
    short = brute(p)
    print("Literal", short, flush=True)
    presence = compare(p)
    result = solve(HORIZON, p)
    audit = forward(result)
    check(audit["contrast"], "No early witness")
    policies = dict(baseline(), presence=presence["by_world"], frequency=audit["by_world"])
    totals = {name: total(data) for name, data in policies.items()}
    for name, data in policies.items():
        check(all(0 <= a <= b <= 12**HORIZON for a, b in zip(data, policies["oracle"])),
              "Per-world limit "+name)
        if name != "oracle":
            check(totals[name]["all"] <= result["value"], "Optimality violation")
        print(name, totals[name], flush=True)
    changesets = {k: changes(policies["frequency"], v) for k, v in policies.items()
                  if k in ("selective", "presence")}
    files = [*PINS, "history.py", "histograms.py", "optimum.py", "forward_counts.py",
             "presence.py", "literal.py", "frequency_study.py"]
    record = dict(hashes=source_hashes(HOME, files), horizon=HORIZON, paths=70*12**HORIZON,
                  literal=short, tape_receipt=result["receipt"], policies=policies,
                  totals=totals, changes=changesets, raw_histograms=result["total"],
                  representatives=result["representatives"], policy_by_time=result["digests"],
                  set_policy=presence["digest"], set_world_rows=presence["cells"],
                  purchases=audit["purchases"], resolved=audit["resolved"], witness=audit["contrast"])
    seal("frequency.json", record, write)
    return record
