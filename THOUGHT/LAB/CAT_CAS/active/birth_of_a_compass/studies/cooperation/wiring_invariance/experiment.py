"""Measure which changes to the hidden wiring can be ignored at minimum stock.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover the addressed setting without decoding the hidden wiring
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from hashlib import sha256
import json

from bounds import depth_bound
from converse import contrast
from layers import extend
from mobile import mobile_bound
from traces import repair, run
from wire import (HERE, PREV, Bench, Calibration, Instruments, Panel, bench,
                  calibration_leaves, compiler, insist, pop, restricted)


def sources():
    paths = ("PROTOCOL.md", "experiment.py", "wire.py", "traces.py", "game.py",
             "bounds.py", "mobile.py", "converse.py", "layers.py",
             "../blind_deployment/proof.json", "../blind_deployment/Action.lean", "../blind_deployment/deploy.rs",
             "../blind_deployment/calibrate.py", "../blind_deployment/execution.py",
             "../blind_deployment/groups.py", "../blind_deployment/limits.py",
             "../blind_deployment/results.json", "../unknown_geometry/panels.py",
             "../task_equivalence/apparatus_tasks.py")
    return {name: sha256((HERE/name).read_bytes()).hexdigest() for name in paths}


def evaluate():
    frozen = sources()
    p = Panel(8)
    rig = Bench(12064000)
    lab = Instruments(p, rig, 12064008)
    binary = compiler()
    engines = dict(plain=binary, clean=restricted(binary, "clean"),
                   equal=restricted(binary, "equal"))
    original = Calibration(p, "exterior").construct(8)
    previous = json.loads((PREV/"results.json").read_bytes())["panels"]["8"]
    before, scores = {}, {}
    for mode in ("original", "clean", "selective", "repair", "full"):
        tree = original
        if mode == "full":
            tree = Calibration(p, "tree").construct(9)
        if mode == "repair":
            tree = repair(p, original)
        record = run(p, lab, tree, engines, mode, None if mode == "full" else before)
        totals = record["totals"]
        if mode == "original":
            insist(record["sha256"] == previous["runs"]["joint"]["sha256"], "Baseline drift")
            insist(lab.hash.hexdigest() != previous["symbols"], "Stale alphabets")
            insist((totals["clean_uncertain"], totals["vary_clean"], totals["unique_clean"],
                    totals["unique_allow_fault"]) == (3488, 84, 20, 18), "Wrong pilot count")
        if mode in ("repair", "full"):
            insist(not totals["vary_fixed_bad"] and not totals["switch_wrong"], "Robustness")
        scores[mode] = record
        print(mode, totals["assignments"], totals["vary_clean"], totals["vary_fixed_bad"],
              totals["switch_wrong"], flush=True)

    leaves = calibration_leaves(p, original, lab)
    mobile = mobile_bound(p, leaves)
    changed = sorted(k for group in mobile["failed_original"] for k in group)
    insist(scores["repair"]["extra_question"] == changed, "Unnecessary calibration")
    print("Switching", mobile["calibration"], flush=True)
    bound = depth_bound(p, engines["clean"])
    converse = contrast(p, lab, leaves, before)
    extension = extend(p, lab, original, before)
    insist(frozen == sources(), "Sources changed during measurement")
    return dict(sources=frozen, symbols=lab.hash.hexdigest(), runs=scores, lower=bound,
                mobile=mobile, converse=converse, extension=extension,
                tape=pop.receipt(rig.tape), registration=rig.archive["tape"])


if __name__ == "__main__":
    opts = bench.options()
    result = evaluate()
    bench.write_or_check(result, str(HERE/"results.json"), opts.write)
    print("Tape", result["tape"])
