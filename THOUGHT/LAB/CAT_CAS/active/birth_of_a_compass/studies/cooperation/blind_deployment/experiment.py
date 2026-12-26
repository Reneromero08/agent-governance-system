"""Compare the evidence for purchasing, acting and achieving the fastest deployment.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 separate quoting, placing and using a minimum observer bank
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import sys

from groups import HERE, Panel, insist
from calibrate import Calibration
from execution import Instruments, compiler, deploy
from limits import exclude_calibration, exclude_deployment
from speed import speed_bound
from stacks import evaluate as stacks

sys.path.insert(0, str(HERE.parent/"unknown_geometry"))
from panels import Bench, bench, pop


def sources():
    paths = ("PROTOCOL.md", "experiment.py", "groups.py", "calibrate.py", "execution.py",
             "deploy.rs", "limits.py", "speed.py", "stacks.py",
             "../unknown_geometry/blocks.json", "../unknown_geometry/panels.py",
             "../task_equivalence/apparatus_tasks.py")
    return {name: sha256((HERE/name).read_bytes()).hexdigest() for name in paths}


def quartet_bounds(p):
    costs = {}
    # Three unknown matchings need 15 copies. The hard branch of one
    # test retains two matchings and also needs 15. Every pairing of
    # candidate low families is excluded across the remaining worlds.
    for k in (1, 2, 3):
        record = Counter()
        for states in combinations(range(3), k):
            w = sum(1 << j for j in states)
            seats = list(p.placements(w))
            legal = list(p.placements(w, True))
            insist(len(seats) == {1: 4, 2: 2, 3: 0}[k] and (legal == seats if k == 1 else not legal),
                   "Unexpected quartet allocations")
            for low in legal if legal else combinations(p.names, 1):
                record.update(exclude_deployment(p, w, low, 5+k))
        costs[k] = record
    return costs


def evaluate():
    frozen = sources()
    lab = Bench(12031000)
    binary = compiler()
    trials = {}
    for n in (4, 8):
        p = Panel(n)
        rig = Instruments(p, lab, 12032000+n)
        need = dict(place=1, split=2, matching=2, tree=2) if n == 4 else dict(
            place=6, split=8, matching=9, tree=9)
        exclusions = {t: exclude_calibration(Calibration(p, t), d-1) for t, d in need.items()}
        recipes = (("none", None, 0), ("half", "place", 1), ("full", "tree", 2)) if n == 4 else (
            ("handoff", "place", 6), ("joint", "exterior", 8), ("full", "tree", 9))
        results = {}
        for label, task, d in recipes:
            plan = Calibration(p, task).construct(d) if task else ()
            result = deploy(p, rig, plan, binary, label)
            results[label] = result
            print(n, label, result["totals"], result["guess"], flush=True)
        trials[n] = dict(calibration=exclusions, runs=results, symbols=rig.hash.hexdigest())
        if n == 4:
            trials[n]["latency"] = quartet_bounds(p)
        else:
            trials[n]["latency"] = speed_bound(p)
    fixed = stacks(lab)
    print("Stacks", fixed["totals"], flush=True)
    insist(frozen == sources(), "Changed inputs during replay")
    return dict(sources=frozen, panels=trials, stacks=fixed,
                tape=pop.receipt(lab.tape), registration=lab.archive["tape"])


if __name__ == "__main__":
    opts = bench.options()
    result = evaluate()
    bench.write_or_check(result, str(HERE/"results.json"), opts.write)
    print("Tape", result["tape"])
