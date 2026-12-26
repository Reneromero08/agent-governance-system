"""Replay the calibrated cycle experiment and pin its sources and dirty tape.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 measure the cost of hiding the wiring when ambiguous comparisons form cycles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from hashlib import sha256

from octets import HERE, Bench, bench, insist, pop
from cycle_routing import Audit
from cycle_survey import run


def sources():
    names = ("PROTOCOL.md", "experiment.py", "octets.py", "cycle_routing.py", "cycle_survey.py",
             "../calibration_stock/proof.json", "../calibration_stock/stock_model.py",
             "../calibration_stock/sixteen.py", "../calibration_stock/replay_stock.py",
             "../task_equivalence/apparatus_tasks.py")
    return {name: sha256((HERE/name).read_bytes()).hexdigest() for name in names}


def evaluate():
    hashes = sources()
    rig = Bench(12147700)
    audit = Audit(rig)
    experiments = run(audit)
    insist(hashes == sources(), "Changed inputs")
    return dict(sources=hashes, experiments=experiments, totals=dict(audit.totals),
                programs=audit.programs.hexdigest(), tape=pop.receipt(rig.tape),
                registration=rig.archive["tape"])


if __name__ == "__main__":
    opts = bench.options()
    result = evaluate()
    bench.write_or_check(result, str(HERE/"results.json"), opts.write)
    print(result["totals"], result["tape"])
