"""Learn the sensor geometry and compile witnessed actions before scoring the task.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which hidden settings may safely share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays, reliable training and one erroneous observer
OFF-FRAME: resolves a working action from calibrated observations
"""
from collections import Counter
from hashlib import sha256

from apparatus_tasks import Bench, HERE, bench, pop, require
from discovery import infer
from task_audit import graphs, run_task, truth_blocks

SIZES = (1, 2, 3, 4, 6, 8, 12)


def sources():
    names = ("PROTOCOL.md", "discovery.py", "selection.py", "apparatus_tasks.py", "task_audit.py",
             "experiment.py", "proof_check.py", "CommonAction.lean", "../fault_depth/adaptive.json")
    return {name: sha256((HERE/name).read_bytes()).hexdigest() for name in names}


def evaluate():
    from proof_check import certify

    files = sources()
    rig = Bench()
    matrix, cost = rig.calibrate()
    geometry = infer(matrix)
    groups = truth_blocks(rig, geometry)
    tests = graphs(geometry)
    digest, aggregate, details, cases = sha256(), Counter(), {}, []
    for k, n in enumerate(SIZES):
        subtotal = Counter()
        for i in range(16):
            stats, example, fingerprint = run_task(rig, geometry, groups, n, k*16+i, i == 0)
            aggregate.update(stats)
            subtotal.update(stats)
            digest.update(bytes.fromhex(fingerprint))
            cases.append(dict(gates=n, index=i, sha256=fingerprint, results=stats))
            if i == 0:
                details[n] = dict(first=example)
        details[n]["total"] = subtotal
    require(aggregate["tasks"] == 112 and aggregate["merges"]+aggregate["added"] == 112*15,
            "Coverage gap")
    require(aggregate["shifted_wrong"] > 0, "No negative control")
    print(aggregate, flush=True)
    certificate = certify()
    require(files == sources(), "Changed inputs")
    return dict(primary=True, totals=aggregate, details=details, cases=cases, graphs=tests,
                calibration=cost, archive=rig.archive["tape"], tape=pop.receipt(rig.tape),
                symbols_sha256=sha256(b"".join(matrix)).hexdigest(), blocks=geometry.blocks,
                probes_sha256=rig.digest.hexdigest(), history_sha256=digest.hexdigest(),
                lean=certificate, sources=files)


if __name__ == "__main__":
    opts = bench.options()
    result = evaluate()
    bench.write_or_check(result, str(HERE/"common.json"), opts.write)
    print(result["lean"]["status"], result["graphs"], result["tape"])
