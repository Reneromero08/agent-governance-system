"""Kernel check the forced first split used by the placement lower bound.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B opening.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which hidden settings may safely share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays, reliable training and one erroneous observer
OFF-FRAME: resolves a working action from calibrated observations
"""
from hashlib import sha256
import json
import re

from apparatus_tasks import HERE, bench, require
from verify import certify_lean_source


def evaluate():
    names = ("opening.py", "FirstMove.lean", "frontier.json", "CommonAction.lean",
             "../fault_depth/Upper.lean", "../fault_depth/Copies.lean")
    sources = {name: sha256((HERE/name).read_bytes()).hexdigest() for name in names}
    upper, copies, common, first = [(HERE/x).read_text(encoding="utf-8")
                                    for x in (names[4], names[5], names[3], names[1])]
    body = copies.replace("import Upper", upper)
    baseline = common.replace("import Copies", body)
    source = first.replace("import CommonAction", baseline)
    previous = json.loads((HERE/"common.json").read_bytes())["lean"]
    result = certify_lean_source(source, timeout_seconds=150)
    require(result.passed and result.status == "lean_kernel_verified",
            (result.audit_errors, result.compiler_output[-3000:]))
    new, old = {}, {}
    for line in result.compiler_output.splitlines():
        m = re.fullmatch(r"'(Placement|CommonAction|FaultDepth|Resolution)\.(\w+)' (?:does not depend on any axioms"
                         r"|depends on axioms: \[(.*)\])", line)
        require(m, line)
        dest = new if m[1] == "Placement" else old
        deps = m[3].split(", ") if m[3] else []
        require(m[2] not in dest and set(deps) <= {"propext", "Quot.sound", "Classical.choice"}, line)
        dest[m[2]] = deps
    require(len(old) == previous["inherited"]+len(previous["dependencies"]) and
            all(old[key] == val for key, val in previous["dependencies"].items()), "Inherited audit")
    require(set(new) == {"pairCost", "firstSplit", "distinctReps"}, "Wrong declarations")
    return dict(sources=sources, status=result.status, certificate=result.certificate_sha256,
                lock=result.lock_sha256, inherited=len(old), dependencies=new)


if __name__ == "__main__":
    opts = bench.options()
    result = evaluate()
    bench.write_or_check(result, str(HERE/"opening.json"), opts.write)
    print(result["status"], result["dependencies"])
