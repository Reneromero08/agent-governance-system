"""Audit one-way advice lower bounds with FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B proof.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price a truthful message before a shared Compass purchase
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-way communication on a finite calibration family
OFF-FRAME: resolves the addressed private setting
"""
from hashlib import sha256
import re
import subprocess

from experiment import HERE
from shells import bench
from capacity import check as insist
from verify import certify_lean_source, find_lean_binary


def certify():
    inputs = (("../blind_deployment/Action.lean", "Action", 18),
              ("../wiring_invariance/Switching.lean", "Wiring", 7),
              ("../calibration_stock/Inventory.lean", "Inventory", 18),
              ("../observer_capacity/Capacity.lean", "Capacity", 18),
              ("../observer_capacity/Packing.lean", "Packing", 8),
              ("../distributed_capacity/Grid.lean", "Grid", 17),
              ("../partial_overlap/Shared.lean", "Shared", 27),
              ("../peer_projection/Projection.lean", "Projection", 13),
              ("../recovery_vote/Recovery.lean", "Recovery", 11),
              ("../ambiguous_peers/Ambiguous.lean", "Ambiguous", 12),
              ("../two_paths/TwoPaths.lean", "TwoPaths", 9),
              ("../blind_supports/Evidence.lean", "Evidence", 10),
              ("../placement_gap/Placement.lean", "Placement", 13),
              ("Advice.lean", "Advice", 10))
    names = ("proof.py", "results.json", "../blind_refinement/verify.py")+tuple(
        file for file, _, _ in inputs)
    sources = {name: sha256((HERE/name).read_bytes()).hexdigest() for name in names}
    parts, expected = [], []
    for file, namespace, n in inputs:
        part = (HERE/file).read_text(encoding="utf-8")
        declarations = re.findall(r"^theorem (\w+)", part, re.M)
        insist(len(set(declarations)) == len(declarations) == n, "Declaration mismatch")
        expected.extend(namespace+"."+word for word in declarations)
        parts.append(part)
    insist({"Inventory.accounting", "Capacity.reserve", "Capacity.classLimit",
            "Capacity.lower", "Capacity.tie", "Packing.agree", "Packing.reserve",
            "Packing.packing", "Packing.lower", "Packing.positive", "Packing.majority",
            "Grid.chase", "Grid.breakCycle", "Grid.axisPrice", "Grid.lower",
            "Grid.evenFloor", "Grid.sixFault", "Shared.bound", "Shared.first",
            "Shared.sparse", "Shared.anchored", "Shared.branches",
            "Projection.necessary", "Projection.overflow", "Projection.price",
            "Projection.margin", "Projection.affordable",
            "Recovery.nextVote", "Recovery.process", "Recovery.lift",
            "Recovery.compile", "Recovery.normalize", "Ambiguous.necessary",
            "Ambiguous.realize", "Ambiguous.sweep", "Ambiguous.arbitrate",
            "Ambiguous.lift", "Ambiguous.screen", "Ambiguous.equivalence",
            "TwoPaths.span", "TwoPaths.missing", "TwoPaths.blocked", "TwoPaths.pay",
            "TwoPaths.alongPaths", "TwoPaths.distinctPayments", "TwoPaths.inStock",
            "TwoPaths.fresh", "TwoPaths.sameTrace", "Evidence.maximum",
            "Evidence.pooled", "Evidence.possible", "Evidence.forced", "Evidence.envelope",
            "Evidence.universal", "Evidence.sufficient", "Placement.pair",
            "Placement.incident", "Placement.matchingBill", "Placement.pathBill",
            "Placement.joinedBill", "Placement.gap", "Advice.pooled", "Advice.choose",
            "Advice.perMessage", "Advice.capacity", "Advice.exactPrice",
            "Advice.threshold", "Advice.budget"} <= set(expected), "Missing proof")
    text = "\n".join(parts)
    toolchain = subprocess.check_output([find_lean_binary(), "--version"], text=True).strip()
    audit = certify_lean_source(text, timeout_seconds=180)
    insist(audit.passed and audit.status == "lean_kernel_verified",
           (audit.audit_errors, audit.compiler_output[-1800:]))
    deps = {}
    for line in audit.compiler_output.splitlines():
        m = re.fullmatch(r"'(\w+\.\w+)' (?:does not depend on any axioms"
                         r"|depends on axioms: \[(.*)\])", line)
        insist(m and m[1] not in deps, line)
        deps[m[1]] = m[2].split(", ") if m[2] else []
        insist(set(deps[m[1]]) <= {"propext", "Classical.choice", "Quot.sound"}, line)
    insist(list(deps) == expected and audit.certificate_sha256 == sha256(text.encode()).hexdigest(),
           "Unexpected certificate")
    certifier = HERE/"../../../../FORMALGEN/formalgen/lean_certifier.py"
    return dict(sources=sources, lean=toolchain, dependencies=deps, status=audit.status,
                formalgen=sha256(certifier.read_bytes()).hexdigest(),
                code=audit.certificate_sha256, lock=audit.lock_sha256)


if __name__ == "__main__":
    options = bench.options()
    result = certify()
    bench.write_or_check(result, str(HERE/"proof.json"), options.write)
    print(result["status"], len(result["dependencies"]), result["lean"])
