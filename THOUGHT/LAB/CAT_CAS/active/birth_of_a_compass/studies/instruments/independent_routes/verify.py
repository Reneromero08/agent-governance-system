"""Check the route proofs and seal replay of the discovery and transfer panels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discovering shared controls and independent routes to the task
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
import re
import subprocess
import sys

from routes import HERE, RESULT, RECORDS, digest, encode, replay
from redundancy import EXTRA, analyze
from apparatus_routes import require

sys.path.insert(0, str(HERE.parents[3] / "FORMALGEN"))
from formalgen import (NumericalTestSpec, assemble_domain_chain_proof, audit_theory_directory,
                       certify_lean_source, certify_mechanism_with_evidence, find_lean_binary,
                       generate_chain_reuse_lean)
from formalgen.loader import mechanism_from_json
from formalgen.typing_and_feasibility import check_joint_feasibility, match_object_interfaces

NAMES = ("unique_response", "attachment")
FILES = [HERE / f"routes_{s}.mechanism.json" for s in NAMES]
KERNEL = "lean_kernel_verified"


def kernel(code):
    result = certify_lean_source(code, timeout_seconds=180)
    require(result.status == KERNEL and result.passed,
            (result.audit_errors, result.compiler_output[:1500]))
    return result


def proof():
    lean = find_lean_binary()
    require(lean, "A live Lean kernel is required")
    version = subprocess.check_output([lean, "--version"], text=True).strip()
    require("version 4.35.0," in version, "Use the Lab pin, Lean 4.35.0")
    result = kernel((HERE / "Routes.lean").read_text(encoding="ascii"))
    printed = {}
    for line in result.compiler_output.splitlines():
        m = re.fullmatch(r"'([^']+)' depends on axioms: \[(.*)\]", line)
        plain = re.fullmatch(r"'([^']+)' does not depend on any axioms", line)
        if plain:
            printed[plain[1]] = []
            continue
        require(m, f"Unexpected compiler message: {line}")
        deps = m[2].split(", ")
        require(set(deps) <= {"propext", "Quot.sound", "Classical.choice"}, deps)
        printed[m[1]] = deps
    require(set(printed) == {"Routes."+s for s in
            ("bit_triangle", "triangle", "separated", "unique_response",
             "attachment", "without_task", "no_reliable_judge", "compose",
             "bit_confirmed", "checked_bound", "recheck")},
            "Dependency check missing")
    print(version, "verified", len(printed), "theorem dependencies", flush=True)
    return dict(version=version, dependencies=printed, status=result.status,
                sha256=result.certificate_sha256, lock_sha256=result.lock_sha256)


def bridge(mechanisms):
    first, second = mechanisms
    out = first.object_map()[first.exit_object]
    inp = second.object_map()[second.entry_object]
    types = match_object_interfaces(out, inp)
    exact = check_joint_feasibility(out, inp, types.matched_bindings)
    require(types.all_required_filled and exact.feasible and exact.exact_rational_verified
            and not exact.omitted_nonlinear_constraints, "Unverified boundary")
    chain = assemble_domain_chain_proof(mechanisms)
    require(chain.reused_proof_ids == ("routes_unique_response:Routes.unique_response",
                                       "routes_attachment:Routes.attachment"),
            "Disconnected proof IDs")
    code, _ = generate_chain_reuse_lean(chain)
    cert = kernel(code)
    return dict(chain_sha256=chain.certificate_sha256, kernel=cert.status,
                lean_lock_sha256=cert.lock_sha256, proof_ids=chain.reused_proof_ids,
                witness=chain.transfer_witnesses, exact_rational=exact.exact_rational_verified)


def checks(values, expected):
    return tuple(NumericalTestSpec(key, "Exact replay of " + key,
                                   lambda k=key: values[k], value, rel_tol=0)
                 for key, value in expected.items())


def seal(data, mechanisms, direct, connection):
    extra = analyze()
    first = data["stable"]["counts"]
    second = data["transfer"]["counts"]
    source = dict(trials=first["trials"])
    middle = dict(matched=first["task_exact"])
    dest = dict(identified=first["layout_exact"])
    for mech, x, y in zip(mechanisms, (source, middle), (middle, dest), strict=True):
        require(dict(mech.object_map()[mech.entry_object].witness) == x and
                dict(mech.object_map()[mech.exit_object].witness) == y, "Witness mismatch")
    methods = extra["methods"]
    facts = dict(**source, **middle, worlds=first["worlds"], classified=first["correct_roles"],
                 code_trials=data["code"]["tested"], distance=data["code"]["distance"],
                 local=first["local_exact"], blind=first["local_certified"],
                 coverage=extra["covered"], silent=methods["seven"]["by_actual_errors"]["2"]["wrong"],
                 rejected=methods["repeat"]["by_actual_errors"]["2"]["invalid"])
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, metrics=facts, journal_sha256=digest(RECORDS),
                       followup_sha256=digest(EXTRA)),
        numerical_tests=checks(facts, dict(trials=12180, matched=12180, worlds=812, classified=812,
                              code_trials=128, distance=3, local=12180, blind=0, coverage=128,
                              silent=336, rejected=448)))
    stable = data["stable"]["scores"]
    combo = data["transfer"]["scores"]["composed_mixed"]
    metrics = dict(**dest, right=stable["task_reachable_mixed"]["right"],
                   caps=stable["task_reachable_mixed"]["reasons"]["cap"],
                   no_access=stable["task"]["reasons"]["no_access"],
                   false_refusal=stable["task"]["false_refusals"],
                   largest_false=stable["largest"]["false_refusals"],
                   fooled=stable["redirected"]["false_refusals"],
                   preserved=first["preserved_twins"], stress=first["stress_task_wrong"],
                   transfer_worlds=second["worlds"], layouts=second["trials"],
                   recovered=second["exact_both"], contacted=second["both_contacted"],
                   fails_b=second["first_at_a_misses_b"], composed=combo["n"],
                   correct_composed=combo["right"], wrong_composed=combo["wrong"],
                   withheld_composed=combo["withheld"])
    final = certify_mechanism_with_evidence(
        FILES[1], dict(proof_sha256=direct["sha256"], bridge=connection, metrics=metrics,
                       report_sha256=digest(RESULT), verifier_sha256=digest(HERE / "verify.py")),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(metrics, dict(identified=12180, right=6910, caps=10, no_access=4060,
              false_refusal=0, largest_false=6920, fooled=692, preserved=812, stress=105,
              transfer_worlds=203, layouts=45675, recovered=45675, contacted=20300,
              fails_b=20300, composed=6228, correct_composed=5940, wrong_composed=0,
              withheld_composed=288)))
    for evidence in (base, final):
        status = evidence["formalgen_certification"]
        require(status["accepted"] and status["lean_status"] == KERNEL, "Certification failed")
    return base, final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate both receipts")
    args = parser.parse_args()
    direct = proof()
    mechanisms = [mechanism_from_json(f) for f in FILES]
    connection = bridge(mechanisms)
    data = replay()
    evidence = seal(data, mechanisms, direct, connection)
    for name, obj in zip(NAMES, evidence, strict=True):
        path = HERE / f"evidence_{name}.json"
        if args.write:
            path.write_bytes(encode(obj))
        require(path.read_bytes() == encode(obj), f"Receipt differs: {name}")
    audit = audit_theory_directory(HERE, mechanisms)
    require(audit["strict_passed"] and audit["evidence_custody"]["valid_receipts"] == 2
            and audit["certified_chain_count"] == 1,
            (audit["strict_failures"], audit["certified_chain_count"], audit["evidence_custody"]))
    print("FormalGen strict audit passed with two receipts and one typed chain.")


if __name__ == "__main__":
    main()
