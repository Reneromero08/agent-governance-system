"""Verify the group reversal criterion and link the Compass and finite census evidence.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 instrument calibration and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
import re
import subprocess
import sys

from run import HERE, RESULT, RECORDS, digest, encode, replay
from groups import EXTRA, check_groups
from panels import require

sys.path.insert(0, str(HERE.parents[3] / "FORMALGEN"))
from formalgen import (NumericalTestSpec, assemble_domain_chain_proof, audit_theory_directory,
                       certify_lean_source, certify_mechanism_with_evidence, find_lean_binary,
                       generate_chain_reuse_lean)
from formalgen.loader import mechanism_from_json
from formalgen.typing_and_feasibility import check_joint_feasibility, match_object_interfaces

NAMES = ("mimic", "criterion")
FILES = [HERE / f"calibration_{s}.mechanism.json" for s in NAMES]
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
    result = kernel((HERE / "Calibration.lean").read_text(encoding="ascii"))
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
    require(set(printed) == {"Calibration."+s for s in
            ("correct", "same_signal", "mimic", "witness", "criterion",
             "same_history", "guard_limit")},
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
    require(chain.reused_proof_ids == ("calibration_mimic:Calibration.mimic",
                                       "calibration_criterion:Calibration.criterion"),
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
    require(data["sha256"]["PROTOCOL.md"] ==
            "aaaec8598f69991e12d2dfbca3ba52d3c910ddeaf469eca8d1db294700312ad8",
            "Design differs from registration 32e27fd3")
    groups = check_groups()
    source = dict(cases=groups["cases"])
    middle = dict(ambiguous=sum(r["ambiguous"] for r in groups["rows"]))
    dest = dict(identifiable=groups["identifiable"])
    require(source["cases"] == middle["ambiguous"]+dest["identifiable"], "Incomplete census")
    for mech, x, y in zip(mechanisms, (source, middle), (middle, dest), strict=True):
        require(dict(mech.object_map()[mech.entry_object].witness) == x and
                dict(mech.object_map()[mech.exit_object].witness) == y, "Witness mismatch")
    families = data["orientation"]["families"]
    facts = dict(**source, **middle, full_ambiguities=families["unrestricted"]["diagnose"]["ambiguous"],
                 paired_ambiguities=families["same_on_new"]["new"]["ambiguous"])
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, metrics=facts, posthoc_sha256=digest(EXTRA)),
        numerical_tests=checks(facts, dict(cases=888932, ambiguous=171756, full_ambiguities=8,
                                            paired_ambiguities=0)))
    s = data["summary"]
    metrics = dict(**dest, worlds=data["n"], aligned=data["aligned"], coupled=data["coupled"],
                   clean=s["0"]["familiar"]["correct"], global_fix=s["7"]["familiar"]["correct"],
                   old_wrong=s["6"]["familiar"]["wrong"], new_fix=s["6"]["new"]["correct"],
                   observations=s["6"]["new"]["observations"],
                   diagnosed=s["6"]["diagnose"]["both_correct"], conflict=s["6"]["guard"]["withheld"],
                   failed_guard=s["4"]["guard"]["wrong"], shuffled=s["shuffle"]["new"]["withheld"],
                   query_shuffle=s["shuffle_q"]["new"]["withheld"],
                   sensor_rows=data["sensor_rows"], old_phase_trials=data["old_phase_trials"])
    final = certify_mechanism_with_evidence(
        FILES[1], dict(proof_sha256=direct["sha256"], bridge=connection, metrics=metrics,
                       report_sha256=digest(RESULT), verifier_sha256=digest(HERE / "verify.py"),
                       journal_sha256=digest(RECORDS)),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(metrics, dict(identifiable=717176, worlds=512, aligned=512,
              coupled=196608, clean=512, global_fix=512, old_wrong=512, new_fix=512,
              observations=22427, diagnosed=512, conflict=512, failed_guard=512, shuffled=512,
              query_shuffle=507, sensor_rows=131072, old_phase_trials=32768)))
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
