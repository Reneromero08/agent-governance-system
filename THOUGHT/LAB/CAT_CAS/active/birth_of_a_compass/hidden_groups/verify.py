"""Verify the pulse equivalence, exclusion proof and blind replay in FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discovering which readings can calibrate one another
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
import re
import subprocess
import sys

from run import HERE, RESULT, RECORDS, digest, encode, replay
from certificates import EXTRA, check_certificates
from laboratory import require

sys.path.insert(0, str(HERE.parents[3] / "FORMALGEN"))
from formalgen import (NumericalTestSpec, assemble_domain_chain_proof, audit_theory_directory,
                       certify_lean_source, certify_mechanism_with_evidence, find_lean_binary,
                       generate_chain_reuse_lean)
from formalgen.loader import mechanism_from_json
from formalgen.typing_and_feasibility import check_joint_feasibility, match_object_interfaces

NAMES = ("compatible_iff", "negative")
FILES = [HERE / f"hidden_{s}.mechanism.json" for s in NAMES]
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
    result = kernel((HERE / "Hidden.lean").read_text(encoding="ascii"))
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
    require(set(printed) == {"Hidden."+s for s in
            ("cancel", "normalized", "compatible_iff", "negative", "cannot_separate",
             "singleton", "matched", "correct")},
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
    require(chain.reused_proof_ids == ("hidden_compatible_iff:Hidden.compatible_iff",
                                       "hidden_negative:Hidden.negative"),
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
            "f763365fde6502d314011f1a81cbb24e4c481c2937e572fe2aa1c736fe1dfd5b",
            "Design differs from registration d820f68b")
    extra = check_certificates()
    summary = data["summary"]
    all_runs = summary["all"]
    main = all_runs["pulse12"]
    possible = summary["mixed"]["pulse12"]
    ambiguous = summary["pure"]["pulse12"]
    source = dict(worlds=main["n"])
    middle = dict(admitted=main["true_in_family"], linked=main["linked"])
    dest = dict(certified=extra["negatives"], false_refusals=possible["reasons"].get("no_link", 0))
    require(middle["linked"] + dest["certified"] == source["worlds"], "Incomplete census")
    for mech, x, y in zip(mechanisms, (source, middle), (middle, dest), strict=True):
        require(dict(mech.object_map()[mech.entry_object].witness) == x and
                dict(mech.object_map()[mech.exit_object].witness) == y, "Witness mismatch")
    facts = dict(**source, **middle, fits=data["classified"], partitions=data["static"]["partitions"],
                 static_ambiguity=data["static"]["ambiguous"], exact=main["exact"],
                 collisions=len(extra["collisions"]), cells=data["pulse_cells"])
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, metrics=facts, posthoc_sha256=digest(EXTRA)),
        numerical_tests=checks(facts, dict(worlds=812, admitted=812, linked=693, fits=812,
                                           partitions=203, static_ambiguity=64, exact=810,
                                           collisions=2, cells=116928)))
    metrics = dict(**dest, detected=main["classification"], real_links=main["true_links"],
                   solvable=possible["n"], answered=possible["correct"], wrong=possible["wrong"],
                   cap=possible["reasons"]["cap"], pure=ambiguous["n"],
                   lucky=ambiguous["correct"], independent=all_runs["independent"]["withheld"],
                   permuted_wrong=all_runs["permuted"]["wrong"], assume_wrong=all_runs["assume"]["wrong"],
                   noisy_truth=all_runs["noisy"]["true_in_family"], saved=extra["saved"],
                   sensor_rows=data["sensor_rows"], old_phase_trials=data["old_phase_trials"])
    final = certify_mechanism_with_evidence(
        FILES[1], dict(proof_sha256=direct["sha256"], bridge=connection, metrics=metrics,
                       report_sha256=digest(RESULT), verifier_sha256=digest(HERE / "verify.py"),
                       journal_sha256=digest(RECORDS)),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(metrics, dict(certified=119, false_refusals=0, detected=811,
              real_links=692, solvable=692, answered=606, wrong=0, cap=86, pure=120, lucky=1,
              independent=810, permuted_wrong=220, assume_wrong=307, noisy_truth=278,
              saved=5424, sensor_rows=207872, old_phase_trials=51968)))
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
