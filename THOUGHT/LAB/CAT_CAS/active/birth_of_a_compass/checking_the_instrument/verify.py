"""Verify the intervention code, exclusion argument and the two independent replays.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 testing the assumptions behind a refusal
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
import re
import subprocess
import sys

from run import HERE, RESULT, RECORDS, digest, encode, replay
from prefix import HOLDOUT, REPORT, check_prefix
from bench import require

sys.path.insert(0, str(HERE.parents[3] / "FORMALGEN"))
from formalgen import (NumericalTestSpec, assemble_domain_chain_proof, audit_theory_directory,
                       certify_lean_source, certify_mechanism_with_evidence, find_lean_binary,
                       generate_chain_reuse_lean)
from formalgen.loader import mechanism_from_json
from formalgen.typing_and_feasibility import check_joint_feasibility, match_object_interfaces

NAMES = ("unique_response", "exclusion")
FILES = [HERE / f"audit_{s}.mechanism.json" for s in NAMES]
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
    result = kernel((HERE / "Audit.lean").read_text(encoding="ascii"))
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
    require(set(printed) == {"Audit."+s for s in
            ("bit_triangle", "triangle", "separated", "unique_response", "bit_symm",
             "symm", "unique_links", "subset", "prefix_safe", "exclusion",
             "split_pure", "same_observation", "limit")},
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
    require(chain.reused_proof_ids == ("audit_unique_response:Audit.unique_response",
                                       "audit_exclusion:Audit.exclusion"),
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
    follow = check_prefix()
    working = data["audits"]["working"]["counts"]
    source = dict(worlds=data["n"])
    middle = dict(retained=working["truth_survives"])
    dest = dict(usable=working["link"], excluded=working["no_link"])
    require(sum(dest.values()) == working["correct"] == source["worlds"], "Incomplete audit")
    for mech, x, y in zip(mechanisms, (source, middle), (middle, dest), strict=True):
        require(dict(mech.object_map()[mech.entry_object].witness) == x and
                dict(mech.object_map()[mech.exit_object].witness) == y, "Witness mismatch")
    facts = dict(**source, **middle, classified=data["classified"], twins=data["twins"],
                 opposed=data["opposed"], disconnected=data["audits"]["disconnected"]["counts"]["invalid"],
                 toggles=data["restoration"]["toggles"], pulse_cells=data["restoration"]["pulse_cells"])
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, metrics=facts, journal_sha256=digest(RECORDS)),
        numerical_tests=checks(facts, dict(worlds=812, retained=812, classified=812, twins=812,
                               opposed=692, disconnected=812, toggles=19488, pulse_cells=350784)))
    noisy = data["panels"]["noisy"]
    fresh = follow["fresh"]
    checks_new = fresh["checks"]
    metrics = dict(**dest, caught=noisy["review"]["false_refusal"]["refuted"],
                   alarms=noisy["review"]["valid_refusal"].get("refuted", 0),
                   repaired=noisy["rescue"]["right"], exhausted=noisy["rescue"]["withheld"],
                   permuted=data["panels"]["permuted"]["review"]["false_link"]["refuted"],
                   fooled=data["audits"]["common"]["counts"]["false_refusal"],
                   alone=data["alone"]["all"]["right"], fresh=fresh["n"], missed=fresh["missed"],
                   old=fresh["rescue"]["original"]["right"], short=fresh["rescue"]["shorter"]["right"],
                   early=fresh["comparison"]["early"]["right"],
                   early_wrong=fresh["comparison"]["early"]["wrong"],
                   early_refused=fresh["comparison"]["early"]["reasons"]["no_link"],
                   retained_new=checks_new["working"]["truth_survives"],
                   cost=checks_new["working"]["total_cost"],
                   stress_errors=checks_new["unbounded"]["false_link"])
    final = certify_mechanism_with_evidence(
        FILES[1], dict(proof_sha256=direct["sha256"], bridge=connection, metrics=metrics,
                       report_sha256=digest(RESULT), verifier_sha256=digest(HERE / "verify.py"),
                       followup_sha256=digest(REPORT), holdout_sha256=digest(HOLDOUT)),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(metrics, dict(usable=692, excluded=120, caught=141, alarms=0,
              repaired=33, exhausted=108, permuted=513, fooled=692, alone=683, fresh=812,
              missed=155, old=37, short=97, early=692, early_wrong=0, early_refused=120,
              retained_new=812, cost=26706, stress_errors=3)))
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
