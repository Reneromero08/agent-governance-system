"""Verify expansion and challenge bounds and replay the complete paired experiment.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing when to widen the time search using paid observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
import re
import subprocess
import sys

from range_policy import groups
from expand import HERE, RESULT, RECORDS, digest, encode, replay
from work import EXTRA, analyze
from range_world import require

sys.path.insert(0, str(HERE.parents[3] / "FORMALGEN"))
from formalgen import (NumericalTestSpec, assemble_domain_chain_proof, audit_theory_directory,
                       certify_lean_source, certify_mechanism_with_evidence, find_lean_binary,
                       generate_chain_reuse_lean)
from formalgen.loader import mechanism_from_json
from formalgen.typing_and_feasibility import check_joint_feasibility, match_object_interfaces

NAMES = ("gate", "challenge")
FILES = [HERE / f"expansion_{s}.mechanism.json" for s in NAMES]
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
    result = kernel((HERE / "Expansion.lean").read_text(encoding="ascii"))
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
    require(set(printed) == {"Expansion."+s for s in
            ("fresh_root", "fair_xor", "random_mask", "event_counts", "repeat_floor",
             "limit", "root_bound", "gate_bound", "fair_bound", "shorter_bound",
             "weighted", "pool", "shared_budget")},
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
    require(chain.reused_proof_ids == ("expansion_gate:Expansion.gate_bound",
                                       "expansion_challenge:Expansion.shared_budget"),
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
    source = dict(predictors=8*(len(groups(1))+len(groups(2))))
    middle = dict(gate=data["thresholds"][0])
    dest = dict(verify=data["thresholds"][2])
    for mech, x, y in zip(mechanisms, (source, middle), (middle, dest), strict=True):
        require(dict(mech.object_map()[mech.entry_object].witness) == x and
                dict(mech.object_map()[mech.exit_object].witness) == y, "Witness mismatch")
    facts = dict(**source, **middle, setups=data["setups"], valid=data["valid"],
                 correct_roles=data["roles"], reads=data["restoration"]["reads"],
                 toggles=data["restoration"]["toggles"], sensor_rows=data["restoration"]["rows"])
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, metrics=facts, journal_sha256=digest(RECORDS)),
        numerical_tests=checks(facts, dict(predictors=688, gate=137600, setups=1024, valid=1024,
                  correct_roles=1024, reads=13408582, toggles=20112866, sensor_rows=262144)))
    totals = data["summary"]
    main = {k: v["adaptive"] for k, v in totals.items()}
    long, overall = main["long"], main["all"]
    fresh = data["validation"]["long"]
    metrics = dict(**dest, screen=data["thresholds"][1], recovered=long["right"],
                   wrong=overall["wrong"], opened=long["expanded"], held=long["held"],
                   near=main["near"]["expanded"], flat=main["flat"]["expanded"],
                   changing=main["long_changing"]["right"], first=long["first_contains_truth"],
                   fixed=totals["long"]["wide"]["right"], fallback=totals["long"]["fallback"]["right"],
                   corrected=overall["corrected"], selected=fresh["selected"], chosen=fresh["chosen"],
                   one=fresh["one"], pairs=fresh["pairs"], readings=overall["total"]["readings"],
                   work=overall["total"]["word_passes"], reuse=extra["totals"]["adaptive"])
    final = certify_mechanism_with_evidence(
        FILES[1], dict(proof_sha256=direct["sha256"], bridge=connection, metrics=metrics,
                       report_sha256=digest(RESULT), verifier_sha256=digest(HERE / "verify.py"),
                       work_sha256=digest(EXTRA)),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(metrics, dict(verify=400, screen=409600, recovered=1973,
                 wrong=0, opened=1982, held=75, near=0, flat=0, changing=991, first=1946,
                 fixed=2047, fallback=2047, corrected=42, selected=1973, chosen=182881,
                 one=126694, pairs=252544, readings=9620164, work=243496742, reuse=164332838)))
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
