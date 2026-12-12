"""Verify the fair-residual identity and crossing bound, then replay the fresh-event panels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning causal contact without exact event replay
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
import re
import subprocess
import sys

from fresh import HERE, RESULT, RECORDS, digest, encode, replay
from temporal import EXTRA, analyze
from fresh_world import require

sys.path.insert(0, str(HERE.parents[3] / "FORMALGEN"))
from formalgen import (NumericalTestSpec, assemble_domain_chain_proof, audit_theory_directory,
                       certify_lean_source, certify_mechanism_with_evidence, find_lean_binary,
                       generate_chain_reuse_lean)
from formalgen.loader import mechanism_from_json
from formalgen.typing_and_feasibility import check_joint_feasibility, match_object_interfaces

NAMES = ("balanced", "crossing")
FILES = [HERE / f"fresh_{s}.mechanism.json" for s in NAMES]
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
    result = kernel((HERE / "Fresh.lean").read_text(encoding="ascii"))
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
    require(set(printed) == {"Fresh."+s for s in
            ("cancel", "balanced", "fair_marginal", "pair_residual",
             "flat_twin", "mass_step", "crossing", "conditional_bound",
             "seven_masks", "clock_alias", "redirected")},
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
    require(chain.reused_proof_ids == ("fresh_balanced:Fresh.balanced",
                                       "fresh_crossing:Fresh.crossing"),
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
    source = dict(worlds=data["worlds"])
    middle = dict(rivals=len(data["masks"]["steady"])-1)
    dest = dict(threshold=data["threshold"])
    for mech, x, y in zip(mechanisms, (source, middle), (middle, dest), strict=True):
        require(dict(mech.object_map()[mech.entry_object].witness) == x and
                dict(mech.object_map()[mech.exit_object].witness) == y, "Witness mismatch")
    facts = dict(**source, **middle, valid=data["valid"], correct_roles=data["roles"],
                 reads=data["restoration"]["reads"], toggles=data["restoration"]["toggles"],
                 sensor_rows=data["restoration"]["rows"])
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, metrics=facts, journal_sha256=digest(RECORDS)),
        numerical_tests=checks(facts, dict(worlds=1624, rivals=7, valid=1624, correct_roles=1624,
                              reads=6051024, toggles=9074198, sensor_rows=415744)))
    primary = {k: v["128"]["mixture"] for k, v in data["summary"].items()}
    drift = data["summary"]["drifting"]
    validation = data["validation"]
    metrics = dict(**dest, steady=primary["steady"]["right"], steady_error=primary["steady"]["wrong"],
                   drifting=primary["drifting"]["right"], drift_error=primary["drifting"]["wrong"],
                   drift_cap=primary["drifting"]["withheld"], drift_level=drift["256"]["level"]["right"],
                   drift_mixture=drift["256"]["mixture"]["right"], extended=drift["512"]["mixture"]["right"],
                   flat_hold=primary["flat"]["withheld"], fixed=primary["clock_fixed"]["false_contact"],
                   random=primary["clock_random"]["false_contact"], proxy=primary["proxy"]["false_contact"],
                   disconnected=primary["disconnected"]["false_contact"],
                   fresh_steady=validation["steady"]["nonempty"]["correct"],
                   fresh_drift=validation["drifting"]["nonempty"]["correct"],
                   pairs=validation["drifting"]["nonempty"]["pairs"],
                   memory=extra["diagnostic"]["drifting"]["original"]["memory"])
    final = certify_mechanism_with_evidence(
        FILES[1], dict(proof_sha256=direct["sha256"], bridge=connection, metrics=metrics,
                       report_sha256=digest(RESULT), verifier_sha256=digest(HERE / "verify.py"),
                       temporal_sha256=digest(EXTRA)),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(metrics, dict(threshold=800, steady=1499, steady_error=2,
              drifting=871, drift_error=5, drift_cap=748, drift_level=681, drift_mixture=1349,
              extended=1579, flat_hold=1616, fixed=1508, random=11, proxy=1510, disconnected=5,
              fresh_steady=31548, fresh_drift=17585, pairs=24288, memory=1132)))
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
