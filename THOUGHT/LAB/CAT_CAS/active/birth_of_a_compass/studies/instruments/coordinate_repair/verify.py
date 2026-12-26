"""Verify the four-point diagnostic, product bounds, validation and transfer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 diagnosing and repairing a failed coordinate from fresh comparisons
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
import json
import re
import subprocess
import sys

from repair import HERE, RESULT, RECORDS, digest, encode, replay
from audit_repair import EXTRA, analyze
from correction import ANCHORS, PAIRS
from device import require

sys.path.insert(0, str(HERE.parents[3] / "FORMALGEN"))
from formalgen import (NumericalTestSpec, assemble_domain_chain_proof, audit_theory_directory,
                       certify_lean_source, certify_mechanism_with_evidence, find_lean_binary,
                       generate_chain_reuse_lean)
from formalgen.loader import mechanism_from_json
from formalgen.typing_and_feasibility import check_joint_feasibility, match_object_interfaces

NAMES = ("diagnosis", "minimum")
FILES = [HERE / f"repair_{s}.mechanism.json" for s in NAMES]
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
    result = kernel((HERE / "Repair.lean").read_text(encoding="ascii"))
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
    require(set(printed) == {"Repair."+s for s in
            ("affine_square", "witness", "one_product", "add_square", "covered", "capacity",
             "four_need_one", "sixteen_need_two", "twin", "noise_bound", "wrong_mass",
             "wrong_cut", "combined_cut", "sealed_cut")},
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
    require(chain.reused_proof_ids == ("repair_diagnosis:Repair.affine_square",
                                       "repair_minimum:Repair.capacity"),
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
    counts, totals = data["results"], extra["totals"]
    original = counts["original"]["selective"]
    stable = counts["stable"]["selective"]
    maximum = max(len(p["policies"]["selective"].get("products", []))
                  for line in RECORDS.read_bytes().splitlines()
                  for p in json.loads(line)["arms"].values())
    source = dict(anchors=len(ANCHORS))
    middle = dict(faces=len(PAIRS))
    dest = dict(products=maximum)
    for mech, x, y in zip(mechanisms, (source, middle), (middle, dest), strict=True):
        require(dict(mech.object_map()[mech.entry_object].witness) == x and
                dict(mech.object_map()[mech.exit_object].witness) == y, "Witness mismatch")
    facts = dict(**source, **middle, cohort=original["devices"], twin=totals["twins"],
                 original=original["witnesses"], diagnosed=totals["diagnosed"], odd=totals["odd"],
                 tested=totals["faces"], entries=totals["point_checks"], reads=data["restoration"]["reads"],
                 packet_bytes=data["restoration"]["packet_bytes"], toggles=data["restoration"]["toggles"],
                 sensor_rows=data["restoration"]["rows"], streams=data["restoration"]["streams"])
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, metrics=facts, journal_sha256=digest(RECORDS)),
        numerical_tests=checks(facts, dict(anchors=7, faces=15, cohort=96, twin=96, original=96,
                 diagnosed=384, odd=816, tested=5760, entries=104832, reads=17741728,
                 packet_bytes=9607072, toggles=2209641, sensor_rows=24576, streams=10296)))
    fresh = data["prediction"]["original"]["delayed"]
    metrics = dict(**dest, minimum=totals["minimum"], held=totals["held_entries"],
                   distance=extra["spectrum"]["minimum"], nearest=extra["spectrum"]["multiplicity"],
                   correct=totals["correct_entries"], original=original["verified_exact"],
                   transferred=original["right"], single=original["products_1"],
                   double=counts["double"]["selective"]["products_2"], exact=totals["verified"],
                   joint=totals["joint"], wrong=stable["wrong"], unsafe=counts["all"]["selective"]["unsafe"],
                   deceptive=counts["deceptive"]["selective"]["passed"],
                   sealed=counts["sealed"]["selective"]["passed"], stop=counts["stable"]["stop"]["right"],
                   affine=counts["stable"]["affine"]["right"], wide=counts["stable"]["wide"]["right"],
                   pilot=counts["stable"]["pilot"]["right"], fit=stable["fit_samples"],
                   pilot_fit=counts["stable"]["pilot"]["fit_samples"],
                   wide_fit=counts["stable"]["wide"]["fit_samples"], validation=stable["verification_samples"],
                   readings=stable["task_readings"], chosen=fresh["task"], one=fresh["one"],
                   pairs=fresh["pairs"], devices=fresh["devices"])
    final = certify_mechanism_with_evidence(
        FILES[1], dict(proof_sha256=direct["sha256"], bridge=connection, metrics=metrics,
                       report_sha256=digest(RESULT), verifier_sha256=digest(HERE / "verify.py"),
                       audit_sha256=digest(EXTRA)),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(metrics, dict(products=2, minimum=384, held=16128,
                 distance=5, nearest=21,
                 correct=16128, original=96, transferred=96, single=96, double=96, exact=384,
                 joint=384, wrong=0, unsafe=0, deceptive=0, sealed=0, stop=96, affine=192,
                 wide=384, pilot=384, fit=3219456, pilot_fit=1744896, wide_fit=4325376,
                 validation=2064384, readings=901024, chosen=8909, one=6273,
                 pairs=12288, devices=96)))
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
