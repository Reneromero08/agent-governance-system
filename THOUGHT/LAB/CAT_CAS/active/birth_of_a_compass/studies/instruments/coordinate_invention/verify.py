"""Verify packet masking, coordinate completion, enumeration and transfer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 constructing a transferable coordinate when existing readings fail
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
import json
import re
import subprocess
import sys

from invent import HERE, RESULT, RECORDS, digest, encode, replay
from census import EXTRA, analyze
from device import TAPS, require

sys.path.insert(0, str(HERE.parents[3] / "FORMALGEN"))
from formalgen import (NumericalTestSpec, assemble_domain_chain_proof, audit_theory_directory,
                       certify_lean_source, certify_mechanism_with_evidence, find_lean_binary,
                       generate_chain_reuse_lean)
from formalgen.loader import mechanism_from_json
from formalgen.typing_and_feasibility import check_joint_feasibility, match_object_interfaces

NAMES = ("blind", "complete")
FILES = [HERE / f"coordinate_{s}.mechanism.json" for s in NAMES]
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
    result = kernel((HERE / "Coordinate.lean").read_text(encoding="ascii"))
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
    require(set(printed) == {"Coordinate."+s for s in
            ("blind", "parity_transfer", "twin_score", "hidden_factor", "sufficient",
             "affine_difference", "affine_weight", "capacity", "six_insufficient",
             "purchase_cut", "validation_cut", "fair_mass")},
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
    require(chain.reused_proof_ids == ("coordinate_blind:Coordinate.blind",
                                       "coordinate_complete:Coordinate.sufficient"),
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
    counts = data["measurement"]["all"]
    census = extra["summary"]
    source = dict(taps=sum(m.bit_count() == 1 for m in TAPS))
    hidden_sizes = {int(json.loads(line)["hidden"], 16).bit_count() for line in RECORDS.read_bytes().splitlines()}
    size, = hidden_sizes
    middle = dict(hidden=size)
    dest = dict(anchors=max(len(p["chosen"]) for p in extra["plans"]))
    for mech, x, y in zip(mechanisms, (source, middle), (middle, dest), strict=True):
        require(dict(mech.object_map()[mech.entry_object].witness) == x and
                dict(mech.object_map()[mech.exit_object].witness) == y, "Witness mismatch")
    facts = dict(**source, **middle, setups=counts["setups"], valid=counts["valid"],
                 correct_roles=counts["roles"], projections=census["projections"],
                 full=counts["full_exact"], prefix=counts["prefix_exact"],
                 shuffled=counts["shuffled_passed"], linear=counts["linear"],
                 reads=data["restoration"]["reads"], packet_bytes=data["restoration"]["packet_bytes"],
                 toggles=data["restoration"]["toggles"], sensor_rows=data["restoration"]["rows"])
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, metrics=facts, journal_sha256=digest(RECORDS)),
        numerical_tests=checks(facts, dict(taps=8, hidden=64, setups=96, valid=96,
                 correct_roles=96, projections=52992, full=96, prefix=0, shuffled=0,
                 linear=0, reads=6911590, packet_bytes=6616934, toggles=1103119, sensor_rows=24576)))
    policies = data["policies"]
    main, fresh = policies["learned"], data["prediction"]["delayed"]
    metrics = dict(**dest, completions=census["completions"], plans=census["planned"],
                   orthogonal=census["orthogonal_pairs"], opposite=census["opposite_pairs"],
                   seven=census["seven"], random_seven=census["random_seven"],
                   omitted=census["omissions"], outside=census["outside_rejected"],
                   exact=counts["exact"], accepted=counts["passed"], novel=counts["novel_correct"],
                   reserved=counts["reserved"], purchases=counts["purchases"],
                   baseline=counts["free_zero_correct"], hits=counts["hits"],
                   sealed=counts["sealed_passed"], stress=counts["stress_passed"],
                   recovered=main["right"], held=main["held"], wrong=main["wrong"],
                   unqueried=policies["free_zero"]["right"], ceiling=policies["ceiling"]["right"],
                   raw=sum(p["right"]+p["wrong"] for k, p in policies.items() if k.startswith("tap")),
                   chosen=fresh["task"], one=fresh["one"], pairs=fresh["pairs"],
                   readings=main["readings"], cost=main["cost"])
    final = certify_mechanism_with_evidence(
        FILES[1], dict(proof_sha256=direct["sha256"], bridge=connection, metrics=metrics,
                       report_sha256=digest(RESULT), verifier_sha256=digest(HERE / "verify.py"),
                       census_sha256=digest(EXTRA)),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(metrics, dict(anchors=7, completions=6240, plans=96, seven=48,
                 orthogonal=387072, opposite=3072,
                 random_seven=2527, omitted=384, outside=96, exact=190, accepted=190,
                 novel=11406, reserved=11406, purchases=767, baseline=6144, hits=281745,
                 sealed=0, stress=0, recovered=190, held=2, wrong=0, unqueried=60,
                 ceiling=192, raw=0, chosen=17430, one=12044, pairs=24064, readings=437950,
                 cost=1094805)))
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
