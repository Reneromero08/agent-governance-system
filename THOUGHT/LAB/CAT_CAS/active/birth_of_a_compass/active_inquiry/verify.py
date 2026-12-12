"""Verify the six-point span and decision criterion with linked FormalGen receipts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing a discriminating experiment and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
import re
import subprocess
import sys

from itertools import product

from run import HERE, RESULT, RECORDS, digest, encode, replay
from twins import TWIN_REPORT, check_twins
from apparatus import STATES, require

sys.path.insert(0, str(HERE.parents[3] / "FORMALGEN"))
from formalgen import (NumericalTestSpec, assemble_domain_chain_proof, audit_theory_directory,
                       certify_lean_source, certify_mechanism_with_evidence, find_lean_binary,
                       generate_chain_reuse_lean)
from formalgen.loader import mechanism_from_json
from formalgen.typing_and_feasibility import check_joint_feasibility, match_object_interfaces

NAMES = ("span", "separates")
FILES = [HERE / f"inquiry_{s}.mechanism.json" for s in NAMES]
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
    result = kernel((HERE / "Inquiry.lean").read_text(encoding="ascii"))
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
    require(set(printed) == {"Inquiry."+s for s in
            ("linear", "repair", "span", "separates", "choose", "twins", "no_certainty")},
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
    require(chain.reused_proof_ids == ("inquiry_span:Inquiry.span",
                                       "inquiry_separates:Inquiry.separates"),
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
            "2f3a054c866959618f7e445f2b1cbbac81f48e76b345780ddc91debe06f3661f",
            "Design differs from registration 2604335e")
    twins = check_twins()
    census = data["population"]
    even = {x for x in STATES if x.bit_count() % 2 == 0}
    for drop in sorted(even):
        seen = even - {drop, 15-drop}
        generated = {a ^ b ^ c for a, b, c in product(seen, repeat=3)}
        require(generated == even, "Missing even point")
    source = dict(observed=len(seen))
    middle = dict(inside=len(generated), outside=len(STATES)-len(generated))
    dest = {k: census[k] for k in ("marked_useful", "marked_null")}
    for mech, x, y in zip(mechanisms, (source, middle), (middle, dest), strict=True):
        require(dict(mech.object_map()[mech.entry_object].witness) == x and
                dict(mech.object_map()[mech.exit_object].witness) == y, "Witness mismatch")
    facts = dict(**source, **middle, menus=census["menus"], aliases=census["aliases"])
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, metrics=facts),
        numerical_tests=checks(facts, dict(observed=6, inside=8, outside=8, menus=128, aliases=7)))
    primary = data["outcomes"][str(data["primary"])]
    values = dict(**dest, **data["selection"], primary=data["primary"],
                  correct=primary["compass"]["recovered"], random_twice=2*primary["uniform"]["recovered"],
                  shuffled=primary["shuffled"]["recovered"], transfer=primary["compass"]["transfer"],
                  unique_errors=data["outcomes"]["2"]["compass"]["wrong_unique"],
                  maps=twins["maps"], pairs=twins["twin_pairs"],
                  sensor_rows=data["sensor_rows"], old_phase_trials=data["old_phase_trials"])
    final = certify_mechanism_with_evidence(
        FILES[1], dict(proof_sha256=direct["sha256"], bridge=connection, metrics=values,
                       report_sha256=digest(RESULT), verifier_sha256=digest(HERE / "verify.py"),
                       journal_sha256=digest(RECORDS), posthoc_sha256=digest(TWIN_REPORT)),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(values, dict(marked_useful=896, marked_null=0, worlds=256,
              request=256, accepted=256, refused=256, same_rank=256, far=122, primary=32,
              correct=256, random_twice=385, shuffled=134, transfer=256, unique_errors=29,
              maps=1344, pairs=672, sensor_rows=65536, old_phase_trials=16384)))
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
