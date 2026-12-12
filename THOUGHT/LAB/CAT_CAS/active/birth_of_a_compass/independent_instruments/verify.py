"""Certify the cut criterion and independent fits with linked FormalGen evidence.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 independent discovery of equivalent instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
import re
import subprocess
import sys

from run import HERE, RESULT, digest, encode, replay
from worlds import STATES, paired, require
from followup import EXTRA, extension
from evaluate_cuts import balanced, cut

sys.path.insert(0, str(HERE.parents[3] / "FORMALGEN"))
from formalgen import (NumericalTestSpec, assemble_domain_chain_proof, audit_theory_directory,
                       certify_lean_source, certify_mechanism_with_evidence, find_lean_binary,
                       generate_chain_reuse_lean)
from formalgen.loader import mechanism_from_json
from formalgen.typing_and_feasibility import check_joint_feasibility, match_object_interfaces

NAMES = ("valid", "agreement")
FILES = [HERE / f"independent_{s}.mechanism.json" for s in NAMES]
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
    result = kernel((HERE / "Independent.lean").read_text(encoding="ascii"))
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
    require(set(printed) == {"Independent."+s for s in
            ("fibers", "pairwise", "identifies", "alignment", "different",
             "reversible", "odd", "restrictions", "pair_barrier", "triple_barrier")},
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
    require(chain.reused_proof_ids == ("independent_valid:Independent.identifies",
                                       "independent_agreement:Independent.different"),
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
            "8a2e263dcf216c087b7bb88f96ba9d4e3d0caac84ff3f84a9091e0726554b6f7",
            "Design differs from registration 4ad1c9eb")
    extra = extension()
    old = [paired(x, 4) for x in STATES]
    rows, legal, degrees = balanced()
    # Check the declared predicate against actual joint signatures for every cut.
    valid = []
    for row, flag in zip(rows, legal, strict=True):
        separate = len(set(zip(old, row.tolist(), strict=True))) == len(STATES)
        require(separate == flag, "Separation mismatch")
        if separate:
            valid.append(cut(row))
    require(len(valid) == len(set(valid)), "Duplicate valid partition")
    source = dict(states=len(STATES), classes=len(set(old)))
    middle = dict(balanced=len(rows), valid=len(valid))
    dest = dict(pairs=len(valid)**2, matched=sum(a == b for a in valid for b in valid))
    for mech, x, y in zip(mechanisms, (source, middle), (middle, dest), strict=True):
        require(dict(mech.object_map()[mech.entry_object].witness) == x and
                dict(mech.object_map()[mech.exit_object].witness) == y, "Witness mismatch")
    facts = dict(**source, **middle, parity=int((legal & (degrees == 1)).sum()),
                 products=int((legal & (degrees <= 2)).sum()))
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, metrics=facts),
        numerical_tests=checks(facts, dict(states=16, classes=8, balanced=6435,
                                            valid=128, parity=8, products=64)))
    full = {arm: row["summary"]["4096"] for arm, row in data["arms"].items()}
    outcomes = {arm: d["products"]["agree"] for arm, d in full.items()}
    values = dict(**dest, **outcomes, weak_linear=full["linear"]["parity"]["agree"],
                  weak_pair=full["quadratic"]["parity"]["agree"],
                  cubic_both=full["cubic"]["products"]["both"],
                  cubic_b=full["cubic"]["real"]["hit"], swapped_both=full["swap"]["products"]["both"],
                  sealed_valid=sum(v["valid"] for v in full["sealed"].values()),
                  sensor_rows=data["sensor_rows"], old_phase_trials=data["old_phase_trials"],
                  repaired=extra["counts"]["shared_target"], aligned=extra["counts"]["aligned"],
                  baseline=extra["counts"]["products"], transforms=extra["chance"]["maps"])
    final = certify_mechanism_with_evidence(
        FILES[1], dict(proof_sha256=direct["sha256"], bridge=connection, metrics=values,
                       report_sha256=digest(RESULT), verifier_sha256=digest(HERE / "verify.py"),
                       extension_sha256=digest(EXTRA), coincidences=extra["chance"]),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(values, dict(pairs=16384, matched=128, linear=32, quadratic=32,
              cubic=0, swap=0, shuffle=0, tied=5, sealed=0, weak_linear=32, weak_pair=0,
              cubic_both=25, cubic_b=32, swapped_both=32, sealed_valid=0,
              sensor_rows=8192, old_phase_trials=2048, repaired=32, aligned=32,
              baseline=0, transforms=1344)))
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
            and audit["certified_chain_count"] == 1, audit["strict_failures"])
    print("FormalGen strict audit passed with two receipts and one typed chain.")


if __name__ == "__main__":
    main()
