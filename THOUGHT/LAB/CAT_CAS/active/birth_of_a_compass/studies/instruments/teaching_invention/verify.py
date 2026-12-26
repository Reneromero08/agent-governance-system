"""Verify cyclic thresholds, search and transfer with typed FormalGen receipts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 teaching instrument discovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
import re
import subprocess
import sys

from run import HERE, RESULT, digest, encode, replay
from ring import require
from followup import analyze
from fractions import Fraction

sys.path.insert(0, str(HERE.parents[3] / "FORMALGEN"))
from formalgen import (NumericalTestSpec, assemble_domain_chain_proof, audit_theory_directory,
                       certify_lean_source, certify_mechanism_with_evidence, find_lean_binary,
                       generate_chain_reuse_lean)
from formalgen.loader import mechanism_from_json
from formalgen.typing_and_feasibility import check_joint_feasibility, match_object_interfaces

NAMES = ("order", "search")
FILES = [HERE / f"teaching_{s}.mechanism.json" for s in NAMES]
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
    result = kernel((HERE / "Teaching.lean").read_text(encoding="ascii"))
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
    require(set(printed) == {"Teaching."+s for s in
            ("doubling", "vanishes", "last_one", "threshold", "variable_before",
             "silent_after", "measures", "sealed", "finds", "capacity", "unique_level",
             "odd_obstruction")},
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
    require(chain.reused_proof_ids == ("teaching_order:Teaching.threshold",
                                       "teaching_search:Teaching.finds"),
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
            "07e07f01dea68a9ade050f9d3a52cad55701b0ad045e70c118cc4c976c060311",
            "Protocol differs from registration 66dd7497")
    census = data["census"]["16"]
    levels = len(census["rank_counts"])
    require(census["learned_order"] == list(range(1, levels+1)), "Unexpected order")
    source = dict(width=levels+1, tables=census["tables"])
    middle = dict(tables=census["tables"], levels=levels)
    dest = dict(solved=census["hits"], budget=levels.bit_length())
    for mech, x, y in zip(mechanisms, (source, middle), (middle, dest), strict=True):
        require(dict(mech.object_map()[mech.entry_object].witness) == x and
                dict(mech.object_map()[mech.exit_object].witness) == y, "Witness mismatch")
    facts = dict(**middle, masks=census["masks"], comparisons=census["comparisons"],
                 best_fixed=census["best_fixed"], small=data["census"]["8"]["hits"])
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, metrics=facts, training=data["sha256"]["lesson.json"]),
        numerical_tests=checks(facts, dict(tables=65534, levels=15, masks=32767,
                comparisons=2147352578, best_fixed=32768, small=254)))
    extra = analyze(data)
    arms = data["arms"]

    def score(group, policy):
        n = sum(Fraction(a["credit"][policy]) for a in arms.values() if a["group"] == group)
        require(n.denominator == 1, "Expected integral total credit")
        return int(n)

    values = dict(**dest, instruction=data["message"], restored=data["restored"],
                  phases=data["phases"], errors=sum(a["errors"] for a in arms.values()),
                  controlled=score("balanced", "taught"), untaught=score("balanced", "untaught"),
                  active=score("balanced", "active"), algebra=score("balanced", "algebra"),
                  flipped=score("balanced", "flipped"), previous=score("balanced", "legacy"),
                  uniform=score("uniform", "taught"), uniform_active=score("uniform", "active"),
                  uniform_algebra=score("uniform", "algebra"), sealed=score("sealed", "taught"),
                  same=sum(e["same_policy_devices"] for e in extra["direction"].values()),
                  impossible_twelve=extra["coverage"]["12"]["impossible"],
                  cube_edges=extra["cubes"]["16"]["edges"],
                  legal_edges=extra["cubes"]["16"]["admissible_edges"])
    final = certify_mechanism_with_evidence(
        FILES[1], dict(proof_sha256=direct["sha256"], bridge=connection, metrics=values,
                       report_sha256=digest(RESULT), verifier_sha256=digest(HERE / "verify.py"),
                       followup=extra, followup_sha256=digest(HERE / "followup.py"),
                       decoder_sha256=digest(HERE.parent / "blind_geometry" / "blind.py")),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(values, dict(solved=65534, budget=4, instruction=13,
            restored=3701184, phases=34076, errors=0, controlled=368, untaught=192,
            active=192, algebra=368, flipped=16, previous=72, uniform=128,
            uniform_active=80, uniform_algebra=128, sealed=0, same=496, impossible_twelve=510,
            cube_edges=32, legal_edges=28)))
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
