"""Kernel-check the general theorems and seal a typed two-probe example.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
import argparse
from fractions import Fraction
import re
import subprocess
import sys

from run import HERE, RESULT, digest, encode, replay, require

sys.path.insert(0, str(HERE.parents[3] / "FORMALGEN"))
from formalgen import (NumericalTestSpec, assemble_domain_chain_proof, audit_theory_directory,
                       certify_lean_source, certify_mechanism_with_evidence, find_lean_binary,
                       generate_chain_reuse_lean)
from formalgen.loader import mechanism_from_json
from formalgen.typing_and_feasibility import check_joint_feasibility, match_object_interfaces

NAMES = ("reduce", "count")
FILES = [HERE / f"discovery_{s}.mechanism.json" for s in NAMES]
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
    result = kernel((HERE / "Discovery.lean").read_text(encoding="ascii"))
    printed = {}
    for line in result.compiler_output.splitlines():
        m = re.fullmatch(r"'([^']+)' depends on axioms: \[(.*)\]", line)
        require(m, f"Unexpected compiler message: {line}")
        deps = m[2].split(", ")
        require(set(deps) <= {"propext", "Quot.sound", "Classical.choice"}, deps)
        printed[m[1]] = deps
    require(set(printed) == {"Discovery."+s for s in
            ("fiber", "license", "reduction", "law", "upper_bound", "cycle_exact", "split_zero")},
            "Dependency check missing")
    print(version, "verified seven theorem dependencies", flush=True)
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
    require(chain.reused_proof_ids == ("discovery_reduce:Discovery.reduction",
                                       "discovery_count:Discovery.law"),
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
    first, second = mechanisms
    a, b = data["exact"]["compass"]["example"]
    src = dict(button_two=a["route_id"], button_three=b["route_id"], pair_be=2)
    cut = dict(rank_two=a["rank"], rank_three=b["rank"],
               consistent_two=int(a["consistent"]), consistent_three=int(b["consistent"]))
    probs = [4*Fraction(p["probability"]) for p in (a, b)]
    require(all(p.denominator == 1 for p in probs), "Quarter witness failed")
    dest = dict(hits_two=int(probs[0]), hits_three=int(probs[1]), units=4)
    for mech, x, y in ((first, src, cut), (second, cut, dest)):
        require(dict(mech.object_map()[mech.entry_object].witness) == x and
                dict(mech.object_map()[mech.exit_object].witness) == y,
                "Witness does not encode the actual computation")
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, menu=6, probes=[a, b],
                       records_sha256=data["sha256"]["../records.jsonl"]),
        numerical_tests=checks(cut, dict(rank_two=2, consistent_two=0,
                                         rank_three=2, consistent_three=1)))
    learner, follow = data["blind"], data["followup"]
    values = dict(**dest, direct_comparisons=data["exact"]["agreements"],
                  shifted_first=learner["shifted"]["probability_matches"]["geometric"],
                  shifted_pair=follow["shifted"]["matches"], fresh_pair=follow["odd"]["matches"],
                  general_pair=follow["breadth"]["matches"],
                  reported=follow["reporting_guard"]["reported"],
                  reporting_errors=follow["reporting_guard"]["errors"],
                  underestimates=follow["breadth"]["underestimate"])
    final = certify_mechanism_with_evidence(
        FILES[1], dict(proof_sha256=direct["sha256"], bridge=connection, metrics=values,
                       report_sha256=digest(RESULT), verifier_sha256=digest(HERE / "verify.py")),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(values, dict(hits_two=0, hits_three=1, units=4,
                               direct_comparisons=444420, shifted_first=160, shifted_pair=320,
                               fresh_pair=96, general_pair=1704, underestimates=0,
                               reported=1824, reporting_errors=0)))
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
