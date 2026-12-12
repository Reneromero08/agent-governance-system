"""Kernel-check the projection and sharp bound, replay behavior and seal both witnesses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 confidence geometry and observer transfer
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

NAMES = ("project", "bound")
FILES = [HERE / f"knowability_{s}.mechanism.json" for s in NAMES]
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
    result = kernel((HERE / "Knowability.lean").read_text(encoding="ascii"))
    printed = {}
    for line in result.compiler_output.splitlines():
        m = re.fullmatch(r"'([^']+)' depends on axioms: \[(.*)\]", line)
        require(m, f"Unexpected compiler message: {line}")
        deps = m[2].split(", ")
        require(set(deps) <= {"propext", "Quot.sound", "Classical.choice"}, deps)
        printed[m[1]] = deps
    require(set(printed) == {"Knowability."+s for s in
            ("columns_checked", "catalogue", "vertices", "tails_to_moments", "restore",
             "sharp_bound", "unique_endpoints", "attained", "missing_coordinate",
             "plans_checked", "dimensions", "no_formula_decoder")},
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
    require(chain.reused_proof_ids == ("knowability_project:Knowability.tails_to_moments",
                                       "knowability_bound:Knowability.sharp_bound"),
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


def integer(q):
    require(q.denominator == 1, "Nonintegral witness")
    return int(q)


def seal(data, mechanisms, direct, connection):
    first, second = mechanisms
    case = data["geometry"]["extremal"]
    n = 12
    src = dict(denominator=n)
    for letter in ("A", "B"):
        arm = case[letter]
        for k, v in zip("uvw", arm["coverage"], strict=True):
            src[k+"_"+letter.lower()] = integer(n*Fraction(v))
        require(arm["E"] == case["A"]["E"] and arm["second"] == case["A"]["second"]
                and arm["Df"] == "3", "Mismatched parameters")
    cut = dict(denominator=n, first=integer(6*n*Fraction(case["A"]["E"])),
               second=integer(36*n*Fraction(case["A"]["second"])),
               w_a=src["w_a"], w_b=src["w_b"])
    dest = dict(observed=abs(cut["w_a"]-cut["w_b"]), bound=integer(Fraction(n, 12)))
    for mech, x, y in ((first, src, cut), (second, cut, dest)):
        require(dict(mech.object_map()[mech.entry_object].witness) == x and
                dict(mech.object_map()[mech.exit_object].witness) == y,
                "Witness differs from enumerated profiles")
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, extreme_pair=case, geometry=data["geometry"]["hull"]),
        numerical_tests=checks(cut, dict(denominator=12, first=36, second=144, w_a=3, w_b=2)))
    held = data["held_out"]
    match = held["profile_matches"]
    values = dict(**dest, buttons=data["geometry"]["probes"],
                  reversals=held["reversals"]["menus"], decisions=held["overall"]["decisions"],
                  recovered=sum(s["hull"] == data["geometry"]["hull"]
                                for s in data["training"]["sessions"].values()),
                  a_to_b=match["A_to_B"], b_to_a=match["B_to_A"],
                  shuffled_ab=match["shuffled_A_to_B"], shuffled_ba=match["shuffled_B_to_A"])
    final = certify_mechanism_with_evidence(
        FILES[1], dict(proof_sha256=direct["sha256"], bridge=connection, metrics=values,
                       report_sha256=digest(RESULT), verifier_sha256=digest(HERE / "verify.py")),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(values, dict(observed=1, bound=1, buttons=384, reversals=123,
            decisions=1536, recovered=2, a_to_b=65, b_to_a=71, shuffled_ab=9, shuffled_ba=8)))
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
