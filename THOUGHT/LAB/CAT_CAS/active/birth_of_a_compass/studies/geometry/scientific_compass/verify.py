"""Kernel-check the decision theorems and seal the two-level comparison.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q6, Q31, Q32 and Q34 under changing evidence requirements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
import argparse
from fractions import Fraction
import re
import subprocess
import sys

from run import HERE, RESULT, digest, encode, replay, require

from census import OUTPUT, replay_census

sys.path.insert(0, str(HERE.parents[3] / "FORMALGEN"))
from formalgen import (NumericalTestSpec, assemble_domain_chain_proof, audit_theory_directory,
                       certify_lean_source, certify_mechanism_with_evidence, find_lean_binary,
                       generate_chain_reuse_lean)
from formalgen.loader import mechanism_from_json
from formalgen.typing_and_feasibility import check_joint_feasibility, match_object_interfaces

NAMES = ("qualify", "switch")
FILES = [HERE / f"scientific_{s}.mechanism.json" for s in NAMES]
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
    result = kernel((HERE / "Scientific.lean").read_text(encoding="ascii"))
    printed = {}
    for line in result.compiler_output.splitlines():
        m = re.fullmatch(r"'([^']+)' depends on axioms: \[(.*)\]", line)
        require(m, f"Unexpected compiler message: {line}")
        deps = m[2].split(", ")
        require(set(deps) <= {"propext", "Quot.sound", "Classical.choice"}, deps)
        printed[m[1]] = deps
    require(set(printed) == {"Scientific."+s for s in
            ("switch_value", "strict_iff", "alternative_budget", "formula_prefers_ac",
             "Pilot.permutations_checked", "Pilot.signs_checked", "Pilot.reversal", "Pilot.equal_signal")},
            "Dependency check missing")
    print(version, "verified eight theorem dependencies", flush=True)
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
    require(chain.reused_proof_ids == ("scientific_qualify:Scientific.Pilot.reversal",
                                       "scientific_switch:Scientific.switch_value"),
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


def seal(data, census, mechanisms, direct, connection):
    first, second = mechanisms
    case = data["controls"]["example"]
    a, b = case["reports"][-2:]
    i, j = case["pair"]
    src = dict(sign_vectors=2**len(case["routes"][0]), port_i=i+1, port_j=j+1)
    cut = {}
    for arm in (a, b):
        for name in ("usable", "certain"):
            raw = Fraction(arm[name])*src["sign_vectors"]
            require(raw.denominator == 1, "Misscaled cube")
            cut[name+"_"+arm["arm"].lower()] = int(raw)
    low = (cut["usable_ab"], cut["usable_ac"])
    high = (cut["certain_ab"], cut["certain_ac"])
    fixed = max(x+y for x, y in zip(low, high, strict=True))
    adaptive = max(low)+max(high)
    dest = dict(fixed_best=fixed, adaptive_best=adaptive, increment=adaptive-fixed)
    for mech, x, y in ((first, src, cut), (second, cut, dest)):
        require(dict(mech.object_map()[mech.entry_object].witness) == x and
                dict(mech.object_map()[mech.exit_object].witness) == y,
                "Witness differs from the empirical computation")
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, pilot=case, partition_counts=data["controls"]["additional_partitions"]),
        numerical_tests=checks(cut, dict(usable_ab=32, usable_ac=64, certain_ab=32, certain_ac=16)))
    ten = census["ten"]
    values = dict(**dest, matching=data["matching"]["menus"], free=data["unrestricted"]["menus"],
                  sampled_reversals=sum(data[k]["stats"]["strict_conflicts"]
                                        for k in ("matching", "unrestricted")),
                  census_menus=ten["menus"], census_reversals=ten["strict_conflicts"],
                  full_budget_wins=ten["sensitivity"]["summary"]["sampler_4x"]["better"],
                  restored=data["tape"]["disturbed"]+ten["tape"]["disturbed"])
    final = certify_mechanism_with_evidence(
        FILES[1], dict(proof_sha256=direct["sha256"], bridge=connection, metrics=values,
                       report_sha256=digest(RESULT), census_sha256=digest(OUTPUT),
                       verifier_sha256=digest(HERE / "verify.py")),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(values, dict(fixed_best=80, adaptive_best=96, increment=16,
            matching=384, free=128, sampled_reversals=0, census_menus=38102085,
            census_reversals=1217952, full_budget_wins=64, restored=1536000)))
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
    census = replay_census()
    evidence = seal(data, census, mechanisms, direct, connection)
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
