"""Bind the exact action switch and sampled transfer to linked FormalGen evidence.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 cross-objective prediction and control
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
import re
import subprocess
import sys

from run import HERE, RESULT, digest, encode, replay
from apparatus import STATES, require

sys.path.insert(0, str(HERE.parents[3] / "FORMALGEN"))
from formalgen import (NumericalTestSpec, assemble_domain_chain_proof, audit_theory_directory,
                       certify_lean_source, certify_mechanism_with_evidence, find_lean_binary,
                       generate_chain_reuse_lean)
from formalgen.loader import mechanism_from_json
from formalgen.typing_and_feasibility import check_joint_feasibility, match_object_interfaces

NAMES = ("one", "persistent")
FILES = [HERE / f"objective_{s}.mechanism.json" for s in NAMES]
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
    result = kernel((HERE / "Objectives.lean").read_text(encoding="ascii"))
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
    require(set(printed) == {"Objectives."+s for s in
            ("one", "criterion", "grows", "persistent", "disabled",
             "alias_cut", "anchor", "transfer", "passive_gap")},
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
    require(chain.reused_proof_ids == ("objective_one:Objectives.one",
                                       "objective_persistent:Objectives.persistent"),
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
            "55bac008660a2bce3e002b3e41c5eb6ecfcf1294160d885a54e12a75e7e1d4da",
            "Design differs from registration 708045f0")
    census = data["population"]
    exact = census["horizons"]
    counts = dict(states=len(STATES), goals=census["goals"])
    source = dict(**counts, coordinates=(len(STATES)-1).bit_length())
    middle = dict(**counts, mismatches=exact["1"]["mismatches_per_goal"]["15"])
    dest = dict(**counts, mismatches=exact["2"]["mismatches_per_goal"]["15"])
    for mech, x, y in zip(mechanisms, (source, middle), (middle, dest), strict=True):
        require(dict(mech.object_map()[mech.entry_object].witness) == x and
                dict(mech.object_map()[mech.exit_object].witness) == y, "Witness mismatch")
    facts = dict(**middle, partitions=census["partitions"], saturating=census["saturating"],
                 h1_matches=exact["1"]["matched"], h1_full=exact["1"]["by_actuator"]["15"])
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, metrics=facts),
        numerical_tests=checks(facts, dict(states=16, goals=16, mismatches=4,
                                            partitions=32767, saturating=1,
                                            h1_matches=96, h1_full=0)))
    summary = data["summary"]
    values = dict(**dest, **{arm: row["agree"] for arm, row in summary.items()},
                  h2_matches=exact["2"]["matched"], h4_matches=exact["4"]["matched"],
                  h8_matches=exact["8"]["matched"], off_full=exact["4"]["by_actuator"]["14"],
                  seen=summary["even"]["train_agree"], reversed_starts=summary["even"]["test_errors"],
                  reversed_runs=summary["even"]["reversed_on_test"],
                  sensor_rows=data["sensor_rows"], old_phase_trials=data["old_phase_trials"])
    final = certify_mechanism_with_evidence(
        FILES[1], dict(proof_sha256=direct["sha256"], bridge=connection, metrics=values,
                       report_sha256=digest(RESULT), verifier_sha256=digest(HERE / "verify.py")),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(values, dict(states=16, goals=16, mismatches=0, h1=0, h2=31,
              h4=32, h8=32, disabled=0, shuffled=4, even=17, anchor=32, h2_matches=128,
              h4_matches=128, h8_matches=128, off_full=0, seen=32, reversed_starts=90,
              reversed_runs=15, sensor_rows=8192, old_phase_trials=2048)))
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
