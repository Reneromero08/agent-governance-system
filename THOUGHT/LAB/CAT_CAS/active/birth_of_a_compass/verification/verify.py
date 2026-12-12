"""Bind the Compass data, direct Lean theorems and two FormalGen mechanisms.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: verify the fixed Compass evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite verification of the probe selector
"""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
import re
import subprocess
import sys

from fixture import EXP, HERE, MAPS, STATES, check_case, check_encoding, require, rows

LAB = EXP.parents[2]
sys.path.insert(0, str(LAB / "FORMALGEN"))
from formalgen import (NumericalTestSpec, assemble_domain_chain_proof,
                       audit_theory_directory, certify_lean_source,
                       certify_mechanism_with_evidence, find_lean_binary,
                       generate_chain_reuse_lean)
from formalgen.loader import mechanism_from_json
from formalgen.typing_and_feasibility import check_joint_feasibility, match_object_interfaces

FILES = [HERE / f"compass_{s}.mechanism.json" for s in ("restrict", "certify")]
KERNEL = "lean_kernel_verified"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def action(a, x):
    return tuple(x[k-1] if k > 0 else -x[-k-1] for k in a)


def inverse(a):
    back = [0]*4
    for j, k in enumerate(a, 1):
        back[abs(k)-1] = j if k > 0 else -j
    return tuple(back)


def response_classes():
    """Enumerate all target replies for each route, independently of Lean."""
    ids = {m: j for j, m in enumerate(MAPS)}
    inv = list(map(inverse, MAPS))
    return [[ids[action(z, action(a, m))] for m, z in zip(MAPS, inv)] for a in MAPS]


def replay(data, report):
    groups = response_classes()
    measured = Counter()
    yes = {}
    for state, x in enumerate(STATES):
        translated = [action(m, x) for m in MAPS]
        for q, (i, j) in enumerate(combinations(range(4), 2)):
            yes[state, q] = {k for k, v in enumerate(translated) if v[i] == v[j]}
    for row in data:
        replies = [groups[a] for a in row["routes"]]
        matching = [{k for k, v in enumerate(col) if v == b}
                    for col, b in zip(replies, row["measured"], strict=True)]
        require(row["secret_for_verification"] in set.intersection(*matching),
                "Impossible response transcript")
        if row["index"] == 47:
            survivors = sorted(matching[0] & matching[3])
            require(survivors == [49, 62], "Wrong two survivors")
            measured["surviving_maps"] = len(survivors)
            measured["be_agreement_votes"] = len(set(survivors) & yes[row["state"], 2])
        for q in range(6):
            same = yes[row["state"], q]
            # Exact zero information iff every possible reply splits in half.
            balanced = all(Counter(col[k] for k in same) ==
                           Counter(col[k] for k in range(384) if k not in same)
                           for col in replies)
            measured["balanced"] += balanced
            for h in ("1", "2"):
                outcomes = []
                for choices in combinations(matching, int(h)):
                    keep = set.intersection(*choices)
                    outcomes.append(1 if keep <= same else -1 if keep.isdisjoint(same) else 0)
                require(outcomes == [v[q] for v in row["licensed_answers"][h]],
                        "Incorrect recorded certificate")
                hits = sum(map(abs, outcomes))
                picks = row["learned_choices"][h][q]
                credit = Fraction(60 * sum(abs(outcomes[j]) for j in picks), len(picks))
                require(credit.denominator == 1, "Inexact tie weight")
                measured["credit60_" + h] += int(credit)
                measured["random_hits_" + h] += hits
                if h == "2":
                    solvable = balanced and hits > 0
                    require(solvable == (q in row["zero_information_synergy"]),
                            "Wrong balanced subset")
                    if balanced:
                        measured["balanced_solvable"] += solvable
                        measured["balanced_credit60"] += int(credit)
                        measured["balanced_random_hits"] += hits
    for h, choices in (("1", 4), ("2", 6)):
        rates = report["test"][h]["rates"]
        require(round(measured["credit60_"+h] / (1536*60), 8) == rates["learned"]
                and round(measured["random_hits_"+h] / (1536*choices), 8) == rates["random"],
                "Published rate disagrees with replay")
    return dict(measured)


def direct(name, code, expected):
    result = certify_lean_source(code, timeout_seconds=240)
    require(result.status == KERNEL and result.passed,
            f"{name}: {result.audit_errors!r}\n{result.compiler_output[:1000]}")
    printed = {}
    for line in result.compiler_output.splitlines():
        m = re.fullmatch(r"'([^']+)' (?:does not depend on any axioms|depends on axioms: \[(.*)\])", line)
        require(m, f"Unexpected Lean output: {line}")
        deps = m[2].split(", ") if m[2] else []
        require(set(deps) <= {"propext", "Quot.sound"}, f"Unexpected dependencies {deps}")
        printed[m[1]] = deps
    require(set(printed) == set(expected), f"Missing declarations in {name}")
    print(f"{name} verified, {len(printed)} dependency checks", flush=True)
    return dict(status=result.status, lean_lock_sha256=result.lock_sha256,
                sha256=result.certificate_sha256, dependencies=printed)


def checks(values, expected):
    return tuple(NumericalTestSpec(name, "Exact replay of " + name,
                                   lambda key=name: values[key], value, rel_tol=0)
                 for name, value in expected.items())


def assemble():
    lean = find_lean_binary()
    require(lean, "Lean is required. Static audit alone cannot pass.")
    version = subprocess.check_output([lean, "--version"], text=True).strip()
    require("version 4.35.0," in version, "Expected the Lab pin, Lean 4.35.0")
    print(version, flush=True)
    data = rows()
    report = json.loads((EXP / "results.json").read_bytes())
    access = json.loads((EXP / "access_results.json").read_bytes())
    require(digest(EXP / "access_records.jsonl") == access["trace_sha256"], "Access trace changed")
    for split, hits in (("two_plus_two", 930), ("one_plus_three", 761)):
        require(access[split]["all"]["rates"]["learned"] == round(hits/1024, 8),
                "Access report does not match the theorem")
    require(digest(EXP / "records.jsonl") == report["records_sha256"], "Trace hash mismatch")
    for sources in (report["sha256"], access["sha256"]):
        for file, expected in sources.items():
            root = EXP if file in {"FOLLOWUP.md", "access.py"} else LAB
            require(digest(root / file) == expected, f"Calibration source changed: {file}")
    case = (HERE / "Compass.lean").read_text()
    sweep = (HERE / "Sweep.lean").read_text()
    check_case(data[47], case)
    check_encoding(data, report, sweep)
    metrics = replay(data, report)
    print("Independent replay", metrics, flush=True)
    case_check = direct("Compass.lean", case,
                        ["Compass.global_obstruction", "Compass.reverse_answer", "Compass.undo_left"] +
                        ["Compass.Case47."+s for s in ("single_balance", "pair_exhaustive",
                         "survivors", "joint_answer", "other_pairs")])
    sweep_check = direct("Sweep.lean", sweep, ["CompassSweep."+s for s in
                         ("unsigned_count", "columns_checked", "logged_results", "beats_uniform",
                          "training_counts", "transfer_results", "paired_access", "shifted_access")])
    mechanisms = [mechanism_from_json(f) for f in FILES]
    left, right = mechanisms
    out = left.object_map()[left.exit_object]
    inp = right.object_map()[right.entry_object]
    typing = match_object_interfaces(out, inp)
    exact = check_joint_feasibility(out, inp, typing.matched_bindings)
    require(typing.all_required_filled and exact.feasible and exact.exact_rational_verified
            and not exact.omitted_nonlinear_constraints, "Unverified transfer")
    require(dict(out.witness) == dict(inp.witness) ==
            {"compass_map_lo": 49, "compass_map_hi": 62, "compass_state": 3},
            "Wrong boundary witness")
    chain = assemble_domain_chain_proof(mechanisms)
    chain_code, _ = generate_chain_reuse_lean(chain)
    chain_result = certify_lean_source(chain_code)
    require(chain_result.passed and chain_result.status == KERNEL, "Chain rejected")
    bridge = dict(chain_sha256=chain.certificate_sha256,
                  lean_lock_sha256=chain_result.lock_sha256, status=chain_result.status,
                  proof_ids=chain.reused_proof_ids, witness=chain.transfer_witnesses,
                  exact_rational=exact.exact_rational_verified)
    primary = certify_mechanism_with_evidence(
        FILES[0], dict(version=version, proof=case_check, index=47,
                       records_sha256=report["records_sha256"],
                       case47=data[47], surviving_maps=[49, 62]),
        numerical_tests=checks(metrics, {"surviving_maps": 2}))
    secondary = certify_mechanism_with_evidence(
        FILES[1], dict(version=version, proof=sweep_check, replay=metrics, bridge=bridge,
                       access_report_sha256=digest(EXP / "access_results.json"),
                       access_records_sha256=access["trace_sha256"],
                       report_sha256=digest(EXP / "results.json"),
                       records_sha256=report["records_sha256"]),
        upstream_receipt_hash=primary["receipt"]["receipt_hash"],
        numerical_tests=checks(metrics, {"be_agreement_votes": 0,
            "balanced": 190, "balanced_solvable": 181, "balanced_credit60": 10800,
            "credit60_1": 29960, "credit60_2": 91440, "random_hits_1": 718,
            "random_hits_2": 7411, "balanced_random_hits": 591}))
    for sealed in (primary, secondary):
        certification = sealed["formalgen_certification"]
        require(certification["accepted"] and certification["lean_status"] == KERNEL,
                "Domain certificate failed kernel verification")
    return mechanisms, {"evidence_restrict.json": primary, "evidence_certify.json": secondary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the sealed evidence")
    args = parser.parse_args()
    mechanisms, payload = assemble()
    for filename, obj in payload.items():
        encoded = (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        path = HERE / filename
        if args.write:
            path.write_bytes(encoded)
        require(path.read_bytes() == encoded, f"Evidence differs: {filename}")
    audit = audit_theory_directory(HERE, mechanisms)
    require(audit["strict_passed"] and audit["evidence_custody"]["valid_receipts"] == 2
            and audit["certified_chain_count"] == 1, str(audit["strict_failures"]))
    print("FormalGen passed with one typed chain and two linked receipts.")


if __name__ == "__main__":
    main()
