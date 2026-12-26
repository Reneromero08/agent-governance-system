"""Verify constructive parity witnesses, balance, independent checks and transfer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 growing a coordinate language from witnessed contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
import re
import subprocess
import sys

from grow import HERE, RESULT, RECORDS, digest, encode, replay
from census import EXTRA, analyze
from language import BASE
from device import require

sys.path.insert(0, str(HERE.parents[3] / "FORMALGEN"))
from formalgen import (NumericalTestSpec, assemble_domain_chain_proof, audit_theory_directory,
                       certify_lean_source, certify_mechanism_with_evidence, find_lean_binary,
                       generate_chain_reuse_lean)
from formalgen.loader import mechanism_from_json
from formalgen.typing_and_feasibility import check_joint_feasibility, match_object_interfaces

NAMES = ("witness", "ambiguity")
FILES = [HERE / f"growth_{s}.mechanism.json" for s in NAMES]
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
    result = kernel((HERE / "Growth.lean").read_text(encoding="ascii"))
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
    require(set(printed) == {"Growth."+s for s in
            ("add_parity", "restrict", "even_span", "obstruction", "new_feature",
             "balance_parity", "face", "free_bits", "balanced_count", "forced", "opposite")},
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
    require(chain.reused_proof_ids == ("growth_witness:Growth.obstruction",
                                       "growth_ambiguity:Growth.balanced_count"),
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
    counts, c = data["results"], extra["totals"]
    stable, sample = counts["stable"], extra["example"]
    source = dict(features=len(BASE))
    middle = dict(observed=64-len(sample["places"]))
    dest = dict(alternatives=sample["completions"])
    for mech, x, y in zip(mechanisms, (source, middle), (middle, dest), strict=True):
        require(dict(mech.object_map()[mech.entry_object].witness) == x and
                dict(mech.object_map()[mech.exit_object].witness) == y, "Witness mismatch")
    full, early = stable["full"], stable["early"]
    facts = dict(**source, **middle, stable=c["stable"], witnesses=c["witnesses"],
                 masks=c["archive_masks"], expanded=full["expanded"], correct=full["correct_order"],
                 exact=full["exact"], wrong_votes=full["wrong_votes"], search=full["search_sets"],
                 total_features=full["features"], terms=full["terms"], positions=c["positions"],
                 reads=data["restoration"]["reads"], packet_bytes=data["restoration"]["packet_bytes"],
                 toggles=data["restoration"]["toggles"], sensor_rows=data["restoration"]["rows"],
                 streams=data["restoration"]["streams"])
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, metrics=facts, journal_sha256=digest(RECORDS)),
        numerical_tests=checks(facts, dict(features=22, observed=48, stable=672, witnesses=13645,
                 masks=11, expanded=480, correct=672, exact=672, wrong_votes=0, search=218759,
                 total_features=28429, terms=10445, positions=43008, reads=40308982,
                 packet_bytes=21434614, toggles=3843024, sensor_rows=24576, streams=12888)))
    fresh = data["prediction"]["stable"]["delayed"]
    metrics = dict(**dest, half=min(sample["ones_per_position"]), swaps=c["same_order_swaps"],
                   original_five=c["native_ambiguous_five"], alternatives_seen=c["balanced_alternatives"],
                   early_order=c["early_order"], early_exact=c["early_correct"],
                   new_early=counts["fresh"]["early"]["exact"], forecast_pairs=c["forecast_pairs"],
                   forecast_hits=c["forecast_hits"], inferred=c["inferred"], joint=c["right"],
                   native=counts["native"]["full"]["right"], scrambled=counts["scrambled"]["full"]["right"],
                   fixed=stable["fixed"]["right"], wide=stable["wide"]["right"],
                   balanced=stable["balance"]["right"], withheld=c["sealed_held"],
                   old=early["unchanged_correct"], early=early["novel_correct"], entries=early["novel"],
                   verified=full["verified"], unsafe=full["unsafe"], discovery=full["fit_samples"],
                   validation=full["validation_samples"], readings=full["task_readings"],
                   task=fresh["task"], one=fresh["one"], pairs=fresh["pairs"])
    final = certify_mechanism_with_evidence(
        FILES[1], dict(proof_sha256=direct["sha256"], bridge=connection, metrics=metrics,
                       report_sha256=digest(RESULT), verifier_sha256=digest(HERE / "verify.py"),
                       census_sha256=digest(EXTRA)),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(metrics, dict(alternatives=12870, half=6435, swaps=220,
                 original_five=75, alternatives_seen=669, early_order=590, early_exact=188,
                 new_early=0, forecast_pairs=85888, forecast_hits=62187, inferred=4002, joint=671,
                 native=96, scrambled=96, fixed=191, wide=671, balanced=671, withheld=96, old=9791,
                 early=7496, entries=10752, verified=671, unsafe=0, discovery=11010048,
                 validation=5505024, readings=1554678, task=61543, one=42499, pairs=84992)))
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
