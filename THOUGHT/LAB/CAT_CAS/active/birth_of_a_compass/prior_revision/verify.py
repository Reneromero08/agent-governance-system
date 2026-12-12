"""Verify the learning arithmetic, matched histories, measurement and independent replay.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 testing and revising learned preferences across equivalent sensor fits
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
import re
import subprocess
import sys

from revision import HERE, RESULT, RECORDS, digest, encode, replay
from crosscheck import EXTRA, analyze
from beliefs import BASE, mix
from shift_world import require

sys.path.insert(0, str(HERE.parents[3] / "FORMALGEN"))
from formalgen import (NumericalTestSpec, assemble_domain_chain_proof, audit_theory_directory,
                       certify_lean_source, certify_mechanism_with_evidence, find_lean_binary,
                       generate_chain_reuse_lean)
from formalgen.loader import mechanism_from_json
from formalgen.typing_and_feasibility import check_joint_feasibility, match_object_interfaces

NAMES = ("update", "matched")
FILES = [HERE / f"prior_{s}.mechanism.json" for s in NAMES]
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
    result = kernel((HERE / "Prior.lean").read_text(encoding="ascii"))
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
    require(set(printed) == {"Prior."+s for s in
            ("refresh_mass", "refresh_share", "likelihood", "gain", "matched_step",
             "matched_history", "paired_error", "one_wrong", "uniform_hit")},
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
    require(chain.reused_proof_ids == ("prior_update:Prior.refresh_mass",
                                       "prior_matched:Prior.matched_step"),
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
    c, restoration = extra["totals"], data["restoration"]
    scores, rates, timing = data["scores"], data["comparisons"], data["timings"]
    interval, adaptive = scores["switch_B"], timing["adaptive"]
    source = dict(mass=sum(BASE))
    middle = dict(factor=sum(mix(BASE))//sum(BASE))
    dest = dict(differences_per_sensor=len(extra["example"]["flipped"]))
    for mech, x, y in zip(mechanisms, (source, middle), (middle, dest), strict=True):
        require(dict(mech.object_map()[mech.entry_object].witness) == x and
                dict(mech.object_map()[mech.exit_object].witness) == y, "Witness mismatch")
    facts = dict(**source, **middle, sensors=c["sensors"], completions=c["degree_five"],
                 train=c["training"], evaluation=c["evaluation"], purchases=c["bought"],
                 public=c["public"], reads=restoration["reads"], loans=restoration["packet_bytes"],
                 streams=restoration["streams"], rows=restoration["rows"], toggles=restoration["toggles"],
                 score_rows=c["score_rows"], trained=rates["trained"], wins=rates["beats_frozen"],
                 wins_random=rates["beats_random"], acquired=adaptive["acquire_b"]["events"],
                 recovered=adaptive["recover_a"]["events"], fallback=adaptive["fallback"]["events"],
                 false_drops=adaptive["false_drop"]["events"], drop_median=adaptive["drop_a"]["median"],
                 learn_median=adaptive["acquire_b"]["median"], return_median=adaptive["recover_a"]["median"],
                 loss=interval["adaptive"]["loss_scaled"], frozen=interval["frozen"]["loss_scaled"],
                 cumulative=interval["cumulative"]["loss_scaled"], random=interval["random"]["loss_scaled"],
                 changed=interval["adaptive"]["changed"], correct=interval["adaptive"]["changed_correct"],
                 confident_errors=interval["adaptive"]["confident_wrong"],
                 first_errors=scores["first_B"]["adaptive"]["confident_wrong"])
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, metrics=facts, journal_sha256=digest(RECORDS)),
        numerical_tests=checks(facts, dict(mass=128, factor=4096, sensors=1536, completions=147456,
            train=256, evaluation=1280, purchases=20480, public=73728, reads=50331648, loans=50331648,
            streams=4704, rows=24576, toggles=0, score_rows=153, trained=16, wins=16, wins_random=14,
            acquired=16, recovered=16, fallback=16, false_drops=0, drop_median=5, learn_median=11,
            return_median=11, loss=535384760530986, frozen=3602211821938060, cumulative=2405304137328460,
            random=702798575707022, changed=3672, correct=3309, confident_errors=218, first_errors=128)))
    matched = scores["matched_after"]
    metrics = dict(**dest, same=c["identical"], changed=c["matched"], hidden=c["differences"],
                   found=c["adaptive_hits"], random_hits=c["random_hits"],
                   wrong=matched["adaptive"]["confident_wrong"], random_wrong=matched["random"]["confident_wrong"],
                   abstain=matched["adaptive"]["abstain"], random_abstain=matched["random"]["abstain"],
                   abandoned=adaptive["matched_drop"]["events"],
                   random_abandoned=timing["random"]["matched_drop"]["events"],
                   common=matched["adaptive_common"]["positions"],
                   stationary_hits=scores["stationary"]["adaptive"]["correct"])
    final = certify_mechanism_with_evidence(
        FILES[1], dict(proof_sha256=direct["sha256"], bridge=connection, metrics=metrics,
                       report_sha256=digest(RESULT), verifier_sha256=digest(HERE / "verify.py"),
                       audit_sha256=digest(EXTRA)),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(metrics, dict(differences_per_sensor=8, same=1280, changed=971,
            hidden=7768, found=0, random_hits=491, wrong=7768, random_wrong=331, abstain=0,
            random_abstain=14885, abandoned=0, random_abandoned=16, common=13645, stationary_hits=20480)))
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
