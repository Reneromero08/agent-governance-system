"""Verify the interleaved filter and time-uniform bounds, then replay both analyses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning the time separation of informative interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
import re
import subprocess
import sys

from observer_time import STEP, DELAYS
from timescale import HERE, RESULT, RECORDS, digest, encode, replay
from revisit import EXTRA, analyze
from time_world import require

sys.path.insert(0, str(HERE.parents[3] / "FORMALGEN"))
from formalgen import (NumericalTestSpec, assemble_domain_chain_proof, audit_theory_directory,
                       certify_lean_source, certify_mechanism_with_evidence, find_lean_binary,
                       generate_chain_reuse_lean)
from formalgen.loader import mechanism_from_json
from formalgen.typing_and_feasibility import check_joint_feasibility, match_object_interfaces

NAMES = ("filter", "bound")
FILES = [HERE / f"timescale_{s}.mechanism.json" for s in NAMES]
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
    result = kernel((HERE / "Timescale.lean").read_text(encoding="ascii"))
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
    require(set(printed) == {"Timescale."+s for s in
            ("balanced", "lane_split", "tail_mass", "step_mass", "bank_split",
             "spare_step", "unused", "before_return", "wager_split", "threshold",
             "mask_bound", "delay_bound", "pooled", "combined")},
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
    require(chain.reused_proof_ids == ("timescale_filter:Timescale.bank_split",
                                       "timescale_bound:Timescale.threshold"),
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
    source = dict(lags=len(DELAYS))
    middle = dict(scale=STEP)
    dest = dict(ratio=data["thresholds"][1])
    for mech, x, y in zip(mechanisms, (source, middle), (middle, dest), strict=True):
        require(dict(mech.object_map()[mech.entry_object].witness) == x and
                dict(mech.object_map()[mech.exit_object].witness) == y, "Witness mismatch")
    facts = dict(**source, **middle, worlds=data["worlds"], valid=data["valid"],
                 correct_roles=data["roles"], reads=data["restoration"]["reads"],
                 toggles=data["restoration"]["toggles"], sensor_rows=data["restoration"]["rows"])
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, metrics=facts, journal_sha256=digest(RECORDS)),
        numerical_tests=checks(facts, dict(lags=128, scale=6250000, worlds=3072, valid=3072,
                  correct_roles=3072, reads=4325376, toggles=6488622, sensor_rows=786432)))
    balanced = data["summary"]["balanced"]
    primary = balanced["256"]["joint"]
    last = {k: v["512"]["joint"] for k, v in data["summary"].items()}
    delayed = data["validation"]["delayed"]["all"]
    metrics = dict(**dest, cutoff=data["thresholds"][0], early=balanced["64"]["joint"]["issued"],
                   primary=primary["right"], errors=primary["wrong"], withheld=primary["withheld"],
                   extended=last["balanced"]["right"], late_errors=last["balanced"]["wrong"],
                   harmonics=balanced["512"]["repeat"]["harmonic"], long=last["focus_100"]["right"],
                   flat=last["flat"]["issued"], outside=last["outside"]["issued"],
                   disconnected=last["disconnected"]["right"], proxy=last["proxy"]["false_contact"],
                   fixed=last["clock_fixed"]["false_contact"], random=last["clock_random"]["false_contact"],
                   fresh=delayed["chosen"], adjacent=delayed["adjacent"], double=delayed["double"],
                   pairs=delayed["pairs"], revised=extra["transition_256"]["wrong_to_right"],
                   widened=extra["expanded_512"]["outside"]["right"], ambiguous=extra["ambiguous"])
    final = certify_mechanism_with_evidence(
        FILES[1], dict(proof_sha256=direct["sha256"], bridge=connection, metrics=metrics,
                       report_sha256=digest(RESULT), verifier_sha256=digest(HERE / "verify.py"),
                       revisit_sha256=digest(EXTRA)),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(metrics, dict(ratio=25600, cutoff=204800, early=0, primary=1572,
                 errors=1, withheld=475, extended=2034, late_errors=1, harmonics=91, long=254,
                 flat=0, outside=0, disconnected=512, proxy=509, fixed=123, random=0, fresh=144417,
                 adjacent=100457, double=138691, pairs=199680, revised=1, widened=510, ambiguous=512)))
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
