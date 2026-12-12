"""Link verified stopping bounds, exact path counts and empirical replay in FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 stopping under noisy evidence and Q34 agreement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
import re
import subprocess
import sys

from fractions import Fraction

from run import HERE, RESULT, RECORDS, digest, encode, replay
from reversal import EXTRA, check_reversal
from stopping import ANSWER, LIMIT
from exact_paths import terminals, independent
from trials import require

sys.path.insert(0, str(HERE.parents[3] / "FORMALGEN"))
from formalgen import (NumericalTestSpec, assemble_domain_chain_proof, audit_theory_directory,
                       certify_lean_source, certify_mechanism_with_evidence, find_lean_binary,
                       generate_chain_reuse_lean)
from formalgen.loader import mechanism_from_json
from formalgen.typing_and_feasibility import check_joint_feasibility, match_object_interfaces

NAMES = ("mass", "fair")
FILES = [HERE / f"stopping_{s}.mechanism.json" for s in NAMES]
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
    result = kernel((HERE / "Stopping.lean").read_text(encoding="ascii"))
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
    require(set(printed) == {"Stopping."+s for s in
            ("mass", "fair", "decline_mass", "reliable", "partner", "indistinguishable")},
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
    require(chain.reused_proof_ids == ("stopping_mass:Stopping.mass",
                                       "stopping_fair:Stopping.fair"),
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
            "dc19581da93a193986686fba6a29e4ccc5eb10092bb2f11d53bd2e0217669f43",
            "Design differs from registration ee4aaf47")
    extra = check_reversal()
    exact = data["exact"]
    iid, _ = terminals(LIMIT)
    _, fair, den = independent(iid, Fraction(1, 2), LIMIT)
    _, reliable, total = independent(iid, Fraction(3, 4), LIMIT)
    hits = sum(c for (_, e), c in fair.items() if e in ("first", "second"))
    early = sum(c for (_, e), c in reliable.items() if e == "weak")
    require(100*hits <= den and 100*early <= total, "Path inequality failed")
    require(Fraction(exact["worst_fraction"]) < Fraction(1, 100), "Shuffle limit")
    source = dict(horizon=exact["cap"])
    middle = dict(orientations=len({e for _, e in fair if e in ("first", "second")}),
                  threshold=ANSWER)
    dest = dict(percent=100*middle["orientations"]//middle["threshold"])
    for mech, x, y in zip(mechanisms, (source, middle), (middle, dest), strict=True):
        require(dict(mech.object_map()[mech.entry_object].witness) == x and
                dict(mech.object_map()[mech.exit_object].witness) == y, "Witness mismatch")
    facts = dict(**source, **middle, histograms=len(exact["by_histogram"]), worst=exact["worst_at"])
    base = certify_mechanism_with_evidence(
        FILES[0], dict(direct=direct, metrics=facts, path_digest=exact["distribution_sha256"]),
        numerical_tests=checks(facts, dict(horizon=128, orientations=2, threshold=200,
                                            histograms=129, worst=64)))
    s = {name: v["sequential"] for name, v in data["summary"].items()}
    values = dict(**dest, worlds=data["n"], aligned=data["aligned"], clean=s["clean"]["correct"],
                  unique=data["summary"]["clean"]["unique"]["wrong"],
                  shuffled=s["shuffle"]["answered"], weak=s["weak"]["answered"],
                  clean_spent=s["clean"]["mean"]*data["n"], inverted=s["inverted"]["wrong"],
                  pairs=extra["pairs"], coupled=extra["identical_target_vectors"],
                  sensor_rows=data["sensor_rows"], old_phase_trials=data["old_phase_trials"])
    final = certify_mechanism_with_evidence(
        FILES[1], dict(proof_sha256=direct["sha256"], bridge=connection, metrics=values,
                       report_sha256=digest(RESULT), verifier_sha256=digest(HERE / "verify.py"),
                       journal_sha256=digest(RECORDS), posthoc_sha256=digest(EXTRA)),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(values, dict(percent=1, worlds=512, aligned=512, clean=512,
              unique=62, shuffled=6, weak=249, clean_spent=11481, inverted=512,
              pairs=672, coupled=65536, sensor_rows=131072, old_phase_trials=32768)))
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
