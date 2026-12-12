"""Certify threshold proofs, decimal census and frozen numerical evidence.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 state identification across automorphic representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
"""
import argparse
import json
import re
import subprocess
import sys

from inputs import DATA, HERE, encode, hash_bytes, require
from run import FIXTURE, PREREGISTRATION, RESULT, replay, sources
from followup import EXTENSION, PRIMARY, run as replay_extension
from decimal import Decimal

sys.path.insert(0, str(HERE.parents[3] / "FORMALGEN"))
from formalgen import (NumericalTestSpec, assemble_domain_chain_proof, audit_theory_directory,
                       certify_lean_source, certify_mechanism_with_evidence, find_lean_binary,
                       generate_chain_reuse_lean)
from formalgen.loader import mechanism_from_json
from formalgen.typing_and_feasibility import check_joint_feasibility, match_object_interfaces

NAMES = ("same", "separate")
FILES = [HERE / f"automorphic_{s}.mechanism.json" for s in NAMES]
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
    result = kernel((HERE / "Fingerprint.lean").read_text(encoding="ascii"))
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
    require(set(printed) == {"Fingerprint."+s for s in ("same_state", "reject_wrong", "restore", "census")},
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
    require(chain.reused_proof_ids == ("automorphic_same:Fingerprint.same_state",
                                       "automorphic_separate:Fingerprint.reject_wrong"),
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


def census(xs, ys, decimals):
    """Check all pairs in integer units of 1/1000 or exact reported decimals."""
    if decimals:
        xs = [[Decimal(str(x)) for x in row] for row in xs]
        ys = [[Decimal(str(y)) for y in row] for row in ys]
        threshold = Decimal(".03")
    else:
        threshold = 30
    good = wrong = 0
    for i, a in enumerate(xs):
        for j, b in enumerate(ys):
            if len(a) == len(b) and max(abs(x-y) for x,y in zip(a,b,strict=True)) <= threshold:
                good += int(i == j)
                wrong += int(i != j)
    return [good, wrong]


def quantize(xs):
    return [[round(1000*a) for a in row] for row in xs]


def seal(mechanisms, direct, connection):
    data = json.loads(RESULT.read_bytes())
    extended = json.loads(EXTENSION.read_bytes())
    require(hash_bytes(RESULT.read_bytes()) == PRIMARY, "Primary custody hash mismatch")
    require(hash_bytes(EXTENSION.read_bytes()) ==
            "26c27068966d7cf71df2921176757a02fc52a86a69c3a2a7e34f23db0292efcf",
            "Extension custody hash mismatch")
    require(data["sources"] == sources() and sources()["PROTOCOL.md"] == PREREGISTRATION,
            "Original source hash mismatch")
    require(hash_bytes(DATA.read_bytes()) == FIXTURE and
            all(hash_bytes((HERE/f).read_bytes()) == h for f,h in extended["sources"].items()),
            "Extension source hash mismatch")
    wave, raw_wave = data["wave"], extended["wave"]
    require(all(w == u[:3] for w,u in zip(wave,raw_wave,strict=True)), "Wave fingerprints changed")
    reflected = [p["roots"] for p in extended["prime_fits"]["15"]]
    original = [p["roots"] for p in data["prime"]]
    unweighted = [p["roots"] for p in data["controls"]["supplied_only"]]
    arrays = dict(wave=wave, ordinary=original, reflected=[p[:3] for p in reflected],
                  unweighted=unweighted, waveFourth=[w[3:] for w in raw_wave],
                  primeFourth=[p[3:] for p in reflected])
    source = (HERE / "Fingerprint.lean").read_text(encoding="ascii")
    for name, rows in arrays.items():
        found = re.search(rf"^def {name} : List Signature := (\[[\s\S]*?\]\])", source, re.M)
        require(found and json.loads(found[1]) == quantize(rows), f"Lean table differs for {name}")
    matrices = (("ordinary", "wave", "ordinary"), ("reflected", "wave", "reflected"),
                ("unweighted", "wave", "unweighted"), ("fourth", "waveFourth", "primeFourth"))
    verified = {}
    for metric, a, b in matrices:
        exact = census(arrays[a], arrays[b], True)
        aligned = census(quantize(arrays[a]), quantize(arrays[b]), False)
        require(exact == aligned, "Rounding changes the decision")
        verified[metric] = exact
    source_obj = dict(states=len(wave), roots=len(wave[0]))
    middle = dict(pairs=len(wave)*len(original), tolerance=round(data["threshold"]*1000))
    dest = dict(zip(("true", "false"), verified["reflected"], strict=True))
    for mech, x, y in zip(mechanisms, (source_obj, middle), (middle,dest), strict=True):
        require(dict(mech.object_map()[mech.entry_object].witness) == x and
                dict(mech.object_map()[mech.exit_object].witness) == y, "Witness mismatch")
    base = certify_mechanism_with_evidence(FILES[0], dict(proof=direct, report=PRIMARY),
        numerical_tests=checks(dict(**source_obj, **middle), dict(states=7, roots=3, pairs=49,tolerance=30)))
    audits = data["acquisitions"]["receipts"]
    results = dict(**dest, primary=verified["ordinary"][0], primary_false=verified["ordinary"][1],
                   fourth=verified["fourth"][0], fourth_false=verified["fourth"][1],
                   unweighted=verified["unweighted"][0], restored=sum(v["before"] == v["after"]
                                                                    for v in audits.values()),
                   bytes=sum(a["bytes"] for a in audits.values()),
                   references=sum(max(v["wave"], v["prime"]) < .03 for v in extended["references"].values()))
    final = certify_mechanism_with_evidence(FILES[1], dict(metrics=results, chain=connection,
               extension=hash_bytes(EXTENSION.read_bytes()), verifier=hash_bytes((HERE/"verify.py").read_bytes())),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(results, dict(true=7, false=0, primary=5, primary_false=0,
           fourth=7, fourth_false=0, unweighted=0, restored=14, bytes=16072, references=4)))
    for receipt in (base, final):
        report = receipt["formalgen_certification"]
        require(report["accepted"] and report["lean_status"] == KERNEL, "Certification failed")
    return base, final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate both receipts")
    parser.add_argument("--replay", action="store_true", help="Rerun both numerical stages")
    args = parser.parse_args()
    direct = proof()
    mechanisms = [mechanism_from_json(f) for f in FILES]
    connection = bridge(mechanisms)
    if args.replay:
        replay()
        replay_extension()
    evidence = seal(mechanisms, direct, connection)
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
